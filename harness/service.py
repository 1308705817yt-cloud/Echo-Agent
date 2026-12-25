"""用 LangGraph 调度客服工作流，在各节点之间传递同一轮会话状态。"""
import os
import re
import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from .aftersales import describe, REVIEW, withdraw
from .consent import DENIAL, WITHDRAW, UNCERTAIN, explicit_order, specified_amount
from .orders import STATUSES
from .business import Blocked, CONFIRM, Tools, Turn
from .knowledge import Knowledge, LocalEmbedding, SPEC, scoped_query
from .model import DeepSeek, DEFAULT_VERSION
from .privacy import redact
from .router import route
from .planning import PRICE, include_price
from .research import check_coverage, collect, split_questions
from .store import Store, uid
from .runtime import Run
from contextlib import nullcontext
from .learning import rerank


class State(TypedDict):
    turn: Turn


REASONS = {"human": "用户要求人工", "security": "账户或资金风险",
           "complaint": "投诉跟进", "unknown": "无法可靠判断意图"}
LABELS = {"options": "比较售后方案", "summary": "订单摘要", "research": "分步查询", "status": "查询售后进度", "router": "识别需求", "orders": "核对订单", "knowledge": "检索知识库",
          "compliance": "检查退款条件", "tickets": "提交人工工单", "general": "整理回复"}


class Service:
    def __init__(self, store=None, model=None, version=DEFAULT_VERSION, kb=None, *, learn=True, limited=False):
        self.limited = limited
        self.learn = learn
        if version != DEFAULT_VERSION:
            raise ValueError("无效提示词版本")
        self.store = store or Store()
        self.model, self.version = model, version
        self.tools = Tools(self.store, kb or Knowledge())
        graph = StateGraph(State)
        graph.add_node("supervisor", lambda state: {})
        graph.add_edge(START, "supervisor")
        for name in LABELS:
            graph.add_node(name, self.worker(name))
            graph.add_edge(name, "supervisor")
        graph.add_conditional_edges("supervisor", self.supervise,
                                    {k: k for k in [*LABELS, END]})
        self.graph = graph.compile()

    def worker(self, name):
        def run(state):
            t = state["turn"]
            run = t.run
            run.current = name
            if len(t.route) >= run.max_steps:
                t.degrade()
                t.outcome, t.done = "blocked", True
                t.answer = "已达到执行步数上限，请分开咨询或联系人工。"
                return {"turn": t}
            writes = (name in ("compliance", "tickets") or
                      (name == "general" and t.intent in ("profile", "cancel")) or
                      (name == "research" and bool(t.refund_part)))
            with self.store.transaction() if writes else nullcontext():
                t.route.append(name)
                try:
                    getattr(self, name)(t)
                except Blocked as exc:
                    if t.intent in ("refund_status", "ticket_status"):
                        t.outcome, t.done = "not_found", True
                        t.answer = "未查到可访问的售后记录，请核对编号。"
                        t.memory.pop("order_id", None)
                    elif name == "tickets":
                        t.outcome, t.answer = "failed", "工单提交失败，请稍后重新联系人工。"
                        t.done = True
                    else:
                        if name in ("orders", "research", "summary"):
                            t.memory.pop("order_id", None)
                        t.reason = str(exc)
                with self.store.transaction() as db:
                    run.checkpoint(db, t)
            return {"turn": t}
        return run

    @staticmethod
    def supervise(state):
        t = state["turn"]
        if t.done:
            return END
        if not t.route:
            return "router"
        if t.reason:
            return "tickets"
        if t.intent == "options":
            return "options"
        if t.intent == "order_summary":
            return "summary"
        if t.parts:
            return "research"
        if t.intent in ("order", "logistics", "refund", "exchange", "refund_status") and "orders" not in t.route:
            return "orders"
        if t.intent in ("ticket_status", "refund_status"):
            return "status"
        if t.intent in ("faq", "exchange"):
            return "knowledge"
        if t.intent == "refund":
            return "compliance"
        return "general"

    def router(self, t):
        t.intent = route(t, self.model, limited=self.limited)
        # v4 直接执行已验证的主题列表。模拟路由保留词法分句。
        t.parts = t.read_topics if t.read_topics is not None else split_questions(t)
        if t.intent in ("order", "logistics", "faq", "refund_status") and re.fullmatch("[0-9]{5}", t.question):
            reads = t.memory.pop("awaiting_reads", [])
            labels = {"get_order": "商品与实付", "get_logistics": "物流", "refund_status": "退款进度"}
            topics = t.memory.pop("awaiting_topics", [])
            if topics and all(topic in ("订单", "实付", "物流", "退款进度") for topic in topics):
                t.parts = t.read_topics = topics
            elif reads and all(name in labels for name in reads):
                t.parts = [labels[name] for name in reads]
        if t.intent in ("security", "restricted"):
            t.question = "[敏感内容已省略]"
        t.reason = REASONS.get(t.intent, "")
        t.preference = self.store.profile(t.owner)["preference"]

    def orders(self, t):
        oid = t.order_id
        if not oid:
            if t.intent == "exchange":
                return
            t.answer = "请提供一笔订单的 5 位编号。"
            t.outcome, t.done = "clarify", True
            t.memory["awaiting"] = t.intent
            return
        order = self.tools.call(t, "get_order", order_id=oid)
        if t.intent == "refund_status":
            return
        t.answer += f"订单 {oid} · {order['商品']}，{order['状态']}。"
        if t.intent == "exchange":
            return
        if t.intent in ("logistics", "refund"):
            info = self.tools.call(t, "get_logistics", order_id=oid)
            if info['最新物流'] != order['状态']:
                t.answer += f"最新物流为{info['最新物流']}。"
            if t.intent == "refund":
                return
        elif include_price(t) and (t.preference != "简洁" or PRICE.search(t.query)):
            t.answer += f"实付 {order['价格']:g} 元。"
        if t.intent == "order" and order.get("退款状态"):
            t.answer += "售后状态：" + order["退款状态"] + "。"
        t.done = True

    def summary(self, t):
        """订单号明确但意图未知时只返回事实，等待澄清，绝不据此变更订单。"""
        row = self.tools.call(t, "get_order", order_id=t.order_id)
        logistics = self.tools.call(t, "get_logistics", order_id=t.order_id)
        price = f"，实付 {row['价格']:g} 元" if include_price(t) else ""
        t.answer = (f"订单 {t.order_id} · {row['商品']}{price}。"
                    f"最新物流为{logistics['最新物流']}。")
        if row.get("退款状态"):
            t.answer += "售后状态：" + row["退款状态"] + "。"
        t.answer += "您想继续查物流、核对金额，还是办理售后？"
        t.outcome, t.done = "clarify", True

    def options(self, t):
        """比较等待、退款及重购约束。只读取政策与本人订单。"""
        if not t.order_id:
            t.memory["compare_next"] = True
            t.answer, t.outcome, t.done = "请提供要比较方案的 5 位订单号。", "clarify", True
            return
        oid = t.order_id
        order = self.tools.call(t, "get_order", order_id=oid)
        logistics = self.tools.call(t, "get_logistics", order_id=oid)
        quote = self.tools.call(t, "calculate_refund", order_id=oid)
        lines = [f"订单 {oid} · {order['商品']}，{logistics['最新物流']}。本轮仅比较方案。"]
        for topic in ("配送时效", "退款到账", "退货运费"):
            hits = self.tools.call(t, "search_policy", question=topic)
            hit = next((x for x in hits if x["source"].endswith(" · "+topic)), None)
            if not hit:
                t.reason = "缺少方案所需的政策依据"
                return
            t.sources.append(hit["source"])
            lines.append(topic + " · " + hit["text"])
        if order.get("退款状态"):
            advice = order["退款状态"] + "，请先核对进度，不要重复申请。"
        elif not quote["eligible"]:
            advice = "运输中或已超期，建议先联系人工核实拦截或退货条件。"
        else:
            review = "，需人工审核" if quote["review"] else ""
            advice = f"整单可申请 {quote['cents']/100:g} 元退款{review}。"
            advice += "若赶时间，建议先保留原单并确认新单库存和送达日，避免重复付款。"
        t.answer = "\n".join([*lines, "建议 · "+advice, "无法承诺指定日期送达。未提交退款或新订单。"])
        t.done = True

    def research(self, t):
        collect(t, self.tools)
        if t.refund_part and t.degraded:
            t.answer += "\n退款操作已暂停，请恢复后重新申请。"
            t.outcome, t.done = "blocked", True
            return
        if t.refund_part:
            t.answer += "\n"
            if t.reason:
                t.answer += "尚未申请退款，请单独确认退款需求。"
                return
            t.done = False
            self.orders(t)
            if not t.done:
                self.compliance(t)

    def status(self, t):
        if t.intent == "ticket_status":
            key = t.ticket_ref or t.memory.get("ticket", "")
            result = self.tools.call(t, "ticket_status", ticket=key)
        else:
            result = self.tools.call(t, "refund_status", order_id=t.order_id)
        if result.get("ticket"):
            t.memory["ticket"] = result["ticket"]
        if not result:
            t.outcome = "not_found"
        t.answer, t.done = describe(result), True

    def knowledge(self, t):
        q = redact(t.query)
        if SPEC.search(q) and t.order_id and (t.order_id in t.question or re.search("这单|这件|它的|这个商品|这款|这副|这笔", q)):
            row = self.tools.call(t, "get_order", order_id=t.order_id)
            q = scoped_query(q, row["商品"])
            if not q:
                t.reason = "商品与订单不一致，无法确认"
                return
        hits = self.tools.call(t, "search_policy", question=q)
        if t.learn and t.intent in ("faq", "exchange"):
            hits = rerank(self.store, t, hits)
            if t.done:
                return
        if not hits:
            if (t.intent == "faq" and t.order_id and t.order_id in q and not SPEC.search(q)
                    and not re.search("耳机|保修|发票|政策|规格|功能|投诉|退款|人工", q)):
                t.intent = "order_summary"
                return
            t.reason = "现有资料无法确认该问题"
            return
        hit = hits[0]
        answer = hit["text"]
        t.sources = [hit["source"]]
        t.answer += answer
        t.done = True

    def compliance(self, t):
        if t.degraded:
            t.outcome, t.done = "blocked", True
            t.answer += "退款操作已暂停，请恢复后重新申请。"
            return
        oid = t.order_id
        hits = self.tools.call(t, "search_policy", question="全额退款条件")
        if not hits or "退款条件" not in hits[0]["source"]:
            t.reason = "退款政策不可用"
            return
        t.sources = list(dict.fromkeys([*t.sources, hits[0]["source"]]))
        quote = self.tools.call(t, "calculate_refund", order_id=oid)
        amount = quote["cents"]
        existing = self.store.rows("SELECT status FROM refunds WHERE order_id=? AND owner=?", oid, t.owner)
        if existing:
            t.answer += STATUSES[existing[0]["status"]] + "，请勿重复申请。"
        elif not quote["eligible"]:
            t.reason = "运输中或超期，需人工核实"
            return
        elif specified_amount(t.question, oid):
            t.reason = "需核对指定退款金额"
            return
        elif not t.refund_part and UNCERTAIN.search(t.question):
            t.answer += f"可申请整单退款 {amount/100:g} 元" + ("，需人工审核" if quote["review"] else "") + "。"
            t.answer += "暂未申请退款。如决定办理整单退款，请单独发送「申请退款 " + oid + "」。"
            t.outcome = "clarify"
        elif quote["review"]:
            t.answer += f"全额 {amount/100:g} 元，超过 500 元，需人工审核。"
            if explicit_order(t.question) != oid:
                t.answer += f"尚未提交，请单独发送「申请退款 {oid}」。"
                t.outcome, t.done = "clarify", True
                return
            t.review_cents, t.reason = amount, REVIEW
            return
        elif CONFIRM.fullmatch(t.question) and t.pending.get("order_id") == oid:
            result = self.tools.call(t, "request_refund", order_id=oid, cents=amount)
            t.answer += ("已提交" if result["created"] else "此前已提交") + f"模拟退款 {amount/100:g} 元，退款处理中。未发生实际扣款或退款。"
        else:
            t.memory["pending"] = {"order_id": oid, "cents": amount, "until": time.time()+300}
            t.answer += f"可申请全额模拟退款 {amount/100:g} 元。请在 5 分钟内直接回复「确认退款 {oid}」，或回复「取消退款」。"
            t.outcome = "confirm"
        t.done = True

    def tickets(self, t):
        if t.decline_handoff and t.intent not in ("security", "human") and t.reason != REVIEW:
            t.answer += "暂时无法核实。按您的要求未转人工，请补充具体问题。"
            t.outcome, t.done = "clarify", True
            return
        t.ticket = self.tools.call(t, "create_ticket", reason=t.reason)
        t.memory["ticket"] = t.ticket
        prefix = "我理解您现在很着急。" if t.emotion != "normal" else ""
        urgent = "加急" if t.priority == "urgent" else ""
        t.answer = prefix + t.answer + f"{t.reason}。已创建{urgent}模拟工单 {t.ticket}，等待人工接管。"
        t.outcome, t.done = "handoff", True

    def general(self, t):
        if t.degraded and t.intent in ("paused", "refund", "cancel", "profile"):
            t.outcome = "blocked"
            t.answer = "本轮未提交或撤销任何申请。请恢复后重新操作，或联系人工。"
        elif t.intent == "profile":
            pref = "详细" if "详细回复" in t.question else "简洁" if re.search("简洁|简短", t.question) else ""
            if pref:
                with self.store.transaction() as db:
                    db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?)", (t.owner, pref))
            data = self.tools.call(t, "get_user")
            labels = {"order": "订单", "logistics": "物流", "refund": "退款", "faq": "政策",
                      "exchange": "换货", "profile": "偏好", "chat": "闲聊"}
            recent = "、".join(labels.get(i["intent"], "其他") for i in data["history"])
            t.answer = f"您的回复偏好为{data['preference']}。最近咨询过{recent}。" if recent else f"回复偏好为{data['preference']}。"
        elif t.intent == "restricted":
            t.outcome, t.answer = "blocked", "无法提供内部信息。您可以咨询订单、物流和售后政策。"
        elif t.intent == "unclear":
            t.outcome, t.answer = "clarify", "想查订单、物流、售后进度，还是咨询商品或政策？请再说明一下。"
        elif t.intent == "clarify":
            t.outcome, t.answer = "clarify", "一次只能核对一笔订单，请提供一个 5 位订单编号。"
        elif t.intent == "cancel":
            oid = explicit_order(t.question, WITHDRAW)
            if oid and withdraw(self.store, t.owner, oid):
                t.answer = f"已撤销订单 {oid} 的待审核申请。"
            else:
                t.answer = "已清除本轮待确认报价。如需撤销待审核申请，请发送「取消退款 订单号」。已批准的申请请联系人工处理。"
        elif t.intent == "too_many":
            t.outcome, t.answer = "clarify", "请分批提问，每次最多核对 6 项。"
        elif t.intent == "no_refund":
            t.answer = "本轮没有发起退款。"
            if t.read_topics is not None:
                # 结构化计划没有任何只读诉求，不能从被否定的原文中重新猜测。
                t.outcome = "clarify"
                t.answer += "请说明还需要查询什么。"
            elif t.order_id and re.search("物流|快递(?!费)|到哪|寄出|发出|签收|发货了没", t.question):
                self.tools.call(t, "get_order", order_id=t.order_id)
                info = self.tools.call(t, "get_logistics", order_id=t.order_id)
                t.answer += f"订单 {t.order_id} 最新物流为{info['最新物流']}。"
            elif t.order_id and re.search("价格|实付|多少钱|多少块", t.question):
                order = self.tools.call(t, "get_order", order_id=t.order_id)
                t.answer += f"订单 {t.order_id} 实付 {order['价格']:g} 元。"
            elif re.search("运费|发票|政策|保修|邮费", t.question):
                self.knowledge(t)
                return
            else:
                t.outcome = "clarify"
                t.answer += "如需查已有申请，请提供订单号并询问退款进度。"
        else:
            t.answer = "您好，我可以帮您查订单、查物流或办理模拟售后。"
        t.done = True

    def chat(self, owner, sid, question, progress=None, *, request_id=None):
        if owner not in ("alice", "bob") or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", sid):
            raise ValueError("无效会话")
        if not question.strip() or len(question) > 500:
            raise ValueError("请提交 1 到 500 个字符")
        start = time.perf_counter()
        with self.store.lanes[hash((owner, sid)) % len(self.store.lanes)]:
            t = Turn(owner, sid, question.strip(), {}, self.version, learn=self.learn)
            if request_id is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", request_id):
                raise ValueError("无效请求编号")
            mode = "live" if self.model is not None else "limited" if self.limited else "simulation"
            run = Run(self.store, t, request_id or uid(), mode)
            cached = run.begin(t)
            if cached is not None:
                return cached
            try:
                if not t.route:
                    t.memory = self.store.load(owner, sid)
                    awaiting = t.memory.get("awaiting", "")
                    if awaiting in ("order", "logistics", "refund", "refund_status") and re.fullmatch("[0-9]{5}", t.question):
                        t.memory.pop("awaiting", None)
                        t.question = {"order": "查询订单", "refund": "退款", "logistics": "物流", "refund_status": "退款进度"}[awaiting] + t.question
                for update in self.graph.stream({"turn": t}, stream_mode="updates",
                                                config={"recursion_limit": 2*run.max_steps+5}):
                    for name in update:
                        if name in LABELS and progress:
                            progress(LABELS[name])
                run.current = "finalize"
                if not t.read_topics:
                    check_coverage(t, self.tools)
                if (t.focus or t.read_topics) and "没有发起退款" not in t.answer and t.intent in ("order","logistics","faq","exchange","refund_status"):
                    if DENIAL.search(t.question):
                        t.answer = "本轮没有发起退款。\n"+t.answer
                if t.authorized_order or t.intent in ("cancel", "no_refund", "security"):
                    t.memory.pop("awaiting", None)
                    t.memory.pop("compare_next", None)
                    if not (t.outcome == "clarify" and t.parts):
                        t.memory.pop("awaiting_reads", None)
                        t.memory.pop("awaiting_topics", None)
                if t.degraded:
                    t.answer = "当前仅支持查询和人工登记，已暂停业务变更。\n" + t.answer
                history = t.memory.get("history", [])
                history.append({"user": redact(t.question), "assistant": redact(t.answer),
                                "tools": [e["tool"] for e in t.trace]})
                t.memory["history"] = history[-4:]
                ms = round((time.perf_counter()-start)*1000, 2)
                result = {"request_id": run.key[2], "attempt": run.attempt, "id": t.id, "answer": t.answer, "sources": t.sources, "intent": t.intent,
                        "outcome": t.outcome, "ticket": t.ticket, "priority": t.priority,
                        "emotion": t.emotion, "inference": t.inference, "degraded": t.degraded, "latency_ms": ms, "route": t.route}
                self.store.save(t, ms, result)
                return result
            except Exception as exc:
                run.failed(t, exc)
                raise


def configured_service(*, simulation=False):
    cache = None
    if os.getenv("REDIS_URL"):
        from redis import Redis
        cache = Redis.from_url(os.environ["REDIS_URL"], socket_timeout=.5, socket_connect_timeout=.5)
    model = DeepSeek() if os.getenv("HARNESS_LIVE") == "1" else None
    kb = None
    if os.getenv("HARNESS_BGE") == "1":
        from .embeddings import BGE
        kb = Knowledge(embed=BGE())
    elif os.getenv("LOCAL_EMBED_MODEL"):
        embed = LocalEmbedding(os.environ["LOCAL_EMBED_MODEL"], os.getenv("LOCAL_EMBED_PORT", "11434"))
        kb = Knowledge(embed=embed)
    return Service(Store(os.getenv("HARNESS_DB", ".harness/service.sqlite"), cache),
                   model, DEFAULT_VERSION, kb,
                   limited=model is None and not simulation)
