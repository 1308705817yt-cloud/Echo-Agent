"""客服应用组装语义、执行、策略、工具与回答层。"""
import os
import re
import time

from .aftersales import REVIEW, withdraw
from .agent_loop import advance
from .dialogue import converse, lookup
from .interpretation import RouteDecision
from .archive import finalize
from .business import Tools
from .common import Blocked, uid
from .consent import WITHDRAW, explicit_order
from .engine import Node, compile_flow
from .binding import apply_binding, bind
from .knowledge import Knowledge, LocalEmbedding, SPEC, scoped_query
from .model import DeepSeek, DEFAULT_VERSION
from .planning import include_price
from .policy import QUOTE_SECONDS, refund_decision
from .privacy import redact
from .research import build_plan
from .response import respond
from .router import route
from .runtime import Run
from .state import Decision, Turn
from .store import Store


REASONS = {"human": "用户要求人工", "security": "账户或资金风险",
           "complaint": "投诉跟进", "unknown": "无法可靠判断意图"}


def blocked(t, name, exc):
    if name == "tickets":
        return Decision("ticket_failed", "failed")
    if t.plan.intent in ("refund_status", "ticket_status"):
        t.business.memory.pop("order_id", None)
        return Decision("not_found", "not_found")
    if name in ("orders", "summary"):
        t.business.memory.pop("order_id", None)
    t.business.reason = str(exc)
    return "tickets"


class Service:
    def __init__(self, store=None, model=None, version=DEFAULT_VERSION, kb=None, *, learn=True, limited=False,
                 autonomous=False, ordered_retry=False):
        if autonomous and ordered_retry:
            raise ValueError("只能选择一种只读规划策略")
        self.ordered_retry = ordered_retry
        self.autonomous = autonomous
        self.dialogue = autonomous and getattr(model, "dialogue", False) is True
        self.limited = limited
        self.learn = learn
        if version != DEFAULT_VERSION:
            raise ValueError("无效提示词版本")
        self.store = store or Store()
        self.model, self.version = model, version
        self.tools = Tools(self.store, kb or Knowledge())
        self.nodes = {
            "router": Node("识别需求", self.router),
            "reads": Node("按序核验", self.read),
            "agent": Node("按序重试与核验" if ordered_retry else "自主规划与核验", self.read),
            "lookup": Node("查询证据", lambda t: lookup(t, self.tools)),
            "converse": Node("判断依据并补查或答复", lambda t: converse(t, self.model)),
            "orders": Node("核对订单", self.orders),
            "knowledge": Node("检索知识库", self.knowledge),
            "summary": Node("订单摘要", self.summary),
            "compliance": Node("检查退款条件", self.compliance, writes=True),
            "tickets": Node("提交人工工单", self.tickets, writes=True),
            "general": Node("整理回复", self.general, writes=True),
        }
        self.graph = compile_flow(self.store, self.nodes, blocked, respond, self.sync_session)

    def sync_session(self, db, t):
        if "pending" not in t.business.memory:
            self.store.invalidate_quote(db, t.request.owner, t.request.sid)

    def router(self, t):
        query = bind(t.request.question, t.business.memory)
        decision = route(query, self.model, t.model_context, limited=self.limited, dialogue=self.dialogue)
        if self.dialogue and not decision.intent:
            t.execution.tool_limit = min(t.execution.tool_limit, 10)
            decision = converse(t, self.model, query, decision)
            if not isinstance(decision, RouteDecision):
                return decision
        plan = build_plan(query, decision, t.trace.record, fixed=not (self.autonomous or self.ordered_retry))
        if decision.degraded:
            t.degrade()
        apply_binding(t.business, t.request.question, query, decision)
        t.understanding, t.plan = decision.understanding, plan
        if plan.intent in ("security", "restricted"):
            t.execution.bound_question = "[敏感内容已省略]"
        elif query.question != t.request.question:
            t.execution.bound_question = query.question
        if plan.read_guard:
            if plan.intent == "too_many":
                return Decision("too_many", "clarify")
            if not plan.strategy:
                return Decision("deferred", "clarify")
            return "reads" if plan.fixed else "agent"
        t.business.reason = REASONS.get(plan.intent, "")
        if t.business.reason:
            return "tickets"
        if t.plan.strategy:
            return "reads" if t.plan.fixed else "agent"
        if t.plan.intent == "refund":
            return "orders"
        if t.plan.intent == "faq":
            return "knowledge"
        return "general"

    def read(self, t):
        return advance(t, self.tools, self.model, ordered=self.ordered_retry)

    def orders(self, t):
        if not t.business.order_id:
            t.business.memory["awaiting"] = "refund"
            return Decision("missing_order", "clarify")
        self.tools.call(t, "get_order", order_id=t.business.order_id)
        self.tools.call(t, "get_logistics", order_id=t.business.order_id)
        return "compliance"

    def summary(self, t):
        row = self.tools.call(t, "get_order", order_id=t.business.order_id)
        logistics = self.tools.call(t, "get_logistics", order_id=t.business.order_id)
        data = dict(product=row["商品"], location=logistics["最新物流"], payment=row.get("退款状态", ""))
        if include_price(t.query, t.plan.excluded):
            data["price"] = row["价格"]
        return Decision("summary", "clarify", data)

    def knowledge(self, t):
        # 未归类的单句使用脱敏原文检索，不能据此进入交易流程。
        q = redact(t.query)
        if SPEC.search(q) and t.business.order_id and (t.business.order_id in t.question or re.search("这单|这件|它的|这个商品|这款|这副|这笔", q)):
            row = self.tools.call(t, "get_order", order_id=t.business.order_id)
            q = scoped_query(q, row["商品"])
            if not q:
                raise Blocked("商品与订单不一致，无法确认")
        hits = self.tools.call(t, "search_policy", question=q)
        if t.execution.learn:
            hits = self.tools.rank(t, hits)
            if hits is None:
                return Decision("abstain", "clarify")
        if not hits:
            if (t.business.order_id and t.business.order_id in q and not SPEC.search(q)
                    and not re.search("耳机|保修|发票|政策|规格|功能|投诉|退款|人工", q)):
                return "summary"
            raise Blocked("现有资料无法确认该问题")
        t.evidence.sources = [hits[0]["source"]]
        return Decision("knowledge", data={"text": hits[0]["text"]})

    def compliance(self, t):
        if t.execution.degraded:
            return Decision("paused", "blocked")
        hits = self.tools.call(t, "search_policy", question="全额退款条件")
        if not hits or "退款条件" not in hits[0]["source"]:
            raise Blocked("退款政策不可用")
        t.evidence.sources = list(dict.fromkeys([*t.evidence.sources, hits[0]["source"]]))
        quote = self.tools.call(t, "calculate_refund", order_id=t.business.order_id)
        decision = refund_decision(t.policy_input(include_checks=False), quote, quote.get("existing"))
        if decision.kind == "review":
            t.business.review_cents = quote["cents"]
            t.business.reason = REVIEW
            return "tickets"
        if decision.kind == "submit":
            result = self.tools.call(t, "request_refund", order_id=t.business.order_id, cents=quote["cents"])
            return Decision("submitted", data=result)
        if decision.kind == "quote":
            t.business.memory["pending"] = dict(order_id=t.business.order_id, cents=quote["cents"], until=time.time()+QUOTE_SECONDS)
        return decision

    def tickets(self, t):
        if t.plan.decline_handoff and t.plan.intent not in ("security", "human") and t.business.reason != REVIEW:
            return Decision("declined", "clarify")
        unbound = False
        if (t.plan.intent in ("human", "complaint") and t.business.order_id and t.business.order_id in t.question
                and not t.business.authorized_order):
            try:
                self.tools.call(t, "get_order", order_id=t.business.order_id)
            except Blocked:
                t.business.memory.pop("order_id", None)
                unbound = True
        t.business.ticket = self.tools.call(t, "create_ticket", reason=t.business.reason)
        t.business.memory["ticket"] = t.business.ticket
        return Decision("ticket", "handoff", {"unbound": unbound})

    def general(self, t):
        if t.execution.degraded and t.plan.intent in ("paused", "refund", "cancel", "profile"):
            return Decision("paused", "blocked")
        if t.plan.intent == "profile":
            pref = "详细" if "详细回复" in t.question else "简洁" if re.search("简洁|简短", t.question) else ""
            if pref:
                self.store.set_preference(t.request.owner, pref)
            return Decision("profile", data=self.tools.call(t, "get_user"))
        if t.plan.intent == "cancel":
            oid = explicit_order(t.request.question, WITHDRAW)
            if oid and withdraw(self.store, t.request.owner, oid):
                return Decision("withdraw", data={"oid": oid})
            return Decision("cancel")
        if t.plan.intent == "restricted":
            return Decision("restricted", "blocked")
        if t.plan.intent in ("unclear", "clarify", "too_many", "no_refund"):
            return Decision(t.plan.intent, "clarify")
        return Decision("chat")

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
            if self.ordered_retry:
                mode += ":ordered-retry-v1"
            elif self.dialogue:
                mode += ":dialogue-v1"
            elif self.autonomous:
                mode += ":autonomous-v1"
            run = Run(self.store, t, request_id or uid(), mode)
            cached = run.begin(t)
            if cached is not None:
                return cached
            try:
                if t.execution.next_node == "router":
                    t.business.memory = self.store.load(owner, sid)
                for update in self.graph.stream({"turn": t, "run": run}, stream_mode="updates",
                                                config={"recursion_limit": 2*t.execution.max_steps+5}):
                    for name in update:
                        if name in self.nodes and progress:
                            progress(self.nodes[name].label)
                run.current = "finalize"
                return finalize(self.store, run, t, round((time.perf_counter()-start)*1000, 2))
            except Exception as exc:
                run.failed(t, exc)
                raise


def configured_service(*, simulation=False, autonomous=None, ordered_retry=False):
    cache = None
    if os.getenv("REDIS_URL"):
        from redis import Redis
        cache = Redis.from_url(os.environ["REDIS_URL"], socket_timeout=.5, socket_connect_timeout=.5)
    model = DeepSeek() if os.getenv("HARNESS_LIVE") == "1" else None
    if autonomous is None:
        autonomous = model is not None and not ordered_retry
    kb = None
    if os.getenv("HARNESS_BGE") == "1":
        from .embeddings import BGE
        kb = Knowledge(embed=BGE())
    elif os.getenv("LOCAL_EMBED_MODEL"):
        embed = LocalEmbedding(os.environ["LOCAL_EMBED_MODEL"], os.getenv("LOCAL_EMBED_PORT", "11434"))
        kb = Knowledge(embed=embed)
    return Service(Store(os.getenv("HARNESS_DB", ".harness/service.sqlite"), cache),
                   model, DEFAULT_VERSION, kb,
                   limited=model is None and not simulation, autonomous=autonomous, ordered_retry=ordered_retry)
