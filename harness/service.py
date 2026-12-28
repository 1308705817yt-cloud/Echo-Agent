"""客服应用组装语义、执行、策略、工具与回答层。"""
from functools import partial
import os
import re
import time

from . import retail_flow, claims, fixed_reads, quality, tasks
from .archive import finalize
from .binding import bind
from .business import Tools
from .common import uid
from .dialogue import check_access
from .engine import Node, compile_flow
from .knowledge import Knowledge, LocalEmbedding
from .model import DeepSeek, DEFAULT_VERSION
from .response import respond
from .router import business_request, route
from .runtime import Run
from .state import Decision, Turn
from .store import Store
from .workflows import BusinessFlow, blocked


class Service:
    def __init__(self, store=None, model=None, version=DEFAULT_VERSION, kb=None, *, learn=True, limited=False):
        if model is not None and (limited or not callable(getattr(model, "ask", None))):
            raise ValueError("在线服务需要支持任务协议的模型，且不能启用受限模式")
        self.limited = limited
        self.learn = learn
        if version != DEFAULT_VERSION:
            raise ValueError("无效提示词版本")
        self.store = store or Store()
        self._model, self.version = model, version
        self.tools = Tools(self.store, kb or Knowledge())
        self.business = BusinessFlow(self.tools)
        self.nodes = {
            "router": Node("识别需求", self.router),
            "reads": Node("按序核验", lambda t: fixed_reads.advance(t, self.tools)),
            "orders": Node("核对订单", self.business.orders),
            "compliance": Node("检查退款条件", self.business.compliance, writes=True),
            "tickets": Node("提交人工工单", self.tickets, writes=True),
            "general": Node("整理回复", self.business.general, writes=True),
        }
        if self.store.retail:
            self.nodes = {name:self.nodes[name] for name in ("router","tickets")}
            self.nodes["retail_proposal"] = Node("核对办理明细",partial(retail_flow.proposal,self.store),writes=True)
        if self.routed:
            def guarded(handler):
                def run(t):
                    if not check_access(self.tools, t):
                        return Decision("checked", "blocked", {"text": "记录访问权限已变化，请重新查询。"})
                    return handler(t)
                return run

            self.nodes.update({
                "task_planner": Node("拆解任务与核对对象", tasks.planner),
                "tracker": Node("调度查询与补查", partial(tasks.tracker, self.tools)),
                "evidence": Node("归集证据", tasks.collect),
                "rules": Node("核验规则与资格", tasks.rules),
                "validate": Node("程序化质检", guarded(quality.validate)),
                "answer": Node("对照原话纠漏并回答", guarded(partial(claims.answer, self.model, self.tools))),
            })
        elif not self.store.retail:
            self.nodes.update({
                "knowledge": Node("检索知识库", lambda t: fixed_reads.knowledge(t, self.tools)),
                "summary": Node("订单摘要", lambda t: fixed_reads.summary(t, self.tools)),
            })
        self.graph = compile_flow(self.store, self.nodes, blocked, respond, self.sync_session)

    @property
    def model(self):
        # 图节点与运行模式在服务构造时绑定，切换模型须重新组装服务。
        return self._model

    @property
    def routed(self):
        return self.model is not None

    def sync_session(self, db, t):
        if self.routed and t.result and (t.execution.branch == "operation" or t.business.ticket):
            quality.check_receipts(db, t)
        if "pending" not in t.business.memory:
            self.store.invalidate_quote(db, t.request.owner, t.request.sid)

    def router(self, t):
        if self.store.retail:
            return retail_flow.route(self,t)
        query = bind(t.request.question, t.business.memory)
        decision = route(query, t.model_context, limited=self.limited, routed=self.routed)
        if self.routed:
            decision = business_request(query, decision)
            if not decision.intent:
                check_access(self.tools, t, start=True)
                if t.business.memory.get("query_history"):
                    t.trace.record(dict(stage="query_memory", count=len(t.business.memory["query_history"])))
                return tasks.route(self.model, self.tools, t, query, decision)
            # 完整业务命令、敏感保护、交易确认的最终授权只来自本地校验。
            t.execution.branch = "operation"
            t.trace.record(dict(stage="intent_route", branch="operation", origin="server", intent=decision.intent))
        return self.business.start(t, query, decision)

    def tickets(self, t):
        """只读服务可在此拒绝建单，覆盖明确命令和答复后转人工两条路径。"""
        decision = self.business.tickets(t)
        if self.store.retail and t.business.ticket:
            return Decision("checked","handoff",{"text":"YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."})
        return decision

    def chat(self, owner, sid, question, progress=None, *, request_id=None):
        if self.store.retail:
            if not self.store.rows("SELECT 1 FROM retail_sessions WHERE owner=? AND sid=? AND expires>?",
                                   owner,sid,time.time()):
                raise ValueError("请先核验客户身份")
            question = retail_flow.alias_question(self.store,owner,question)
        elif owner not in ("alice", "bob") or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", sid):
            raise ValueError("无效会话")
        if not question.strip() or len(question) > 500:
            raise ValueError("请提交 1 到 500 个字符")
        start = time.perf_counter()
        with self.store.lanes[hash((owner, sid)) % len(self.store.lanes)]:
            t = Turn(owner, sid, question.strip(), {}, self.version, learn=self.learn)
            if request_id is not None and not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", request_id):
                raise ValueError("无效请求编号")
            mode = "live:grounded:tasks" if self.routed else "limited" if self.limited else "simulation"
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
    return Service(Store(os.getenv("HARNESS_DB", ".harness/retail.sqlite"), cache),
                   model, DEFAULT_VERSION, kb,
                   limited=model is None and not simulation)
