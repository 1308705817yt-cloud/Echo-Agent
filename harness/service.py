"""客服应用组装语义、执行、策略、工具与回答层。"""
from functools import partial
import os
import re
import time

from . import retail_flow, claims, quality, response_review, tasks
from .archive import finalize
from .business import Tools
from .common import uid
from .dialogue import check_access
from .engine import Node, compile_flow
from .knowledge import Knowledge, LocalEmbedding
from .model import DeepSeek, DEFAULT_VERSION
from .runtime import Conflict, Run
from .state import Decision, Turn
from .store import Store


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
        self.nodes = {"router": Node("识别需求", self.router)}
        self.nodes["tickets"] = Node("提交人工工单", self.tickets, writes=True)
        if self.store.retail:
            self.nodes["retail_proposal"] = Node("核对办理明细", partial(retail_flow.proposal, self.tools), writes=True)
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
                "final_review": Node("核对答复范围与事实归属", partial(response_review.run, self.model, self.tools, claims.can_supplement, claims.supplement)),
            })
        self.graph = compile_flow(self.store, self.nodes, self.sync_session)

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

    def router(self, t):
        return retail_flow.route(self, t)

    def tickets(self, t):
        if t.plan.decline_handoff:
            return Decision("checked", "clarify", {"text": "按您的要求未转人工。"})
        self.tools.create_ticket(t)
        return Decision("checked", "handoff", {"text": "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."})

    def chat(self, owner, sid, question, progress=None, *, request_id=None):
        if self.store.retail:
            if not self.tools.active_session(owner, sid):
                raise ValueError("请先核验客户身份")
            question = retail_flow.alias_question(self.store,owner,question)
        elif self.tools.record_reader is None or not self.routed:
            raise ValueError("只读实验必须绑定数据源和模型")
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
            if t.execution.next_node not in self.nodes and t.execution.next_node != "finalize":
                run.failed(t, Conflict())
                raise Conflict("断点执行阶段不可用")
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
