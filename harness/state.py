"""一轮会话的正式数据契约。运行状态不持有数据库、模型或图执行器。"""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable
from uuid import uuid4

from .common import ToolStatus


@dataclass(frozen=True, slots=True)
class RequestContext:
    owner: str
    sid: str
    question: str
    version: str


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    intent: str = "unknown"
    decline_handoff: bool = False


@dataclass(slots=True)
class ExecutionState:
    next_node: str = "router"
    route: list[str] = field(default_factory=list)
    max_steps: int = 10
    tool_limit: int = 16
    token_limit: int = 32768
    charged_tokens: int = 0
    reported_tokens: int = 0
    degraded: bool = False
    learn: bool = True
    assisted: bool = False
    bound_question: str = ""
    model_calls: int = 0
    review_draft: dict = field(default_factory=dict)
    # 任务、补查更正和待归档摘要跟随图断点，不从日志恢复。
    branch: str = ""
    retail: bool = False
    scoped_policy: bool = False
    allow_proposal: bool = False
    retail_request: dict = field(default_factory=dict)
    retail_quote: dict = field(default_factory=dict)
    translate_policy: bool = False
    scope: dict = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)
    selection: dict = field(default_factory=dict)
    tasks: list[dict] = field(default_factory=list)
    excluded_ids: list[str] = field(default_factory=list)
    unavailable_tools: list[str] = field(default_factory=list)
    rounds: int = 0
    expanded_title: bool = False
    supplement: dict = field(default_factory=dict)
    partial: str = ""
    next_summary: dict = field(default_factory=dict)
    corrections: list[dict] = field(default_factory=list)

    @property
    def lookup_tasks(self):
        return [*self.tasks, self.supplement] if self.supplement else self.tasks


@dataclass(slots=True)
class BusinessState:
    memory: dict = field(default_factory=dict)
    order_id: str = ""
    authorized_order: str = ""
    ticket: str = ""
    reason: str = ""
    emotion: str = "normal"
    priority: str = "normal"

    def bind_order(self, oid):
        self.authorized_order = oid
        self.memory["order_id"] = oid
        previous = self.memory.get("recent_orders", [])
        # 仅保留查验过的编号，后续跨轮指代仍须按当前身份重新查库。
        self.memory["recent_orders"] = [oid, *(x for x in previous if x != oid)]


@dataclass(frozen=True, slots=True)
class ToolResult:
    tool: str
    arguments: dict
    value: object = None
    error: str = ""
    queried_at: str = ""
    status: ToolStatus = ToolStatus.SUCCESS

    def __post_init__(self):
        status = ToolStatus(self.status)
        if self.error and status == ToolStatus.SUCCESS:
            raise ValueError("失败的工具结果缺少错误状态")
        if not self.error and status != ToolStatus.SUCCESS:
            raise ValueError("失败的工具结果缺少错误说明")
        object.__setattr__(self, "status", status)


@dataclass(slots=True)
class Evidence:
    calls: list[ToolResult] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Decision:
    """业务或核验层的终止决定，不含面向客户的文案。"""
    kind: str
    outcome: str = "resolved"
    data: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FinalResult:
    answer: str
    outcome: str
    sources: tuple[str, ...] = ()


@dataclass(slots=True)
class Trace:
    """仅供审计和展示，日志快照不能修改实际证据。"""
    tools: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    def record(self, event):
        self.events.append(deepcopy(event))

    def tool(self, event):
        self.tools.append(deepcopy(event))


@dataclass(frozen=True, slots=True)
class ModelContext:
    """模型只可查询剩余预算、累计用量、追加事件，不能改写执行路线或授权。"""
    remaining: Callable[[], int]
    charge: Callable[[int, int], None]
    record: Callable[[dict], None]

    @classmethod
    def bind(cls, execution, trace):
        def charge(charged, reported):
            if type(charged) is not int or type(reported) is not int or min(charged, reported) < 0:
                raise ValueError("无效的模型用量")
            execution.charged_tokens += charged
            execution.reported_tokens += reported

        return cls(lambda: execution.token_limit - execution.charged_tokens, charge, trace.record)


@dataclass(slots=True, init=False)
class Turn:
    request: RequestContext
    plan: ExecutionPlan
    execution: ExecutionState
    evidence: Evidence
    business: BusinessState
    result: FinalResult | None
    trace: Trace
    id: str

    def __init__(self, owner, sid, question, memory, version, *, learn=True, order_id="", degraded=False):
        self.request = RequestContext(owner, sid, question, version)
        self.id = uuid4().hex
        self.plan = ExecutionPlan()
        self.execution = ExecutionState(learn=learn, degraded=degraded)
        self.evidence = Evidence()
        self.business = BusinessState(memory=memory, order_id=order_id)
        self.trace = Trace()
        self.result = None

    @property
    def model_context(self):
        return ModelContext.bind(self.execution, self.trace)

    @property
    def question(self):
        return self.execution.bound_question or self.request.question

    @property
    def intent(self):
        return self.plan.intent

    @property
    def done(self):
        return self.result is not None

    def degrade(self):
        self.execution.degraded = True
        self.execution.learn = False
