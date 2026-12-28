"""一轮会话的正式数据契约。运行状态不持有数据库、模型或图执行器。"""
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .common import ToolStatus


@dataclass(frozen=True, slots=True)
class RequestContext:
    owner: str
    sid: str
    question: str
    version: str


ReadTopic = Literal["方案比较", "订单", "实付", "物流", "退款进度", "退款资格", "退款条件", "退款到账", "换货",
                    "退货运费", "退货寄回", "运费", "发票", "修改发票", "配送时效",
                    "修改地址", "取消订单", "包装破损", "缺件", "拒收", "续航", "充电",
                    "配对", "保修", "防水", "降噪", "材质", "容量", "其他"]


class Understanding(BaseModel):
    """离线分类结果。数组字段在构造和断点恢复时统一为不可变元组。"""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    @field_validator("topics", "fields", "excluded", mode="before")
    @classmethod
    def freeze_arrays(cls, value):
        return tuple(value) if isinstance(value, list) else value

    confidence: float = Field(ge=0, le=1)
    emotion: Literal["angry", "anxious", "normal"]
    urgent: bool
    intent: Literal["faq", "order", "logistics", "refund", "profile", "human", "complaint",
                    "chat", "unknown", "exchange", "refund_status", "ticket_status", "options", "too_many"]
    topics: tuple[ReadTopic, ...] = Field(max_length=6)
    fields: tuple[Literal["单号", "承运商", "预计送达"], ...] = Field(default_factory=tuple, max_length=3)
    reference: Literal["本句指定", "最近一笔", "前一笔", "最早一笔", "不涉及", "不明"]
    excluded: tuple[Literal["退款", "人工", "投诉", ReadTopic], ...] = Field(max_length=9)


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    intent: str = "unknown"  # 经校验的执行意图，保留原始分类供核对
    focus: str = ""
    excluded: tuple[str, ...] = ()
    read_topics: tuple[str, ...] | None = None
    gaps: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()
    strategy: Literal["fixed", "routed", ""] = ""
    refund_part: str = ""
    decline_handoff: bool = False

    def __post_init__(self):
        # 断点中的数组和旧版字段开关在边界归一化，计划内不保留可变容器。
        for name in ("excluded", "read_topics", "gaps", "fields"):
            value = getattr(self, name)
            if name == "fields" and isinstance(value, dict):
                value = [k for k, enabled in value.items() if enabled]
            if value is not None and not isinstance(value, tuple):
                object.__setattr__(self, name, tuple(value))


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
    # 任务、补查更正和待归档摘要跟随图断点，不从日志恢复。
    branch: str = ""
    retail: bool = False
    allow_proposal: bool = False
    retail_request: dict = field(default_factory=dict)
    retail_quote: dict = field(default_factory=dict)
    translate_policy: bool = False
    scope: dict = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)
    selection: dict = field(default_factory=dict)
    check_refund: bool = False
    tasks: list[dict] = field(default_factory=list)
    excluded_ids: list[str] = field(default_factory=list)
    unavailable_tools: list[str] = field(default_factory=list)
    rounds: int = 0
    expanded_title: bool = False
    supplement: dict = field(default_factory=dict)
    partial: str = ""
    next_summary: dict = field(default_factory=dict)
    corrections: list[dict] = field(default_factory=list)
    checks: list[dict] = field(default_factory=list)

    @property
    def lookup_tasks(self):
        return [*self.tasks, self.supplement] if self.supplement else self.tasks


@dataclass(slots=True)
class BusinessState:
    memory: dict = field(default_factory=dict)
    order_id: str = ""
    authorized_order: str = ""
    pending: dict = field(default_factory=dict)
    review_cents: int = 0
    ticket_ref: str = ""
    ticket: str = ""
    appended: bool = False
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
        # 旧断点只有错误文案，无法据此确认整单失权。后续读取仍逐次检查归属。
        status = ToolStatus(self.status)
        if self.error and status == ToolStatus.SUCCESS:
            status = ToolStatus.BLOCKED
        if not self.error and status != ToolStatus.SUCCESS:
            raise ValueError("失败的工具结果缺少错误说明")
        object.__setattr__(self, "status", status)


@dataclass(frozen=True, slots=True)
class VerifiedFact:
    """核验完成时选定的事实。后续交易步骤不再改变只读部分的结论。"""
    topic: str
    status: str
    detail: str
    values: dict
    source: str


@dataclass(slots=True)
class Evidence:
    facts: list[VerifiedFact] = field(default_factory=list)
    read_order: str = ""
    calls: list[ToolResult] = field(default_factory=list)
    observations: list[dict] = field(default_factory=list)
    coverage: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)

    def latest(self, tool):
        return next((c.value for c in reversed(self.calls) if c.tool == tool and not c.error), None)


@dataclass(frozen=True, slots=True)
class PolicyInput:
    """策略只看到本次授权需要的字段，不持有会话、执行器或日志。"""
    request: RequestContext
    question: str
    order_id: str
    authorized_order: str
    degraded: bool
    review_cents: int
    refund_part: str
    quote_order: str
    quote_cents: int
    quote_until: float
    calls: tuple[ToolResult, ...]


@dataclass(frozen=True, slots=True)
class Decision:
    """业务或核验层的终止决定，不含面向客户的文案。"""
    kind: str
    outcome: str = "resolved"
    data: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ResponseInput:
    """只包含向客户表达结果所需的事实，不提供会话记忆、授权、日志或执行句柄。"""
    plan: ExecutionPlan
    question: str
    query: str
    degraded: bool
    authorized_order: str
    review_cents: int
    ticket: str
    appended: bool
    reason: str
    emotion: str
    priority: str
    partial: str
    read_order: str
    facts: tuple[VerifiedFact, ...]
    order: dict | None
    logistics: dict | None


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
    understanding: Understanding | None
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
        self.understanding = None
        self.plan = ExecutionPlan()
        self.execution = ExecutionState(learn=learn, degraded=degraded)
        self.evidence = Evidence()
        self.business = BusinessState(memory=memory, order_id=order_id)
        self.trace = Trace()
        self.result = None

    def response_input(self):
        b, evidence = self.business, self.evidence
        refund = self.intent == "refund"
        return ResponseInput(
            plan=self.plan, question=self.question, query=self.query, degraded=self.execution.degraded,
            authorized_order=b.authorized_order, review_cents=b.review_cents, ticket=b.ticket,
            appended=b.appended, reason=b.reason, emotion=b.emotion, priority=b.priority,
            partial=self.execution.partial, read_order=evidence.read_order, facts=tuple(deepcopy(evidence.facts)),
            order=deepcopy(evidence.latest("get_order")) if refund else None,
            logistics=deepcopy(evidence.latest("get_logistics")) if refund else None)

    def policy_input(self, *, include_checks=True):
        b = self.business
        return PolicyInput(self.request, self.question, b.order_id, b.authorized_order,
                           self.execution.degraded, b.review_cents, self.plan.refund_part,
                           b.pending.get("order_id", ""), b.pending.get("cents", 0),
                           b.pending.get("until", 0), tuple(deepcopy(self.evidence.calls)) if include_checks else ())

    @property
    def model_context(self):
        return ModelContext.bind(self.execution, self.trace)

    @property
    def question(self):
        return self.execution.bound_question or self.request.question

    @property
    def query(self):
        return self.plan.focus or self.question

    @property
    def intent(self):
        return self.plan.intent

    @property
    def done(self):
        return self.result is not None

    def degrade(self):
        self.execution.degraded = True
        self.execution.learn = False
        self.business.pending = {}
        self.business.memory.pop("pending", None)
        if self.business.memory.get("awaiting") == "refund":
            self.business.memory.pop("awaiting")
