"""版本化断点。身份、原始提问、运行句柄和审计日志均不属于恢复载荷。"""
from dataclasses import asdict, dataclass, fields, replace

from .privacy import redact
from .state import (BusinessState, Evidence, ExecutionPlan, ExecutionState, FinalResult,
                    ToolResult, Trace, Understanding, VerifiedFact)


@dataclass(frozen=True, slots=True)
class Checkpoint:
    schema: int
    understanding: dict | None
    plan: dict
    execution: dict
    business: dict
    evidence: dict
    result: dict | None

    @classmethod
    def capture(cls, t):
        plan = asdict(t.plan)
        plan["fields"] = {key: True for key in t.plan.fields}
        plan["focus"] = redact(plan["focus"])
        plan["refund_part"] = redact(plan["refund_part"])
        plan["excluded"] = [redact(x) for x in plan["excluded"]]
        return cls(2, t.understanding.model_dump(mode="json", include=set(Understanding.model_fields)) if t.understanding else None,
                   plan, asdict(t.execution), asdict(t.business), asdict(t.evidence),
                   asdict(t.result) if t.result else None)

    def restore(self, t):
        if self.schema != 2:
            raise ValueError("不支持的断点版本")
        t.understanding = Understanding.model_validate(self.understanding) if self.understanding else None
        # 旧版 schema 2 在所有模式下都会序列化已移除的规划字段。
        plan = self.plan.copy()
        plan.pop("catalog", None)
        plan.pop("requests", None)
        execution = self.execution.copy()
        # 旧对话断点只沿用已查证据、预算和授权，未发布草稿交由模型重新作答。
        if "review_count" in execution:
            execution["model_calls"] = execution.pop("review_count")
        jobs = execution.pop("lookups", [])
        if execution["next_node"] == "lookup" and jobs and not execution.get("inquiries"):
            execution["inquiries"] = [dict(need=[], search=[j["query"] for j in jobs if j["query"]],
                                           read=[j["topic"] for j in jobs if j["topic"]])]
        for field in ("prior_evidence", "retained", "drafts", "whole", "goal_history"):
            execution.pop(field, None)
        if execution["next_node"] == "review_drafts":
            execution.update(next_node="converse", feedback="请根据当前证据重新作答。")
        if plan.get("strategy") == "iterative" or execution.get("next_node") in ("collect", "assess"):
            raise ValueError("此断点使用已移除的只读协议，无法继续执行")
        t.plan = ExecutionPlan(**plan)
        prior_reply = execution.pop("read_reply", "")
        t.execution = ExecutionState(**execution)
        t.business = BusinessState(**self.business)
        evidence = self.evidence.copy()
        evidence["calls"] = [ToolResult(**c) for c in evidence["calls"]]
        evidence["facts"] = [VerifiedFact(**f) for f in evidence.get("facts", [])]
        evidence.setdefault("legacy_read_reply", prior_reply)
        t.evidence = Evidence(**evidence)
        if self.result:
            t.result = FinalResult(**{**self.result, "sources": tuple(self.result["sources"])})
        if t.done != (t.execution.next_node == "finalize"):
            raise ValueError("断点与执行阶段不一致")


def restore_legacy(t, data):
    """一次性读取旧版平铺断点。新版执行不会从日志反推语义或授权。"""
    def select(cls):
        return {f.name: data[f.name] for f in fields(cls) if f.name in data}

    t.plan = ExecutionPlan(**select(ExecutionPlan))
    t.business = BusinessState(**select(BusinessState))
    e = t.execution
    e.route = data.get("route", [])
    e.degraded, e.learn = data.get("degraded", False), data.get("learn", True)
    if t.intent in ("security", "restricted"):
        e.bound_question = "[敏感内容已省略]"
    else:
        e.bound_question = data.get("bound_question", "")
    old_calls, old_events = data.get("trace", []), data.get("inference", [])
    t.trace = Trace(old_calls, old_events)
    for event in old_events:
        e.charged_tokens += event.get("charged_tokens", 0)
        e.reported_tokens += event.get("input_tokens", 0) + event.get("output_tokens", 0)
        e.assisted |= event["stage"] == "experience"
        if event["stage"] == "coverage":
            t.evidence.coverage = event["items"]
    t.evidence.calls = [ToolResult(c["tool"], c["arguments"], c.get("result"), c.get("error", ""))
                        for c in old_calls]
    t.evidence.sources = data.get("sources", [])
    agent = data.get("agent", {})
    if agent:
        t.plan = replace(t.plan, strategy="fixed" if agent.get("fixed") else "autonomous",
                         read_topics=tuple(agent["goals"]), gaps=tuple(agent.get("gaps", [])),
                         fields=tuple(k for k in ("eta", "carrier", "tracking") if agent.get(k)))
        t.evidence.observations = agent.get("observations", [])
        e.feedback, e.replans = agent.get("feedback", ""), agent.get("replans", 0)
    if data.get("done"):
        t.result = FinalResult(data["answer"], data["outcome"], tuple(t.evidence.sources))
        e.next_node = "finalize"
    elif t.business.reason:
        t.evidence.legacy_read_reply = data.get("answer", "")
        e.next_node = "tickets"
    elif agent:
        e.next_node = "reads" if t.plan.fixed else "agent"
    elif t.intent == "refund" and not t.plan.refund_part:
        e.next_node = "compliance" if "orders" in e.route else "orders"
    elif t.intent == "order_summary":
        e.next_node = "summary"
    elif t.intent in ("cancel", "profile", "chat", "restricted", "clarify", "unclear", "too_many"):
        e.next_node = "general"
    elif t.intent == "faq" and not data.get("parts"):
        e.next_node = "knowledge"
    else:
        # 旧版没有结构化证据的复合读写不能猜测或自动补做写操作。
        t.plan = replace(t.plan, intent="unclear")
        e.next_node = "general"
