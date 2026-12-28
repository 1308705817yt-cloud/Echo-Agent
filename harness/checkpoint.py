"""版本化断点。身份、原始提问、运行句柄和审计日志均不属于恢复载荷。"""
from dataclasses import asdict, dataclass, fields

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
        # 旧版 schema 2 在所有模式下都会序列化已移除的规划字段。
        plan = self.plan.copy()
        plan.pop("catalog", None)
        plan.pop("requests", None)
        execution = self.execution.copy()
        if execution.get("tasks") and not self.result and "corrections" not in execution:
            raise ValueError("此断点的答复协议已变更")
        # 当前固定流程和任务流程曾写入空的旧字段，非空旧指令不能降为固定流程续跑。
        semantic = dict(self.understanding or {})
        if (plan.pop("read_guard", "") or semantic.pop("segments", ())
                or execution.pop("replans", 0) or execution.pop("feedback", "")
                or plan.get("strategy", "") not in ("", "fixed", "routed")
                or execution["next_node"] in ("agent", "collect", "assess", "review_drafts", "converse", "lookup")):
            raise ValueError("此断点使用已移除的只读协议，无法继续执行")
        for field in ("response_mode", "draft", "repaired", "revisions", "pinned", "loop_history", "prior_evidence", "retained", "drafts", "whole", "goal_history"):
            execution.pop(field, None)
        t.understanding = Understanding.model_validate(semantic) if self.understanding is not None else None
        t.plan = ExecutionPlan(**plan)
        t.execution = ExecutionState(**execution)
        t.business = BusinessState(**self.business)
        evidence = self.evidence.copy()
        evidence["calls"] = [ToolResult(**c) for c in evidence["calls"]]
        evidence["facts"] = [VerifiedFact(**f) for f in evidence.get("facts", [])]
        if evidence.pop("legacy_read_reply", ""):
            raise ValueError("断点包含已停用的历史答复")
        t.evidence = Evidence(**evidence)
        if self.result:
            t.result = FinalResult(**{**self.result, "sources": tuple(self.result["sources"])})
        if t.done != (t.execution.next_node == "finalize"):
            raise ValueError("断点与执行阶段不一致")


def restore_completed(t, data):
    """未版本化的记录仅可继续归档已完成的答复，不推断下一步操作。"""
    if data.get("done") is not True:
        raise ValueError("旧版断点缺少可靠的执行阶段")

    def select(cls):
        return {f.name: data[f.name] for f in fields(cls) if f.name in data}

    t.plan = ExecutionPlan(**select(ExecutionPlan))
    t.business = BusinessState(**select(BusinessState))
    t.execution.route = data.get("route", [])
    t.execution.degraded = data.get("degraded", False)
    t.execution.learn = data.get("learn", True)
    t.execution.bound_question = ("[敏感内容已省略]" if t.intent in ("security", "restricted")
                                  else data.get("bound_question", ""))
    t.trace = Trace(data.get("trace", []), data.get("inference", []))
    t.evidence.calls = [ToolResult(c["tool"], c["arguments"], c.get("result"), c.get("error", ""))
                        for c in t.trace.tools]
    t.execution.reported_tokens = sum(e.get("input_tokens", 0) + e.get("output_tokens", 0)
                                      for e in t.trace.events)
    t.execution.assisted = any(e.get("stage") == "experience" for e in t.trace.events)
    t.evidence.sources = data.get("sources", [])
    t.result = FinalResult(data["answer"], data["outcome"], tuple(t.evidence.sources))
    t.execution.next_node = "finalize"
