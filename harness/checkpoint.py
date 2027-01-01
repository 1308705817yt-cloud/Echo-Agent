"""零售与外部只读任务的节点断点。身份及审计轨迹不作为业务证据恢复。"""
from dataclasses import asdict, dataclass

from .state import BusinessState, Evidence, ExecutionPlan, ExecutionState, FinalResult, ToolResult

SCHEMA = 3


@dataclass(frozen=True, slots=True)
class Checkpoint:
    schema: int
    plan: dict
    execution: dict
    business: dict
    evidence: dict
    result: dict | None

    @classmethod
    def capture(cls, t):
        return cls(SCHEMA, asdict(t.plan), asdict(t.execution), asdict(t.business),
                   asdict(t.evidence), asdict(t.result) if t.result else None)

    @classmethod
    def decode(cls, data, *, retail):
        checkpoint = cls(**data)
        if checkpoint.schema != SCHEMA or checkpoint.execution.get("retail") is not retail:
            raise ValueError("断点版本或数据源不匹配")
        return checkpoint

    def restore(self, t):
        t.plan = ExecutionPlan(**self.plan)
        t.execution = ExecutionState(**self.execution)
        t.business = BusinessState(**self.business)
        evidence = self.evidence.copy()
        evidence["calls"] = [ToolResult(**c) for c in evidence["calls"]]
        t.evidence = Evidence(**evidence)
        if self.result:
            t.result = FinalResult(**{**self.result, "sources": tuple(self.result["sources"])})
        if t.done != (t.execution.next_node == "finalize"):
            raise ValueError("断点与执行阶段不一致")
