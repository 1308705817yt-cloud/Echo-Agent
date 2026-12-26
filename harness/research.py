"""从路由决定构建执行计划。以新计划表示调整，不持有会话。"""
from dataclasses import replace
import re

from .binding import BoundQuery
from .goals import initialize
from .interpretation import RouteDecision
from .state import ExecutionPlan
from .offline import NEGATED_HUMAN, DENIED_COMPLAINT
from .planning import clauses
from .consent import DENIAL, REQUEST


def build_plan(bound: BoundQuery, decision: RouteDecision, record, *, fixed):
    topics = decision.topics
    plan = ExecutionPlan(intent=decision.intent, focus=decision.focus, excluded=decision.excluded,
                         read_topics=topics, refund_part=decision.refund_part,
                         decline_handoff=decision.decline_handoff, read_guard=decision.read_guard)
    if decision.read_guard:
        record(dict(stage="read_guard", reason=decision.read_guard, topics=list(topics or ())))
        if decision.read_guard in ("uncertain", "segments"):
            # 不从整句恢复订单主题、无效分句或未核实的请求。
            record(dict(stage="goals", topics=list(topics), fields=[], gaps=[]))
            return replace(plan, strategy="fixed" if fixed else "autonomous")
    if topics is None and not decision.degraded:
        plan = prepare_compound(plan, bound.question)
    if bound.legacy_topics and plan.intent in ("order", "logistics", "faq", "refund_status"):
        plan = replace(plan, read_topics=bound.legacy_topics)
    return initialize(plan, bound, decision, record, fixed=fixed)


def prepare_compound(plan, raw):
    """识别混合申请中的操作分句。其余查询仍走统一的只读执行器。"""
    if plan.intent not in ("order", "logistics", "faq", "refund_status", "exchange", "refund", "no_refund"):
        return plan
    question = DENIED_COMPLAINT.sub("", NEGATED_HUMAN.sub("", plan.focus or raw))
    if plan.intent == "no_refund":
        question = DENIAL.sub("", question)
        question = re.sub(r"不退了|别退了|先不退", "", question)
        if re.search(REQUEST, question):
            return plan
    parts = clauses(question)
    if len(parts) > 6:
        return replace(plan, intent="too_many")
    actions = [p for p in parts if re.search(REQUEST, p)]
    if actions and plan.focus:
        return replace(plan, intent="unclear")
    if plan.refund_part and len(parts) == 2 and re.search(
            r"没(?:有)?(?:送到|收到|到货|发货)|还未发货", parts[0]) and plan.refund_part == parts[1]:
        return replace(plan, intent="refund", refund_part="")
    return plan
