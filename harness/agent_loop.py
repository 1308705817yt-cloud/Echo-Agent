"""固定策略与自主策略共用一次只读动作和同一套结束条件。"""
from copy import deepcopy
from dataclasses import replace
from functools import partial

from .common import Blocked
from .planner import attempts, choose
from .read_tools import execute
from .state import Decision
from .verification import VerificationInput, coverage, outcome, verify


MAX_REPLANS = 3


def record_findings(t, findings):
    waiting = [f.topic for f in findings if f.status == "need_order"]
    if waiting:
        t.business.memory.update(agent_waiting=waiting, awaiting_reads=["get_order"], agent_fields=dict.fromkeys(t.plan.fields, True))
    t.evidence.facts = [item.fact() for item in findings]
    t.evidence.read_order = t.business.authorized_order
    return outcome(findings)


def finish(t, findings, stop=""):
    status = record_findings(t, findings)
    t.evidence.sources = list(dict.fromkeys(f.source for f in findings if f.source))
    if t.plan.strategy != "dialogue":
        items = coverage(t.evidence, findings)
        t.evidence.coverage = items
        t.trace.record(dict(stage="coverage", items=items, total=len(items),
                            answered=sum(i["supported"] for i in items)))
    if stop:
        t.trace.record(dict(stage="stop", reason=stop))
        return Decision("stop", "blocked", {"reason": stop})
    if t.plan.read_guard:
        if t.plan.read_guard == "reference":
            return Decision("reads", status)
        return Decision("deferred", "clarify")
    if t.plan.fixed and any(x.status == "unavailable" for x in findings):
        t.business.reason = "部分问题缺少可靠依据" if len(findings) > 1 else "现有资料无法确认该问题"
        return "tickets"
    if t.plan.refund_part and status == "resolved":
        return "orders"
    return Decision("reads", status)


def replan(t, reason):
    if t.execution.replans >= MAX_REPLANS:
        return False
    t.execution.replans += 1
    t.execution.feedback = reason
    t.trace.record(dict(stage="replan", reason=reason, count=t.execution.replans))
    return True


def supplement_delivery(t, obs):
    goals = t.plan.read_topics
    if (obs["tool"] == "get_logistics" and obs["status"] == "ok" and "eta" in t.plan.fields
            and not obs["has_eta"] and "配送时效" not in goals
            and not (t.understanding and "配送时效" in t.understanding.excluded)
            and len(goals) + len(t.plan.gaps) < 6):
        t.plan = replace(t.plan, read_topics=(*goals, "配送时效"))
        return True
    return False


def check(t):
    return verify(VerificationInput(t.query, t.business.order_id, t.plan, t.evidence))


def execute_read(t, tools, action, rank=None):
    obs = execute(action, order_id=t.business.order_id,
                  ticket=t.business.ticket_ref or t.business.memory.get("ticket", ""),
                  retry=attempts(t.evidence.observations, action), index=len(t.evidence.calls),
                  call=partial(tools.call, t), rank=rank)
    t.evidence.observations.append(obs)
    if action.tool == "get_order" and obs["status"] == "blocked":
        t.business.memory.pop("order_id", None)
    return obs


def collect_records(t, tools, topics):
    """按业务依赖核验本批字段。只有本批要求的缺失字段可以重试。"""
    tried = set()
    while len(t.evidence.calls) < t.execution.tool_limit:
        findings, available = check(t)
        requested = {a for f in findings if f.topic in topics for a in f.missing}
        ready = [a for a in available if a in requested and a not in tried
                 and attempts(t.evidence.observations, a) < 2]
        if not ready:
            break
        action = ready[0]
        tried.add(action)
        t.trace.record(dict(stage="action", planner="dialogue", **action.model_dump()))
        execute_read(t, tools, action)
    findings, _ = check(t)
    t.trace.record(dict(stage="verify", goals=[x.summary() for x in findings]))
    if len(t.execution.route) >= t.execution.max_steps:
        return finish(t, findings, "已达执行步数上限，剩余问题尚未核实。")
    return finish(t, findings) if any(f.status == "blocked" for f in findings) else "converse"


def advance(t, tools, model, *, ordered=False):
    findings, available = check(t)
    if not available:
        return finish(t, findings)
    if len(t.evidence.calls) >= t.execution.tool_limit:
        return finish(t, findings, "已达工具调用上限，请分开咨询。")
    try:
        action = available[0] if t.plan.fixed or ordered else choose(
            model, t.model_context, deepcopy(t.evidence.observations), available,
            [x.summary() for x in findings], feedback=t.execution.feedback,
            remaining=min(t.execution.max_steps-len(t.execution.route)+1,
                          t.execution.tool_limit-len(t.evidence.calls)))
    except Exception as exc:
        t.trace.record(dict(stage="fallback", target="partial", error=type(exc).__name__))
        t.degrade()
        return finish(t, findings, "规划服务不可用，剩余问题尚未核实。")
    strategy = ("fixed" if t.plan.fixed else "ordered_retry" if ordered else
                "single" if len(available) == 1 else "model" if model is not None else "local")
    t.trace.record(dict(stage="action", **action.model_dump(), planner=strategy))
    feedback = ""
    if action.tool == "finish":
        feedback = "仍有可核实的目标，请从可执行动作中选择。"
    else:
        t.execution.feedback = ""
        rank = partial(tools.rank, t) if t.execution.learn and t.plan.fixed and len(t.plan.read_topics) == 1 else None
        obs = execute_read(t, tools, action, rank)
        if obs["status"] == "abstain":
            return Decision("abstain", "clarify")
        if obs["status"] == "blocked" and t.plan.fixed:
            raise Blocked(t.evidence.calls[obs["index"]].error)
        if supplement_delivery(t, obs):
            feedback = "物流未给出预计送达时间，补查配送时效，保留日期限制。"
        findings, available = check(t)
        if obs["status"] == "retry" or (action.tool == "search_policy" and
                any(x.topic == action.topic and not x.values for x in findings)):
            feedback = "上一次查询失败或证据不足，选择其他目标或有限重试。"
    exhausted = bool(feedback and not t.plan.fixed and not replan(t, feedback))
    t.trace.record(dict(stage="verify", goals=[x.summary() for x in findings]))
    if not available:
        return finish(t, findings)
    if exhausted:
        return finish(t, findings, "重规划次数已达上限。")
    if len(t.execution.route) >= t.execution.max_steps or len(t.evidence.calls) >= t.execution.tool_limit:
        return finish(t, findings, "执行预算已用完，请分开咨询。")
    return "reads" if t.plan.fixed else "agent"
