"""按序核验离线模拟和明确业务命令依赖的只读证据。"""
import re
from dataclasses import replace
from functools import partial

from .common import Blocked
from .knowledge import SPEC, scoped_query
from .planning import include_price
from .privacy import redact
from .read_tools import execute
from .state import Decision
from .verification import VerificationInput, coverage, outcome, verify


def finish(t, findings, stop=""):
    waiting = [f.topic for f in findings if f.status == "need_order"]
    if waiting:
        t.business.memory.update(agent_waiting=waiting, agent_fields=dict.fromkeys(t.plan.fields, True))
    t.evidence.facts = [item.fact() for item in findings]
    t.evidence.read_order = t.business.authorized_order
    status = outcome(findings)
    t.evidence.sources = list(dict.fromkeys(f.source for f in findings if f.source))
    items = coverage(t.evidence, findings)
    t.evidence.coverage = items
    t.trace.record(dict(stage="coverage", items=items, total=len(items),
                        answered=sum(i["supported"] for i in items)))
    if stop:
        t.trace.record(dict(stage="stop", reason=stop))
        return Decision("stop", "blocked", {"reason": stop})
    if any(x.status == "unavailable" for x in findings):
        t.business.reason = "部分问题缺少可靠依据" if len(findings) > 1 else "现有资料无法确认该问题"
        return "tickets"
    if t.plan.refund_part and status == "resolved":
        return "orders"
    return Decision("reads", status)


def supplement_delivery(t, obs):
    goals = t.plan.read_topics
    if (obs["tool"] == "get_logistics" and obs["status"] == "ok" and "eta" in t.plan.fields
            and not obs["has_eta"] and "配送时效" not in goals
            and not (t.understanding and "配送时效" in t.understanding.excluded)
            and len(goals) + len(t.plan.gaps) < 6):
        t.plan = replace(t.plan, read_topics=(*goals, "配送时效"))


def check(t):
    return verify(VerificationInput(t.query, t.business.order_id, t.plan, t.evidence))


def execute_read(t, tools, action, rank=None):
    obs = execute(action, order_id=t.business.order_id,
                  ticket=t.business.ticket_ref or t.business.memory.get("ticket", ""),
                  index=len(t.evidence.calls),
                  call=partial(tools.call, t), rank=rank)
    t.evidence.observations.append(obs)
    if action.tool == "get_order" and obs["status"] == "blocked":
        t.business.memory.pop("order_id", None)
    return obs


def advance(t, tools):
    findings, available = check(t)
    if not available:
        return finish(t, findings)
    if len(t.evidence.calls) >= t.execution.tool_limit:
        return finish(t, findings, "已达工具调用上限，请分开咨询。")
    action = available[0]
    t.trace.record(dict(stage="action", tool=action.tool, topic=action.topic, planner="fixed"))
    rank = partial(tools.rank, t) if t.execution.learn and len(t.plan.read_topics) == 1 else None
    obs = execute_read(t, tools, action, rank)
    if obs["status"] == "abstain":
        return Decision("abstain", "clarify")
    if obs["status"] == "blocked":
        raise Blocked(t.evidence.calls[obs["index"]].error)
    supplement_delivery(t, obs)
    findings, available = check(t)
    t.trace.record(dict(stage="verify", goals=[x.summary() for x in findings]))
    if not available:
        return finish(t, findings)
    if len(t.execution.route) >= t.execution.max_steps or len(t.evidence.calls) >= t.execution.tool_limit:
        return finish(t, findings, "执行预算已用完，请分开咨询。")
    return "reads"


def summary(t, tools):
    row = tools.call(t, "get_order", order_id=t.business.order_id)
    logistics = tools.call(t, "get_logistics", order_id=t.business.order_id)
    data = dict(product=row["商品"], location=logistics["最新物流"], payment=row.get("退款状态", ""))
    if include_price(t.query, t.plan.excluded):
        data["price"] = row["价格"]
    return Decision("summary", "clarify", data)


def knowledge(t, tools):
    # 未归类的单句使用脱敏原文检索，不能据此进入交易流程。
    q = redact(t.query)
    if SPEC.search(q) and t.business.order_id and (t.business.order_id in t.question or re.search("这单|这件|它的|这个商品|这款|这副|这笔", q)):
        row = tools.call(t, "get_order", order_id=t.business.order_id)
        q = scoped_query(q, row["商品"])
        if not q:
            raise Blocked("商品与订单不一致，无法确认")
    hits = tools.call(t, "search_policy", question=q)
    if t.execution.learn:
        hits = tools.rank(t, hits)
        if hits is None:
            return Decision("abstain", "clarify")
    if not hits:
        if (t.business.order_id and t.business.order_id in q and not SPEC.search(q)
                and not re.search("耳机|保修|发票|政策|规格|功能|投诉|退款|人工", q)):
            return "summary"
        raise Blocked("现有资料无法确认该问题")
    t.evidence.sources = [hits[0]["source"]]
    return Decision("knowledge", data={"text": hits[0]["text"]})
