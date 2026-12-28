"""选择受保护入口、明确命令、语义分类或只读降级。只返回路由决定。"""
from dataclasses import replace
import re

from .binding import BoundQuery
from .consent import DENIAL, REQUEST, compact
from .fallback import readonly
from .interpretation import RouteDecision, interpret
from .offline import NEGATED_HUMAN, offline
from .policy import cancellation, compound_request, protected_intent, transaction_command
from .semantics import has, project
from .state import ModelContext


def business_request(query, base):
    """明确操作交给原业务节点。只读查询的输出永远不能成为写入指令。"""
    q, oid = query.question, query.order_id
    if len(query.ids) > 1:
        if base.intent == "clarify" and not re.search("确认退款|撤销退款|取消退款", q):
            # 多个候选编号无法授权单笔交易，但可以逐笔只读核实。
            # 提到申请也不阻断咨询，且不能由模型转成写入工单。
            return replace(base, intent="", order_id="",
                           decline_handoff=base.decline_handoff or bool(re.search(REQUEST, q)))
        return base
    if base.intent:
        return base
    part = compound_request(q, oid)
    if part or re.fullmatch(REQUEST, compact(q).rstrip("。！!")):
        return replace(base, intent="refund", refund_part=part, invalidate_quote=True)
    # 仅受理明确的服务命令，普通政策咨询不会进入人工或写入流程。
    text = compact(q).strip("。，！!？?")
    for intent, pattern in (
        ("human", r"(?:请|帮我|请帮我|我要|我想)?(?:转接?|找|联系|接入)(?:人工(?:客服)?|真人|客服)|人工(?:客服)?"),
        ("complaint", r"(?:我要|我想|申请)?(?:投诉|举报)(?:订单)?(?:[0-9]{5})?"),
        ("profile", r"(?:我的|查询|查看|设置)?(?:偏好|我的资料|简洁回复|详细回复)"),
        ("ticket_status", r"(?:查|查询|查看|查一下)?(?:我的)?工单(?:进度|状态)?"),
        ("refund_status", r"(?:查询?|查看|查一下)?(?:订单)?(?:[0-9]{5})?(?:我的)?退款(?:进度|状态|结果)(?:[0-9]{5})?"),
    ):
        if re.fullmatch(pattern, text):
            return replace(base, intent=intent)
    return base


def fallback(query, base, command, context, error):
    context.record(dict(stage="fallback", error=error, target="readonly"))
    oid = query.ids[0] if query.ids else ""
    intent, topics = readonly(query.question, oid, command=bool(command))
    if topics:
        context.record(dict(stage="shortcut", topic=topics[0]))
    return replace(base, intent=intent, order_id=oid, topics=topics, degraded=True, invalidate_quote=True)


def classify_local(query, base, context):
    focus, excluded, roles = project(query.question)
    if roles:
        decline = any(has(p, ("人工", "客服", "工单", "真人")) for p in excluded)
        base = replace(base, focus=focus, excluded=tuple(excluded),
                       decline_handoff=base.decline_handoff or decline)
        context.record(dict(stage="scope", source="local", roles=roles))
    choice = offline(query.clean, focus, bool(query.ids), bool(query.order_id), base.decline_handoff)
    return interpret(query, base, choice)


def route(query: BoundQuery, context: ModelContext, *, limited=False, routed=False) -> RouteDecision:
    base = RouteDecision("", query.order_id, bool(NEGATED_HUMAN.search(query.clean)),
                         degraded=limited)
    clear, cancel = cancellation(query.question)
    clear = clear or bool(DENIAL.search(query.question))
    if clear:
        base = replace(base, invalidate_quote=True)
    guard = protected_intent(query.question)
    if guard:
        return replace(base, intent=guard, invalidate_quote=clear or guard == "security")
    if query.ticket_ref and query.ticket_ref != "invalid":
        return replace(base, intent="ticket_status")
    if query.ambiguous:
        return replace(base, intent="clarify", order_id="")
    command = transaction_command(query.question)
    base = replace(base, invalidate_quote=bool(command) or clear)
    if cancel or (clear and query.pending_quote and not command
                  and not re.search("物流|快递|发票|实付|价格|进度|退货|到账|换货|人工|投诉|查|问|怎么|[?？]", query.question)):
        return replace(base, intent="cancel")
    if query.resume:
        return replace(base, intent="order")
    if routed:
        return replace(base, intent=command) if command else base
    if limited:
        return fallback(query, base, command, context, "no_model")
    if command:
        return replace(base, intent=command)
    result = classify_local(query, base, context)
    choice = result.understanding
    if choice and result.intent not in ("unclear", "clarify", "unknown", "too_many"):
        context.record(dict(stage="semantics", topics=list(result.topics or ()), reference=choice.reference,
                            excluded=list(choice.excluded), fields=list(choice.fields)))
    return result
