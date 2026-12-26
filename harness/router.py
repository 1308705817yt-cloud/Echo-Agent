"""选择受保护入口、明确命令、语义分类或只读降级。只返回路由决定。"""
from dataclasses import replace
import re

from .binding import BoundQuery
from .consent import DENIAL
from .fallback import readonly
from .interpretation import RouteDecision, interpret
from .offline import NEGATED_HUMAN, offline
from .policy import cancellation, protected_intent, transaction_command
from .privacy import redact
from .semantics import has, project
from .state import ClassificationInput, ModelContext, Segment, Understanding


def fallback(query, base, command, context, error):
    context.record(dict(stage="fallback", error=error, target="readonly"))
    oid = query.ids[0] if query.ids else ""
    intent, topics = readonly(query.question, oid, command=bool(command))
    if topics:
        context.record(dict(stage="shortcut", topic=topics[0]))
    return replace(base, intent=intent, order_id=oid, topics=topics, degraded=True, invalidate_quote=True)


def merge_segments(choice, context):
    """模型有时为同一分句的不同诉求各返回一行。角色冲突仍交由严格校验拒绝。"""
    if not isinstance(choice, Understanding) or not choice.segments:
        return choice
    merged = {}
    for segment in choice.segments:
        prior = merged.get(segment.part)
        if prior is None:
            merged[segment.part] = segment
            continue
        if prior.role != segment.role:
            return choice
        topics = tuple(dict.fromkeys(prior.topics + segment.topics))
        if len(topics) > 6:
            return choice
        merged[segment.part] = Segment(part=segment.part, role=segment.role, topics=topics)
    if len(merged) == len(choice.segments):
        return choice
    context.record(dict(stage="merge_segments", original=len(choice.segments), merged=len(merged)))
    return choice.model_copy(update={"segments": tuple(merged.values())})


def classify_local(query, base, context):
    focus, excluded, roles = project(query.question)
    if roles:
        decline = any(has(p, ("人工", "客服", "工单", "真人")) for p in excluded)
        base = replace(base, focus=focus, excluded=tuple(excluded),
                       decline_handoff=base.decline_handoff or decline)
        context.record(dict(stage="scope", source="local", roles=roles))
    choice = offline(query.clean, focus, bool(query.ids), bool(query.order_id), base.decline_handoff)
    return interpret(query, base, choice, local=True)


def route(query: BoundQuery, model, context: ModelContext, *, limited=False, dialogue=False) -> RouteDecision:
    base = RouteDecision("", query.order_id, bool(NEGATED_HUMAN.search(query.clean)),
                         degraded=limited and model is None)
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
    if query.compare:
        return replace(base, intent="options")
    if query.awaiting:
        return replace(base, intent="order")
    if dialogue:
        return replace(base, intent=command) if command else base
    if model is None:
        if limited:
            return fallback(query, base, command, context, "no_model")
        if command:
            return replace(base, intent=command)
        result = classify_local(query, base, context)
    else:
        try:
            history = tuple(dict(user=user, assistant=answer) for user, answer in query.history)
            choice = model.classify(ClassificationInput(redact(query.question), history, query.pending_quote, context))
            if (not isinstance(choice.intent, str) or type(choice.confidence) not in (float, int)
                    or not 0 <= choice.confidence <= 1):
                raise ValueError("模型分类无效")
            context.record(dict(stage="command_check" if command else "classify",
                                intent=choice.intent, confidence=choice.confidence))
            if command:
                return replace(base, intent=command)
            result = interpret(query, base, merge_segments(choice, context))
        except Exception as exc:
            return fallback(query, base, command, context, type(exc).__name__)
    choice = result.understanding
    if choice and result.intent not in ("unclear", "clarify", "unknown", "too_many"):
        context.record(dict(stage="semantics", topics=list(result.topics or ()), reference=choice.reference,
                            excluded=list(choice.excluded), fields=list(choice.fields),
                            segments=[s.model_dump(mode="json") for s in choice.segments]))
    return result
