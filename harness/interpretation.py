"""将两种分类器的 Understanding 解释为一次路由决定。没有会话写权限。"""
from dataclasses import dataclass, replace
import re

from .binding import BoundQuery
from .consent import DENIAL, REQUEST
from .planning import POLICIES, PRODUCT_TOPICS, clauses, policy_topics, semantic_topics
from .policy import cancellation, compound_request, refund_requested
from .semantics import local_role
from .state import ReadGuard, Understanding


@dataclass(frozen=True, slots=True)
class RouteDecision:
    intent: str
    order_id: str
    decline_handoff: bool
    understanding: Understanding | None = None
    topics: tuple[str, ...] | None = None
    focus: str = ""
    excluded: tuple[str, ...] = ()
    refund_part: str = ""
    invalidate_quote: bool = False
    degraded: bool = False
    read_guard: ReadGuard = ""

    @property
    def priority(self):
        if self.intent == "security" or (self.understanding and (
                self.understanding.urgent or self.understanding.emotion != "normal")):
            return "urgent"
        return "normal"


def public_questions(query, result, reason):
    """不可靠的分句或主意图只能保留原文和模型共同支持的通用政策。"""
    choice = result.understanding
    explicit = {topic for part in clauses(query.question)
                if local_role(part) == "request" for topic in policy_topics(part)}
    withheld = {topic for s in choice.segments if s.role != "请求" for topic in s.topics}
    allowed = explicit.intersection(POLICIES) - PRODUCT_TOPICS - set(choice.excluded) - withheld
    topics = tuple(dict.fromkeys(topic for topic in choice.topics if topic in allowed))
    if not topics:
        return None
    return replace(result, intent="faq", topics=topics, order_id="", read_guard=reason,
                   invalidate_quote=result.invalidate_quote or choice.intent == "refund" or reason == "segments")


def unbound_reads(query, result, topics, denied):
    """指代失败时不借用会话里的最近订单。查询保留依赖，交易和转接需另行确认。"""
    choice = result.understanding
    intent = choice.intent
    if intent == "ticket_status" and topics:
        # 工单指代也不能猜，保留可独立查询的主题。
        return replace(result, intent="faq", order_id="", topics=topics, read_guard="ticket")
    if intent in ("ticket_status", "profile", "too_many") or (intent == "chat" and not topics):
        return replace(result, intent="clarify", order_id="")
    guard = "reference"
    if intent in ("human", "complaint"):
        guard = "contact"
    elif intent == "refund" and not denied:
        # 只提示如何重新提出申请。其他分句的问号不应吞掉申请提示。
        if re.search(REQUEST, query.question):
            guard = "refund"
        else:
            intent = "faq"
            if not topics:
                topics = ("退款条件",)
    elif intent == "refund" or intent == "chat":
        intent = "faq"
    primary = {"logistics": "物流", "refund_status": "退款进度", "options": "方案比较"}.get(intent)
    if primary and primary not in topics and primary not in choice.excluded:
        topics += (primary,)
    if not topics and guard == "reference":
        return replace(result, intent="clarify", order_id="")
    return replace(result, order_id="", intent=intent, topics=topics, read_guard=guard,
                   invalidate_quote=result.invalidate_quote or choice.intent == "refund")


def interpret(query: BoundQuery, base: RouteDecision, choice: Understanding, *, local=False):
    if not isinstance(choice, Understanding):
        raise ValueError("需要结构化理解结果")
    denied = "退款" in choice.excluded or bool(DENIAL.search(query.question)) or cancellation(query.question)[0]
    result = replace(base, understanding=choice, invalidate_quote=base.invalidate_quote or denied,
                     decline_handoff=base.decline_handoff or "人工" in choice.excluded)
    intent = choice.intent
    if (not denied and query.ids and intent not in ("human", "complaint", "too_many")
            and re.search(r"退[货款].{0,5}(?:重买|重新买|重新下单)", query.question)):
        return replace(result, intent="options", topics=tuple(t for t in semantic_topics(query.question, choice) if t != "其他"))
    if choice.confidence < .6 or intent == "unknown":
        if not local and result.priority != "urgent":
            partial = public_questions(query, result, "uncertain")
            if partial:
                return partial
        return replace(result, intent="unknown" if result.priority == "urgent" else "unclear")
    oid = query.resolve(choice.reference)
    if local and oid is None:
        return replace(result, intent="clarify")
    result = replace(result, order_id=oid or "")
    if (intent == "human" and result.decline_handoff) or (intent == "complaint" and "投诉" in choice.excluded):
        return replace(result, intent="unclear")
    try:
        topics = semantic_topics(query.question, choice)
    except ValueError:
        partial = None if local else public_questions(query, result, "segments")
        if partial:
            return partial
        raise
    if len(topics) > 6:
        return replace(result, intent="too_many")
    if not local and (oid is None or (not oid and intent == "refund" and topics and not denied)):
        return unbound_reads(query, result, topics, denied)
    if intent == "chat" and topics:
        intent = "faq"
    if intent in ("profile", "ticket_status", "chat", "human", "complaint", "options", "too_many"):
        return replace(result, intent=intent, topics=topics)
    if denied:
        return replace(result, intent="no_refund", topics=topics)
    part = compound_request(query.question, oid)
    if part and not result.focus and intent in ("order", "logistics", "faq", "exchange", "refund_status", "refund"):
        return replace(result, intent="refund", invalidate_quote=True, topics=topics or None,
                       refund_part=part)
    if intent == "refund":
        if local:
            return replace(result, intent="refund", invalidate_quote=True)
        if refund_requested(query.question, oid):
            return replace(result, intent="refund", invalidate_quote=True, topics=topics,
                           refund_part="")
        intent = "faq"
        if not {"退款条件", "退款资格", "退款到账"}.intersection(topics):
            topics += ("退款条件",)
    if len(topics) > 6:
        return replace(result, intent="too_many")
    if not topics and not local:
        raise ValueError("只读计划没有主题")
    return replace(result, intent=intent, topics=topics or None)
