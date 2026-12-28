"""将离线模拟的 Understanding 解释为一次路由决定。没有会话写权限。"""
from dataclasses import dataclass, replace
import re

from .binding import BoundQuery
from .consent import DENIAL
from .planning import semantic_topics
from .policy import cancellation, compound_request
from .state import Understanding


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

    @property
    def priority(self):
        if self.intent == "security" or (self.understanding and (
                self.understanding.urgent or self.understanding.emotion != "normal")):
            return "urgent"
        return "normal"


def interpret(query: BoundQuery, base: RouteDecision, choice: Understanding):
    if not isinstance(choice, Understanding):
        raise ValueError("需要结构化理解结果")
    denied = "退款" in choice.excluded or bool(DENIAL.search(query.question)) or cancellation(query.question)[0]
    result = replace(base, understanding=choice, invalidate_quote=base.invalidate_quote or denied,
                     decline_handoff=base.decline_handoff or "人工" in choice.excluded)
    intent = choice.intent
    if (not denied and query.ids and intent not in ("human", "complaint", "too_many")
            and re.search(r"退[货款].{0,5}(?:重买|重新买|重新下单)", query.question)):
        return replace(result, intent="options", topics=tuple(t for t in semantic_topics(choice) if t != "其他"))
    if choice.confidence < .6 or intent == "unknown":
        return replace(result, intent="unknown" if result.priority == "urgent" else "unclear")
    oid = query.resolve(choice.reference)
    if oid is None:
        return replace(result, intent="clarify")
    result = replace(result, order_id=oid or "")
    if (intent == "human" and result.decline_handoff) or (intent == "complaint" and "投诉" in choice.excluded):
        return replace(result, intent="unclear")
    topics = semantic_topics(choice)
    if len(topics) > 6:
        return replace(result, intent="too_many")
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
        return replace(result, intent="refund", invalidate_quote=True)
    return replace(result, intent=intent, topics=topics or None)
