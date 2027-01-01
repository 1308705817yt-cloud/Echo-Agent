"""工单业务决定匹配范围与追加方式。持久化和会话状态更新分别交给仓储和工具调用方。"""
from dataclasses import dataclass
import time

from . import learning
from .common import uid
from .decisions import active_actions, timeline
from .orders import require_order
from .privacy import redact
from .repository import AfterSalesRepository
from .state import RequestContext


@dataclass(frozen=True, slots=True)
class TicketRequest:
    turn_id: str
    request: RequestContext
    authorized_order: str
    intent: str
    reason: str
    issue: str
    subject: str
    product: str
    emotion: str
    priority: str
    learning_topic: str


@dataclass(frozen=True, slots=True)
class TicketReceipt:
    key: str
    assisted: bool


def open_ticket(store, req: TicketRequest) -> TicketReceipt:
    owner, sid = req.request.owner, req.request.sid
    oid = req.authorized_order
    issue = redact(req.issue)
    subject = req.subject
    advice = ""
    with store.transaction() as db:
        repo = AfterSalesRepository(db)
        if oid:
            require_order(db, owner, oid)
        found = repo.open_case(owner, oid, req.reason, sid=sid, topic=subject, product=req.product,
                               issue=issue if subject == "其他" else None)
        key = found["id"] if found else uid()[:12]
        if not found:
            actions = active_actions(timeline(db, time.time()))
            guide = actions.get(req.intent if req.intent in ("refund", "complaint") else "negative", "")
            if req.learning_topic:
                advice = learning.advise(store, owner, req.learning_topic)
            summary = dict(category=req.intent, order=oid, reason=req.reason,
                           result="待人工接管", follow_up=True, emotion=req.emotion,
                           topic=subject, product=req.product, issue=issue, turn_id=req.turn_id,
                           guide=guide if req.intent != "security" else "", advice=advice)
            store.open_ticket(db, key, owner, sid, oid, req.intent, req.reason, req.priority, summary)
        elif req.priority == "urgent":
            repo.priority(key, req.priority)
        repo.append_message(req.turn_id, key, time.time(), issue)
        return TicketReceipt(key, bool(advice))
