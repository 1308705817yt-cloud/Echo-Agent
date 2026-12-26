"""绑定用户原文和已核实的会话上下文。读取不消耗会话，路由成功后再提交变更。"""
from dataclasses import dataclass
import re

from .privacy import redact


TICKET_ID = re.compile(r"(?<![a-zA-Z0-9])([a-fA-F0-9]{12})(?![a-zA-Z0-9])")
PREFIX = {"order": "查询订单", "refund": "退款", "logistics": "物流", "refund_status": "退款进度"}
READ_LABELS = {"get_order": "实付", "get_logistics": "物流", "refund_status": "退款进度"}


@dataclass(frozen=True, slots=True)
class BoundQuery:
    question: str
    clean: str
    ids: tuple[str, ...]
    order_id: str
    ticket_ref: str
    ambiguous: bool
    previous: tuple[str, ...]
    history: tuple[tuple[str, str], ...]
    pending_quote: bool
    awaiting: bool
    compare: bool
    resume: tuple[str, ...]
    fields: tuple[tuple[str, bool], ...]
    legacy_topics: tuple[str, ...]

    def resolve(self, reference):
        """返回 None 表示引用有歧义，空字符串表示本次不涉及订单。"""
        if self.ids:
            return self.order_id
        if reference in ("本句指定", "不明"):
            return None
        if reference == "不涉及":
            return ""
        if reference == "前一笔":
            return self.previous[1] if len(self.previous) >= 2 else None
        if reference == "最早一笔":
            return self.previous[-1] if self.previous else None
        return self.order_id


def bind(raw, memory):
    prefix = PREFIX.get(memory.get("awaiting"), "") if re.fullmatch("[0-9]{5}", raw) else ""
    question = prefix + raw
    ref = TICKET_ID.search(question) if "工单" in question else None
    clean = TICKET_ID.sub("", question) if ref else question
    ticket = ref[1].lower() if ref else ""
    if not ref and "工单" in clean and re.search("[a-zA-Z0-9]", clean):
        ticket = "invalid"
    ids = tuple(dict.fromkeys(re.findall(r"(?<!\d)[0-9]{5}(?!\d)", clean)))
    oid = ids[0] if ids else memory.get("order_id", "")
    ambiguous = bool(len(ids) > 1 or (not ids and oid and re.search(r"\d{3,}", question))
                     or re.search(r"\d{6,}|(?:订单号?|查单)\s*[:：#]?\s*\d{1,4}(?!\d)", question))
    number = bool(re.fullmatch("[0-9]{5}", clean))
    reads = memory.get("awaiting_reads", ()) if number else ()
    topics = memory.get("awaiting_topics", ()) if number else ()
    if not topics or not all(x in ("订单", "实付", "物流", "退款进度") for x in topics):
        topics = [READ_LABELS[x] for x in reads] if all(x in READ_LABELS for x in reads) else []
    history = tuple((redact(m["user"]), redact(m["assistant"])) for m in memory.get("history", [])[-3:])
    return BoundQuery(question, clean, ids, oid, ticket, ambiguous, tuple(memory.get("recent_orders", ())),
                      history, bool(memory.get("pending")), bool(reads),
                      bool(memory.get("compare_next") and clean.isdigit() and ids),
                      tuple(memory.get("agent_waiting", ())) if number else (),
                      tuple(memory.get("agent_fields", {}).items()) if number else (), tuple(topics))

def apply_binding(business, raw, query, decision):
    """一次性消耗本次用到的上下文。确认授权保留本轮报价，下一请求无法复用。"""
    memory = business.memory
    business.order_id = decision.order_id
    business.ticket_ref = query.ticket_ref
    business.priority = decision.priority
    if decision.understanding:
        business.emotion = decision.understanding.emotion
    business.pending = {} if decision.degraded else memory.get("pending", {}).copy()
    if decision.invalidate_quote or decision.degraded:
        memory.pop("pending", None)
    # 新的待补查询不能沿用之前的退款或方案比较前缀。
    if decision.read_guard:
        for key in ("awaiting", "compare_next", "awaiting_reads", "awaiting_topics", "agent_waiting", "agent_fields"):
            memory.pop(key, None)
    if raw != query.question:
        memory.pop("awaiting", None)
    if query.compare and decision.intent == "options":
        memory.pop("compare_next", None)
    if query.awaiting or query.resume or query.legacy_topics:
        memory.pop("awaiting_reads", None)
        memory.pop("awaiting_topics", None)
        if not decision.degraded:
            memory.pop("agent_waiting", None)
            memory.pop("agent_fields", None)
