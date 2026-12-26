"""组装本轮归档数据。会话、审计、经验记录和幂等结果共用一次最终提交。"""
from dataclasses import dataclass
import time

from .common import dump
from .privacy import redact
from .topics import classify_topic


@dataclass(frozen=True, slots=True)
class TurnRecord:
    id: str
    owner: str
    sid: str
    updated: float
    session: str
    intent: str
    emotion: str
    priority: str
    outcome: str
    ticket: str
    latency_ms: float
    tool_count: int
    version: str
    degraded: bool
    tools: str
    events: str
    topic: str
    order_id: str
    source: str
    assisted: bool
    tokens: int


def archive_record(t, ms):
    b, e = t.business, t.execution
    memory = b.memory.copy()
    if b.authorized_order or t.intent in ("cancel", "no_refund", "security"):
        memory.pop("awaiting", None)
        memory.pop("compare_next", None)
        if not (t.result.outcome == "clarify" and t.plan.read_topics):
            for key in ("awaiting_reads", "awaiting_topics", "agent_waiting", "agent_fields"):
                memory.pop(key, None)
    memory.pop("product_context", None)
    entry = dict(user=redact(t.question), assistant=redact(t.result.answer),
                 tools=[c.tool for c in t.evidence.calls])
    memory["history"] = [*memory.get("history", [])[-3:], entry]
    return TurnRecord(
        id=t.id, owner=t.request.owner, sid=t.request.sid, updated=time.time(), session=dump(memory),
        intent=t.intent, emotion=b.emotion, priority=b.priority, outcome=t.result.outcome,
        ticket=b.ticket, latency_ms=ms, tool_count=len(t.evidence.calls), version=t.request.version,
        degraded=e.degraded, tools=dump(t.trace.tools), events=dump(t.trace.events) if t.trace.events else "",
        topic=classify_topic(t.intent, t.plan.read_topics, t.query), order_id=b.authorized_order,
        source=t.result.sources[0] if len(t.result.sources) == 1 else "",
        assisted=e.assisted, tokens=e.reported_tokens)


def finalize(store, run, t, ms):
    if t.result is None:
        raise RuntimeError("执行结束时缺少业务结果")
    record = archive_record(t, ms)
    result = dict(request_id=run.key[2], attempt=run.attempt, id=t.id, answer=t.result.answer,
                  sources=list(t.result.sources), intent=t.intent, outcome=t.result.outcome,
                  ticket=record.ticket, priority=record.priority, emotion=record.emotion,
                  inference=t.trace.events, degraded=record.degraded, latency_ms=ms, route=t.execution.route)
    with store.transaction() as db:
        store.save(db, record)
        run.checkpoint(db, t, result)
    store.cache_session(record)
    return result
