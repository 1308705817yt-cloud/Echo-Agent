"""工单处理和模拟退款回执。交易由零售确认接口执行。"""
import time

from .privacy import redact
from .common import Blocked
from .repository import AfterSalesRepository
from .followup import ticket_task

DECISIONS = {"open": "等待人工处理", "reject": "已拒绝", "close": "已处理"}
TRANSITIONS = {("processing", "settle"): "settled",
               ("processing", "fail"): "failed", ("failed", "retry"): "processing"}


def finish(repo, ticket, decision, summary):
    now = time.time()
    repo.save_case(ticket, decision, summary)
    repo.clear_alerts(now, "ticket/"+ticket, "resolve/"+ticket)
    repo.notify(ticket, decision, now)


def decide(store, ticket, decision, note=""):
    with store.transaction() as db:
        repo = AfterSalesRepository(db)
        row = repo.pending_case(ticket)
        if not row:
            raise Blocked("工单不存在或已处理")
        if decision not in ("close", "reject"):
            raise Blocked("当前工单不支持该操作")
        summary = repo.summary(row)
        now = time.time()
        repo.claim(ticket, now, ticket_task(row).deadline)
        text = redact(note.strip())[:160]
        if text:
            repo.reply(ticket, now, text)
        summary.update(result=decision, follow_up=False, note=text or summary.get("note", ""))
        finish(repo, ticket, decision, summary)
        return summary


def transition(store, oid, action, version):
    if type(version) is not int or version < 0:
        raise Blocked("回执版本无效")
    with store.transaction() as db:
        repo = AfterSalesRepository(db)
        row = repo.refund(oid)
        state = TRANSITIONS.get((row["status"], action)) if row else None
        if not state or row["version"] != version:
            raise Blocked("状态已变化或操作无效，请刷新")
        if not repo.update_refund(oid, row["status"], version, state):
            raise Blocked("回执冲突")
        now = time.time()
        repo.refund_event(oid, version+1, state, now)
        repo.clear_alerts(now, f"payment/{oid}/{version}")
        return {"order_id": oid, "status": state, "version": version+1}


def lookup(store, owner, *, ticket):
    """按已核验的客户和指定工单号查询，未命中时不回退到其他工单。"""
    with store.lock:
        repo = AfterSalesRepository(store.db)
        case = repo.customer_case(owner, ticket=ticket)
        if not case:
            return {}
        decision = DECISIONS[case["status"]]
        if case["status"] == "open" and repo.claimed(ticket):
            decision = "人工客服已接手，正在核实"
        return {"ticket": ticket, "decision": decision, "order_id": case["order_id"],
                "note": repo.summary(case).get("note", "")}
