"""退款状态只能由确认、审批和受保护的模拟支付回执推进。"""
import time

from .orders import get_order, require_order, STATUSES
from .policy import amount_allowed
from .privacy import redact
from .common import Blocked
from .repository import AfterSalesRepository
from .followup import REVIEW, ticket_task

DECISIONS = {"open": "等待人工处理", "approve": "已批准", "reject": "已拒绝", "close": "已处理",
             "withdraw": "客户已撤销申请"}
TRANSITIONS = {("processing", "settle"): "settled",
               ("processing", "fail"): "failed", ("failed", "retry"): "processing"}


def submit(db, owner, oid, cents, source, *, approved=False):
    # 在写事务内重读实付和资格，防止先前报价与审批时的订单不一致。
    order = get_order(db, owner, oid)
    if not amount_allowed(order, cents, approved=approved):
        raise Blocked("订单或金额已变化，需重新核实")
    now = time.time()
    repo = AfterSalesRepository(db)
    created = repo.insert_refund(owner, oid, cents, source, now)
    if created:
        repo.refund_event(oid, 0, "processing", now)
    return {"created": created, "cents": cents}


def withdraw(store, owner, oid):
    """只撤销本人尚未审批的申请。与人工批准共用写事务锁。"""
    with store.transaction() as db:
        repo = AfterSalesRepository(db)
        row = repo.open_case(owner, oid, REVIEW)
        if not row:
            return False
        summary = repo.summary(row)
        summary.update(result="withdraw", follow_up=False)
        finish(repo, row["id"], "withdraw", summary)
        return True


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
        review = row["reason"] == REVIEW
        if decision not in (("approve", "reject") if review else ("close", "reject")):
            raise Blocked("当前工单不支持该操作")
        summary = repo.summary(row)
        if decision == "approve":
            if summary.get("consent") != row["order_id"]:
                raise Blocked("缺少客户授权，请拒绝后由客户重新申请")
            result = submit(db, row["owner"], row["order_id"], summary.get("cents"),
                            ticket, approved=True)
            if not result["created"]:
                raise Blocked("该订单已有退款记录")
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


def lookup(store, owner, *, oid="", ticket="", refund=False):
    """只按已认证的客户检索，工单和退款均不会因为查询而新增。"""
    with store.lock:
        if oid:
            require_order(store.db, owner, oid)
        repo = AfterSalesRepository(store.db)
        result, case = _case_status(repo, owner, oid, ticket, refund)
        if refund or (case and case["status"] == "approve"):
            _add_payment(repo, owner, oid if refund else case["order_id"], case, result)
        return result


def order_status(store, owner, oid):
    """在同一把锁内验一次归属，分别读取审核、付款和普通工单进度。"""
    with store.lock:
        require_order(store.db, owner, oid)
        repo = AfterSalesRepository(store.db)
        refund, case = _case_status(repo, owner, oid, "", True)
        _add_payment(repo, owner, oid, case, refund)
        ticket, _ = _case_status(repo, owner, oid, "", False)
        return refund, ticket


def _case_status(repo, owner, oid, ticket, refund):
    case = repo.customer_case(owner, ticket=ticket, oid=oid, category="refund" if refund else "")
    result = {}
    if case:
        body = repo.summary(case)
        result = {"ticket": case["id"], "decision": DECISIONS[case["status"]],
                  "note": body.get("note", ""), "order_id": case["order_id"]}
        if case["status"] == "open" and repo.claimed(case["id"]):
            result["decision"] = "人工客服已接手，正在核实"
    return result, case


def _add_payment(repo, owner, order_id, case, result):
    row = repo.refund(order_id, owner=owner)
    if row:
        if not case or case["id"] != row["source"]:
            result.clear()
        result.update(order_id=order_id, payment=STATUSES[row["status"]], cents=row["cents"])
