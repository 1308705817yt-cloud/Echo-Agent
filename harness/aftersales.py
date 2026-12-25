"""退款状态只能由确认、审批和受保护的模拟支付回执推进。"""
import json
import time

from .orders import Blocked, eligible, get_order, STATUSES
from .privacy import redact
from .store import dump

LIMIT = 50_000
REVIEW = "大额退款审核"
DECISIONS = {"open": "等待人工处理", "approve": "已批准", "reject": "已拒绝", "close": "已处理",
             "withdraw": "客户已撤销申请"}
TRANSITIONS = {("processing", "settle"): "settled",
               ("processing", "fail"): "failed", ("failed", "retry"): "processing"}


def submit(db, owner, oid, cents, source, *, approved=False):
    # 在写事务内重读实付和资格，防止先前报价与审批时的订单不一致。
    order = get_order(db, owner, oid)
    if (type(cents) is not int or cents <= 0 or cents != order["实付分"]
            or not eligible(order) or (cents > LIMIT) != approved):
        raise Blocked("订单或金额已变化，需重新核实")
    now = time.time()
    created = db.execute("""INSERT INTO refunds(order_id,owner,cents,source,created)
        VALUES(?,?,?,?,?) ON CONFLICT(order_id) DO NOTHING""",
        (oid, owner, cents, source, now)).rowcount
    if created:
        db.execute("INSERT INTO refund_events VALUES(?,0,'processing',?)", (oid, now))
    return {"created": bool(created), "cents": cents}


def withdraw(store, owner, oid):
    """只撤销本人尚未审批的申请。与人工批准共用写事务锁。"""
    with store.transaction() as db:
        row = db.execute("""SELECT id,summary FROM tickets WHERE owner=? AND order_id=?
            AND reason=? AND status='open'""", (owner, oid, REVIEW)).fetchone()
        if not row:
            return False
        summary = json.loads(row["summary"])
        summary.update(result="withdraw", follow_up=False)
        db.execute("UPDATE tickets SET status='withdraw',summary=? WHERE id=?", (dump(summary), row["id"]))
        finish(db, row["id"], "withdraw")
        return True


def finish(db, ticket, decision):
    now = time.time()
    db.execute("UPDATE work_alerts SET cleared=? WHERE task IN (?,?) AND cleared IS NULL",
               (now, "ticket/"+ticket, "resolve/"+ticket))
    db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)", (ticket, decision, now))


def decide(store, ticket, decision, note=""):
    with store.transaction() as db:
        row = db.execute("SELECT * FROM tickets WHERE id=? AND status='open'", (ticket,)).fetchone()
        if not row:
            raise Blocked("工单不存在或已处理")
        review = row["reason"] == REVIEW
        if decision not in (("approve", "reject") if review else ("close", "reject")):
            raise Blocked("当前工单不支持该操作")
        summary = json.loads(row["summary"])
        if decision == "approve":
            if summary.get("consent") != row["order_id"]:
                raise Blocked("缺少客户授权，请拒绝后由客户重新申请")
            result = submit(db, row["owner"], row["order_id"], summary.get("cents"),
                            ticket, approved=True)
            if not result["created"]:
                raise Blocked("该订单已有退款记录")
        from .operations import ticket_task
        db.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?)",
                   (ticket,time.time(),ticket_task(row).deadline))
        summary.update(result=decision, follow_up=False, note=redact(note.strip())[:160])
        db.execute("UPDATE tickets SET status=?,summary=? WHERE id=?", (decision, dump(summary), ticket))
        finish(db, ticket, decision)
        return summary


def transition(store, oid, action, version):
    if type(version) is not int or version < 0:
        raise Blocked("回执版本无效")
    with store.transaction() as db:
        row = db.execute("SELECT * FROM refunds WHERE order_id=?", (oid,)).fetchone()
        state = TRANSITIONS.get((row["status"], action)) if row else None
        if not state or row["version"] != version:
            raise Blocked("状态已变化或操作无效，请刷新")
        updated = db.execute("""UPDATE refunds SET status=?,version=version+1
            WHERE order_id=? AND status=? AND version=?""", (state, oid, row["status"], version))
        if updated.rowcount != 1:
            raise Blocked("回执冲突")
        db.execute("INSERT INTO refund_events VALUES(?,?,?,?)", (oid, version+1, state, time.time()))
        db.execute("UPDATE work_alerts SET cleared=? WHERE task=? AND cleared IS NULL",
                   (time.time(),f"payment/{oid}/{version}"))
        return {"order_id": oid, "status": state, "version": version+1}


def lookup(store, owner, *, oid="", ticket="", refund=False):
    """只按已认证的客户检索，工单和退款均不会因为查询而新增。"""
    with store.lock:
        db = store.db
        if oid:
            get_order(db, owner, oid)
        if ticket:
            case = db.execute("SELECT * FROM tickets WHERE id=? AND owner=?", (ticket, owner)).fetchone()
        elif refund:
            case = db.execute("""SELECT * FROM tickets WHERE owner=? AND order_id=?
                AND category='refund' ORDER BY created DESC LIMIT 1""", (owner, oid)).fetchone()
        else:
            case = db.execute("""SELECT * FROM tickets WHERE owner=?
                ORDER BY created DESC LIMIT 1""", (owner,)).fetchone()
        result = {}
        if case:
            body = json.loads(case["summary"])
            result = {"ticket": case["id"], "decision": DECISIONS[case["status"]],
                      "note": body.get("note", ""), "order_id": case["order_id"]}
            if case["status"]=="open" and db.execute(
                    "SELECT 1 FROM claims WHERE ticket=?", (case["id"],)).fetchone():
                result["decision"] = "人工客服已接手，正在核实"
        if not refund and (not case or case["status"] != "approve"):
            return result
        order_id = oid if refund else case["order_id"]
        row = db.execute("SELECT * FROM refunds WHERE owner=? AND order_id=?",
                         (owner, order_id)).fetchone()
        if row:
            result.update(order_id=order_id, payment=STATUSES[row["status"]], cents=row["cents"])
            if not case or case["id"] != row["source"]:
                result = {k: result[k] for k in ("order_id", "payment", "cents")}
        return result


def describe(data):
    if not data:
        return "没有查到本人的相关记录，请核对编号。"
    text = ""
    if data.get("order_id"):
        text += f"订单 {data['order_id']}。"
    if data.get("ticket"):
        text += f"工单 {data['ticket']} {data['decision']}。"
        if data["note"]:
            text += "客服说明：" + data["note"]
    if data.get("payment"):
        text += f" {data['cents']/100:g} 元，{data['payment']}。"
    return text
