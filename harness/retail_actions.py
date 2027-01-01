"""τ² 零售模拟交易。提案不改业务，确认时重读状态并在同一事务提交。"""
import json
import secrets
import time

from .common import Blocked, dump
from .retail_requests import Address, RetailRequest, validate_request
from .retail.base import Trial
from .retail.registry import OPERATIONS
from .retail.trial import original_id
from .retail_data import STATUS, customer, methods, order_for, project, sku

TIMEOUT = 300


def Request(**fields) -> RetailRequest:
    """从 Python 参数构建对应业务的请求。"""
    return validate_request(fields)


def evaluate(db, owner, req: RetailRequest):
    """预览和确认都重新加载同一客户的最新数据。在副本上试算，不写入交易表。"""
    op = OPERATIONS[req.action]
    user, uv = customer(db, owner)
    alias, ov, order = "", 0, None
    title = op.label
    if op.order_bound:
        alias, order, ov = order_for(db, owner, req.order_id)
        req.check_status(order["status"])
        title += f" · {alias}（{order['order_id']}）"
    ctx = Trial(user, order, lambda code: sku(db, code))
    if "payment" in op.form.model_fields:
        ctx.method = methods(user).get(req.payment)
        if not ctx.method:
            raise Blocked("请选择本人的一种支付方式")
        if op.payment_error:
            error = op.payment_error(ctx.method["id"], original_id(order), ctx.method["source"])
            if error:
                raise Blocked(error)
    change = op.prepare(ctx, req)
    if op.order_bound and req.next_status is not None:
        order["status"] = req.next_status
    receipt = dict(action=op.key, order_id=alias, message=change.message)
    if change.refund is not None:
        receipt.update(refund=change.refund, immediate=change.immediate)
    if change.notify_return:
        receipt.update(email="simulated", message=change.message + "已记录模拟寄回通知，未发送实际邮件。")
    return user, order, [uv, ov], title + "\n" + change.detail, receipt


def propose(store, owner, sid, req: RetailRequest, *, key=None):
    req = validate_request(req)
    key = key or secrets.token_hex(12)
    with store.transaction() as db:
        user, order, versions, preview, receipt = evaluate(db,owner,req)
        now = time.time()
        db.execute("UPDATE retail_quotes SET state='superseded' WHERE owner=? AND sid=? AND state='pending'",
                   (owner,sid))
        db.execute("INSERT INTO retail_quotes VALUES(?,?,?,?,?,?,?,'pending',NULL)",
                   (key,owner,sid,now,req.model_dump_json(),preview,dump(versions)))
    return dict(id=key,preview=preview,expires=now+TIMEOUT)


def confirm(store, owner, sid, key, accepted):
    if type(accepted) is not bool:
        raise Blocked("需要明确确认")
    with store.transaction() as db:
        q = db.execute("SELECT * FROM retail_quotes WHERE id=? AND owner=? AND sid=?",(key,owner,sid)).fetchone()
        if not q:
            raise Blocked("未找到本人本次会话的确认单")
        if q["state"]=="done" and accepted:
            return json.loads(q["result"])
        now = time.time()
        if q["state"]!="pending" or now-q["created"]>=TIMEOUT:
            raise Blocked("确认单已失效，请重新核对")
        if not accepted:
            db.execute("UPDATE retail_quotes SET state='declined' WHERE id=?",(key,))
            return {"message":"已放弃，本次没有业务变更。"}
        req = validate_request(json.loads(q["request"]))
        user,order,versions,preview,receipt = evaluate(db,owner,req)
        if versions!=json.loads(q["versions"]) or q["preview"]!=preview:
            raise Blocked("资料发生变化，请重新确认")
        alias = receipt["order_id"]
        db.execute("UPDATE retail_users SET body=?,zip=?,version=version+1 WHERE id=?",
                   (dump(user),user["address"]["zip"],owner))
        if order:
            db.execute("UPDATE retail_orders SET body=?,version=version+1 WHERE alias=?", (dump(order),alias))
            db.execute("UPDATE orders SET product=?,cents=?,status=?,shipment=? WHERE id=? AND owner=?",
                       (*project(order),dump({"最新物流":STATUS[order["status"]]}),alias,owner))
        if "refund" in receipt:
            status = "settled" if receipt["immediate"] else "processing"
            db.execute("INSERT INTO refunds(order_id,owner,cents,source,created,status,version) VALUES(?,?,?,?,?,?,0)",
                       (alias,owner,receipt["refund"],"tau/"+key,now,status))
            db.execute("INSERT INTO refund_events VALUES(?,0,?,?)",(alias,status,now))
        db.execute("UPDATE retail_quotes SET state='done',result=? WHERE id=?",(dump(receipt),key))
        db.execute("""INSERT INTO retail_events(quote,owner,alias,action,created,receipt) VALUES(?,?,?,?,?,?)""",
                   (key,owner,alias,req.action,now,dump(receipt)))
        return receipt
