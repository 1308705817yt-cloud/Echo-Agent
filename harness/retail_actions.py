"""τ² 零售模拟交易。提案不改业务，确认时重读状态并在同一事务提交。"""
import json
import secrets
import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .common import Blocked, dump
from .retail_data import STATUS, cents, customer, methods, order_for, project, sku

LABELS = {"cancel":"取消订单","shipping":"修改收货地址","address":"修改默认地址","payment":"更换支付方式",
          "modify":"修改商品规格","return":"申请退货","exchange":"申请换货"}
REASONS = {"no longer needed":"不再需要","ordered by mistake":"下错单"}
TIMEOUT = 300


class Address(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    address1: str = Field(min_length=1,max_length=120)
    address2: str = Field(default="",max_length=120)
    city: str = Field(min_length=1,max_length=50)
    state: str = Field(min_length=1,max_length=50)
    country: str = Field(min_length=1,max_length=50)
    zip: str = Field(min_length=1,max_length=16)


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True,str_strip_whitespace=True)
    action: Literal["cancel","shipping","address","payment","modify","return","exchange"]
    order_id: str = Field(default="",max_length=24)
    reason: str = Field(default="",max_length=40)
    lines: list[int] = Field(default_factory=list,max_length=20)
    replacements: list[str] = Field(default_factory=list,max_length=20)
    payment: str = Field(default="",max_length=64)
    address: Address | None = None


def transfer(method, delta, history):
    """正值为扣款，负值为退款。所有比较使用分。"""
    if method["source"] == "gift_card":
        left = cents(method["balance"])-delta
        if left < 0:
            raise Blocked("礼品卡余额不足")
        method["balance"] = left/100
    if delta:
        history.append(dict(transaction_type="payment" if delta>0 else "refund",
                            amount=abs(delta)/100,payment_method_id=method["id"]))


def refund_time(method):
    return "礼品卡即时入账" if method["source"]=="gift_card" else "预计 5 至 7 个工作日原路退回"


def evaluate(db, owner, req):
    user, uv = customer(db,owner)
    kind, alias, ov, order = req.action, "", 0, None
    title = LABELS[kind]
    receipt = dict(action=kind)
    if kind != "address":
        alias, order, ov = order_for(db,owner,req.order_id)
        expected = "delivered" if kind in ("return","exchange") else "pending"
        if order["status"] != expected:
            raise Blocked(f"仅限{STATUS[expected]}订单，当前为{STATUS[order['status']]}")
        title += f" · {alias}（{order['order_id']}）"
        history = order["payment_history"]
        original = order.get("active_payment",history[0]["payment_method_id"])
        source = user["payment_methods"][original]
        total = sum(cents(i["price"]) for i in order["items"])
    elif req.order_id:
        raise Blocked("修改默认地址不能同时修改订单")
    if ((kind not in ("shipping","address") and req.address) or (kind!="cancel" and req.reason)
            or (kind not in ("modify","return","exchange") and req.lines)
            or (kind not in ("modify","exchange") and req.replacements)
            or (kind in ("cancel","address","shipping") and req.payment)):
        raise Blocked("请分开提交不同业务的变更")
    if kind in ("shipping","address"):
        if not req.address:
            raise Blocked("请在办理面板填写完整地址")
        target = user if kind=="address" else order
        target["address"] = req.address.model_dump()
        title += "\n新地址 " + " ".join(target["address"][k] for k in
                                    ("country","state","city","address1","address2","zip"))
        message = "默认地址已更新，不影响已有订单。" if kind=="address" else "订单收货地址已更新。"
    elif kind=="cancel":
        if req.reason not in REASONS:
            raise Blocked("取消原因只接受不再需要或下错单")
        order.update(status="cancelled", cancel_reason=req.reason)
        transfer(source,-total,history)
        origin = next(k for k,v in methods(user).items() if v["id"]==original)
        title += f"\n{REASONS[req.reason]} · 原路退回至 {origin} ¥{total/100:.2f}，{refund_time(source)}"
        message = f"订单已取消，模拟退款 ¥{total/100:.2f}，{refund_time(source)}。"
        receipt.update(refund=total,immediate=source["source"]=="gift_card")
    else:
        method = methods(user).get(req.payment)
        if not method:
            raise Blocked("请选择本人的一种支付方式")
        if kind=="payment":
            if method["id"]==original:
                raise Blocked("新支付方式必须不同于当前方式")
            transfer(method,total,history)
            transfer(source,-total,history)
            order["active_payment"] = method["id"]
            title += f"\n改用 {req.payment} 支付 ¥{total/100:.2f}，原款{refund_time(source)}"
            message = f"支付方式已更新，原款{refund_time(source)}。"
        else:
            items = order["items"]
            if (not req.lines or len(set(req.lines))!=len(req.lines)
                    or not all(1<=n<=len(items) for n in req.lines)):
                raise Blocked("请逐项选择有效且不重复的商品行号")
            chosen = [items[i-1] for i in req.lines]
            old = [item["item_id"] for item in chosen]
            amount = sum(cents(item["price"]) for item in chosen)
            if kind=="return":
                if method["id"]!=original and method["source"]!="gift_card":
                    raise Blocked("退货只支持原支付方式或已有礼品卡")
                order.update(status="return requested",return_items=old,return_payment_method_id=method["id"])
                title += "\n" + "、".join(f"第{n}项 {i['name']} {sku(db,i['item_id'])[0]['code']}"
                                     for n,i in zip(req.lines,chosen))
                title += f"\n申请退回 ¥{amount/100:.2f} 至 {req.payment}，本次仅提交申请"
                message = "已申请退货，尚未退款。"
            else:
                if len(req.lines)!=len(req.replacements):
                    raise Blocked("每件商品都需要选择一个替换规格")
                delta, new = -amount, []
                for n,item,code in zip(req.lines,chosen,req.replacements,strict=True):
                    row, variant = sku(db,code)
                    if (row["product"]!=item["product_id"] or not variant["available"]
                        or variant["item_id"]==item["item_id"] or variant["options"]==item["options"]):
                        raise Blocked("只能选择同一商品的其他在售规格")
                    delta += cents(variant["price"])
                    new.append(variant["item_id"])
                    title += (f"\n第{n}项 {item['name']} {sku(db,item['item_id'])[0]['code']} → "
                              f"{row['code']} {' / '.join(variant['options'].values())}")
                    if kind=="modify":
                        item.update(item_id=variant["item_id"],options=variant["options"],price=variant["price"])
                transfer(method,delta,history)
                diff = ("补付" if delta>0 else "退回" if delta<0 else "差价")+f" ¥{abs(delta)/100:.2f}"
                title += f"\n{req.payment} · {diff}。只能办理一次，请确认已包含所有要变更的商品。"
                if kind=="modify":
                    order.update(status="pending (items modifed)")
                    title += "修改后不可再次修改或取消。"
                    message = "商品规格已更新，"+diff+"。"
                else:
                    order.update(status="exchange requested",exchange_items=old,exchange_new_items=new,
                                 exchange_payment_method_id=method["id"],exchange_price_difference=delta/100)
                    message = "换货申请已提交，"+diff+"，无需重新下单。"
            if kind in ("return","exchange"):
                receipt["email"] = "simulated"
                message += "已记录模拟寄回通知，未发送实际邮件。"
    receipt.update(order_id=alias,message=message)
    return user,order,[uv,ov],title,receipt


def propose(store, owner, sid, req, *, key=None):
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
        req = Request.model_validate_json(q["request"])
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
        if req.action=="cancel":
            status = "settled" if receipt["immediate"] else "processing"
            db.execute("INSERT INTO refunds(order_id,owner,cents,source,created,status,version) VALUES(?,?,?,?,?,?,0)",
                       (alias,owner,receipt["refund"],"tau/"+key,now,status))
            db.execute("INSERT INTO refund_events VALUES(?,0,?,?)",(alias,status,now))
        db.execute("UPDATE retail_quotes SET state='done',result=? WHERE id=?",(dump(receipt),key))
        db.execute("""INSERT INTO retail_events(quote,owner,alias,action,created,receipt) VALUES(?,?,?,?,?,?)""",
                   (key,owner,alias,req.action,now,dump(receipt)))
        return receipt
