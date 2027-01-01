"""模拟客户身份由 τ² 邮箱或姓名与邮编核验，身份令牌只可访问绑定的会话。"""
import hashlib
import secrets
import time

from fastapi import Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .common import Blocked, uid
from .retail_requests import RetailRequest
from .retail.forms import available_forms
from . import retail_actions as actions, retail_data as data, olist_monitor


class Identity(BaseModel):
    model_config = ConfigDict(extra="forbid",str_strip_whitespace=True)
    email: str = Field(default="",max_length=160)
    name: str = Field(default="",max_length=120)
    zip_code: str = Field(default="",max_length=16)


class Approval(BaseModel):
    model_config = ConfigDict(extra="forbid",strict=True)
    accepted: bool


def authenticate(store, identity):
    with store.transaction() as db:
        owner = data.identify(db,**identity.model_dump())
        token, sid = secrets.token_urlsafe(32), uid()
        db.execute("DELETE FROM retail_sessions WHERE expires<=?", (time.time(),))
        db.execute("INSERT INTO retail_sessions VALUES(?,?,?,?)",
                   (sid,owner,hashlib.sha256(token.encode()).hexdigest(),time.time()+1800))
        return dict(session_id=sid, token=token)


def session(store, token):
    rows = store.rows("SELECT owner,sid FROM retail_sessions WHERE credential=? AND expires>?",
                      hashlib.sha256(token.encode()).hexdigest(),time.time())
    if not rows:
        raise HTTPException(401,"请重新核验模拟客户身份")
    return rows[0]


def sample_customers(store):
    """优先选可同时测试售前修改与售后退换的账户，按当前订单状态排序。"""
    return store.rows("""SELECT u.email, u.name, GROUP_CONCAT(o.status, ' · ') statuses
        FROM retail_users u JOIN orders o ON u.id=o.owner GROUP BY u.id
        ORDER BY (SUM(o.status='待处理')>0) + (SUM(o.status='已送达')>0) DESC, u.email LIMIT 3""")


def mount(app, store, staff, wake):
    def identity(x_customer_token: str = Header("")):
        return session(store,x_customer_token)

    @app.post("/api/retail/auth")
    def auth(body: Identity):
        try:
            return authenticate(store,body)
        except Blocked as exc:
            raise HTTPException(401,str(exc)) from None

    @app.post("/api/retail/logout")
    def logout(auth=Depends(identity)):
        with store.transaction() as db:
            db.execute("DELETE FROM retail_sessions WHERE sid=?", (auth["sid"],))
            db.execute("UPDATE retail_quotes SET state='declined' WHERE sid=? AND state='pending'",(auth["sid"],))
        return {"closed":True}

    @app.get("/api/retail/customers",dependencies=staff)
    def directory(offset:int=0, samples:bool=False):
        if samples:
            return sample_customers(store)
        return store.rows("""SELECT u.email,COUNT(o.id) orders, GROUP_CONCAT(o.status,' · ') statuses
            FROM retail_users u LEFT JOIN orders o ON u.id=o.owner GROUP BY u.id
            ORDER BY u.email LIMIT 20 OFFSET ?""",max(0,offset))

    @app.get("/api/retail/me")
    def me(auth=Depends(identity)):
        with store.lock:
            user,_ = data.customer(store.db,auth["owner"])
            return dict(name=user["name"],email=user["email"],address=user["address"],
                        methods=data.method_info(user),orders=data.my_orders(store.db,auth["owner"]))

    @app.get("/api/retail/orders/{oid}")
    def order(oid:str,auth=Depends(identity)):
        try:
            with store.lock:
                return data.details(store.db,auth["owner"],oid,private=True)
        except Blocked:
            raise HTTPException(404,"订单不可访问") from None

    @app.get("/api/retail/actions")
    def available_actions(order_id: str | None = None, action: str | None = None, auth=Depends(identity)):
        try:
            with store.lock:
                user, _ = data.customer(store.db, auth["owner"])
                order = None
                if order_id is not None:
                    _, order, _ = data.order_for(store.db, auth["owner"], order_id)
                return available_forms(user, order, action=action,
                                       load_skus=lambda product: data.product_skus(store.db, product))
        except Blocked:
            raise HTTPException(404, "订单不可访问") from None

    @app.get("/api/retail/products")
    def products(q:str="",auth=Depends(identity)):
        with store.lock:
            if not q:
                return [r["name"] for r in store.rows("SELECT DISTINCT name FROM retail_skus ORDER BY name")]
            return data.variants(store.db,q,limit=100)

    @app.post("/api/retail/proposals")
    def create(body: RetailRequest,auth=Depends(identity)):
        try:
            return actions.propose(store,auth["owner"],auth["sid"],body)
        except Blocked as exc:
            raise HTTPException(409,str(exc)) from None

    @app.post("/api/retail/proposals/{key}/confirm")
    def confirm(key:str,body: Approval,auth=Depends(identity)):
        try:
            receipt = actions.confirm(store,auth["owner"],auth["sid"],key,body.accepted)
            wake()
            return receipt
        except Blocked as exc:
            raise HTTPException(409,str(exc)) from None

    @app.get("/api/retail/olist",dependencies=staff)
    def olist():
        try:
            stats = olist_monitor.snapshot()
            return dict(orders=stats["orders"], deliveries=stats["deliveries"],weeks=stats["weeks"],
                        alerts=len(stats["signals"]), through=stats["last"])
        except Exception:
            raise HTTPException(503,"Olist 源暂不可用") from None

    @app.get("/api/retail/events",dependencies=staff)
    def events():
        return store.rows("SELECT id,alias,action,created,receipt FROM retail_events ORDER BY id DESC LIMIT 50")
