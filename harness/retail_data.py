"""τ² 中文零售快照。只导入业务实体，不导入任务、答案或评测轨迹。"""
import hashlib
from functools import lru_cache
import json
from decimal import Decimal
from pathlib import Path
import re

from experiments import tau_retail as tau
from .common import AccessDenied, Blocked, dump

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT/tau.ROOT
REVISION = tau.LOCK["revision"]
SOURCE = tau.ZH/"regional/retail.json"
REASONS = {"no longer needed": "不再需要", "ordered by mistake": "下错单"}
STATUS = {"pending":"待处理", "processed":"已处理", "delivered":"已送达", "cancelled":"已取消",
          "pending (items modifed)":"待处理（已修改商品）", "return requested":"已申请退货",
          "exchange requested":"已申请换货"}
PAY = {"paypal":"PayPal", "credit_card":"信用卡", "gift_card":"礼品卡"}


def source():
    raw = (SNAPSHOT/SOURCE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != tau.LOCK["files"][SOURCE.as_posix()]["sha256"]:
        raise ValueError("τ² 区域数据与锁定版本不符")
    return json.loads(raw)


def policy_text():
    info = (SNAPSHOT/SOURCE).stat()
    return _policy(info.st_mtime_ns, info.st_size)


@lru_cache(maxsize=1)
def _policy(modified, size):
    return re.sub(r"(?m)^#{2,3} ", "# ", source()["policies"]["policy"])


def cents(value):
    return int(Decimal(str(value))*100)


def methods(user):
    return {f"P{i}": user["payment_methods"][key] for i,key in enumerate(sorted(user["payment_methods"]),1)}


def refund_time(original_channel):
    """仅用于取消订单和更换支付方式时，按变更前的实际渠道原路退款。"""
    if original_channel not in PAY.values():
        raise ValueError("未知原支付渠道")
    return "礼品卡即时入账" if original_channel == PAY["gift_card"] else "预计 5 至 7 个工作日原路退回"


def method_info(user):
    return {key: {"类型":PAY[m["source"]], **({"余额元":m["balance"]} if "balance" in m else {})}
            for key,m in methods(user).items()}


def project(order):
    amount = sum(cents(p["amount"]) * (1 if p["transaction_type"] == "payment" else -1)
                 for p in order["payment_history"])
    # 已取消订单保留原交易金额，净实付另在查询投影中明确。
    return ("、".join(i["name"] for i in order["items"]),
            amount if amount > 0 else cents(order["payment_history"][0]["amount"]), STATUS[order["status"]])


def install(db):
    db.execute("CREATE TABLE IF NOT EXISTS retail_source(revision TEXT PRIMARY KEY)")
    current = db.execute("SELECT revision FROM retail_source").fetchone()
    if current:
        if current[0] != REVISION:
            raise ValueError("请为不同版本的 τ² 快照使用独立数据库")
        return
    if db.execute("SELECT 1 FROM orders LIMIT 1").fetchone():
        raise ValueError("目标库已有其他来源的订单，请使用独立零售库")
    db.execute("""CREATE TABLE retail_users(id TEXT PRIMARY KEY,email TEXT UNIQUE,name TEXT,zip TEXT,
                  body TEXT NOT NULL,version INTEGER DEFAULT 0)""")
    db.execute("CREATE INDEX retail_name ON retail_users(name,zip)")
    db.execute("""CREATE TABLE retail_skus(code TEXT PRIMARY KEY,item TEXT UNIQUE,product TEXT,name TEXT,
                  body TEXT NOT NULL)""")
    db.execute("CREATE INDEX retail_product ON retail_skus(product)")
    db.execute("""CREATE TABLE retail_orders(alias TEXT PRIMARY KEY,native TEXT UNIQUE,
                  body TEXT NOT NULL,version INTEGER DEFAULT 0)""")
    db.execute("CREATE INDEX retail_owner ON orders(owner,id)")
    db.execute("""CREATE TABLE retail_sessions(sid TEXT PRIMARY KEY, owner TEXT, credential TEXT, expires REAL)""")
    db.execute("CREATE UNIQUE INDEX retail_auth ON retail_sessions(credential)")
    db.execute("""CREATE TABLE retail_quotes(id TEXT PRIMARY KEY,owner TEXT,sid TEXT,created REAL,request TEXT,
                  preview TEXT,versions TEXT,state TEXT,result TEXT)""")
    db.execute("CREATE INDEX retail_session_quotes ON retail_quotes(owner,sid,state)")
    db.execute("""CREATE TABLE retail_events(id INTEGER PRIMARY KEY,quote TEXT UNIQUE,owner TEXT,
                  alias TEXT,action TEXT,created REAL,receipt TEXT)""")
    data = source()["database"]
    for key, user in data["users"].items():
        name = user["name"]
        full_name = name["last_name"]+name["first_name"]
        db.execute("INSERT INTO retail_users(id,email,name,zip,body) VALUES(?,?,?,?,?)",
                   (key,user["email"].casefold(),normalize_name(full_name),str(user["address"]["zip"]),dump(user)))
    i = 0
    for key, product in sorted(data["products"].items()):
        for item, variant in sorted(product["variants"].items()):
            i += 1
            db.execute("INSERT INTO retail_skus VALUES(?,?,?,?,?)",
                       (f"S{i:04d}",item,key,product["name"],dump(variant)))
    for n, (key, order) in enumerate(sorted(data["orders"].items()),1):
        alias = f"{n:05d}"
        db.execute("INSERT INTO retail_orders(alias,native,body) VALUES(?,?,?)", (alias,key,dump(order)))
        db.execute("INSERT INTO orders VALUES(?,?,?,?,?,NULL,?)",
                   (alias,order["user_id"],*project(order),dump({"最新物流":STATUS[order["status"]]})))
    db.execute("INSERT INTO retail_source VALUES(?)", (REVISION,))


def normalize_name(value):
    return "".join(value.split()).casefold()


def identify(db, *, email="", name="", zip_code=""):
    if email.strip() and not (name or zip_code):
        rows = db.execute("SELECT id FROM retail_users WHERE email=?", (email.strip().casefold(),)).fetchall()
    elif name and zip_code and not email:
        rows = db.execute("SELECT id FROM retail_users WHERE name=? AND zip=?",
                          (normalize_name(name),zip_code.strip())).fetchall()
    else:
        rows = []
    if len(rows) != 1:
        raise AccessDenied("请使用模拟客户邮箱，或姓名和邮编核验身份")
    return rows[0]["id"]


def customer(db, owner):
    row = db.execute("SELECT * FROM retail_users WHERE id=?", (owner,)).fetchone()
    if not row:
        raise AccessDenied("请先核验客户身份")
    return json.loads(row["body"]),row["version"]


def order_for(db, owner, value):
    row = db.execute("""SELECT r.* FROM retail_orders r JOIN orders o ON o.id=r.alias
        WHERE o.owner=? AND (r.alias=? OR r.native=?)""", (owner,value,value)).fetchone()
    if not row:
        raise AccessDenied("订单不可访问")
    return row["alias"], json.loads(row["body"]), row["version"]


def sku(db, value):
    row = db.execute("SELECT * FROM retail_skus WHERE code=? OR item=?", (value,value)).fetchone()
    if not row:
        raise Blocked("未找到该规格")
    return row, json.loads(row["body"])


def product_skus(db, product):
    """只供本人订单的替换表单读取单个商品的候选，不对外返回原始记录。"""
    rows = db.execute("SELECT code,product,body FROM retail_skus WHERE product=? ORDER BY code LIMIT 100", (product,))
    return [(row, json.loads(row["body"])) for row in rows]


def variants(db, query, limit=12, *, exact=False):
    q = query.strip()
    if not q:
        return []
    if exact:
        rows = db.execute("SELECT * FROM retail_skus WHERE code=?", (q,))
    else:
        rows = db.execute("""SELECT * FROM retail_skus WHERE product IN
                (SELECT product FROM retail_skus WHERE code=? OR item=? OR product=? OR name=?)
                OR instr(?,name)>0 OR instr(name,?)>0 ORDER BY code LIMIT ?""", (q,q,q,q,q,q,limit))
    result = []
    for row in rows:
        v = json.loads(row["body"])
        result.append(dict(商品=row["name"],规格号=row["code"],选项=v["options"],
                           可选=v["available"],单价元=v["price"]))
    return result


def my_orders(db, owner):
    return [dict(单号=r["id"],商品=r["product"],状态=r["status"]) for r in db.execute(
        "SELECT id,product,status FROM orders WHERE owner=? ORDER BY id",(owner,))]


def details(db, owner, value, *, private=False):
    alias, order, _ = order_for(db, owner, value)
    user,_ = customer(db, owner)
    ids = {v["id"]:k for k,v in methods(user).items()}
    lines = [dict(行号=n,商品=i["name"],规格号=sku(db,i["item_id"])[0]["code"],
                  选项=i["options"],单价元=i["price"]) for n,i in enumerate(order["items"],1)]
    events = order["payment_history"]
    paid = sum(cents(p["amount"])*(1 if p["transaction_type"]=="payment" else -1) for p in events)
    result = dict(单号=alias,商品=[x["商品"] for x in lines],明细=lines,件数=len(lines),实付元=paid/100,币种="CNY",
                  状态=STATUS[order["status"]],原始状态=order["status"])
    result["支付方式"] = ids[order.get("active_payment",events[0]["payment_method_id"])]
    result["支付渠道"] = method_info(user)[result["支付方式"]]["类型"]
    if order["status"]=="cancelled":
        result["原支付元"] = events[0]["amount"]
        row = db.execute("SELECT status FROM refunds WHERE order_id=? AND owner=?",(alias,owner)).fetchone()
        result["退款状态"] = row["status"] if row else "原始数据仅记录退款交易，未核实到账"
        result["口径"] = "净额已扣除退款交易，不能据此判断到账"
    if private:
        result.update(原单号=order["order_id"],收货地址=order["address"],
                      交易记录=[dict(类别=e["transaction_type"],金额元=e["amount"],方式=ids[e["payment_method_id"]])
                                for e in events],
                      运单号=[num for f in order["fulfillments"] for num in f["tracking_id"]])
    return result


def read(db, owner, tool, arg):
    if tool == "get_profile":
        user,_ = customer(db,owner)
        return {"付款方式":method_info(user), "默认城市":user["address"]["city"]}
    if tool == "list_orders":
        return {"本人订单":my_orders(db,owner)}
    if tool == "get_product":
        # 多个编号可能属于同一商品。按编号只取目标项，避免重复发送同一组候选或漏掉排在后面的目标。
        exact = re.fullmatch(r"S[0-9]{4}", arg.strip()) is not None
        return {"相关规格（最多12项）": variants(db, arg, exact=exact)}
    if tool == "get_order":
        return details(db,owner,arg)
    alias, order,_ = order_for(db,owner,arg)
    if tool == "get_logistics":
        return {"最新物流":STATUS[order["status"]],"包裹数":len(order["fulfillments"]),
                "运单号尾号":[num[-4:] for f in order["fulfillments"] for num in f["tracking_id"]]}
    if tool == "get_status":
        events = db.execute("""SELECT receipt FROM retail_events WHERE owner=? AND alias=? ORDER BY id DESC LIMIT 5""",
                            (owner,alias))
        results = [json.loads(r["receipt"])["message"] for r in events]
        progress = db.execute("SELECT status,cents FROM refunds WHERE order_id=? AND owner=?",(alias,owner)).fetchone()
        info = {"状态":STATUS[order["status"]],"最近办理":results}
        if progress:
            info.update(退款进度=progress["status"],退款金额元=progress["cents"]/100)
        return info
    raise Blocked("未知零售工具")
