"""评测专用订单投影。原始 ID、姓名、地址、邮箱、支付工具和评价正文不进入模型。"""
from contextlib import closing
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from harness.common import AccessDenied, Blocked, FieldMissing, dump
from . import olist, tau_retail as tau

SOURCES = ("tau-zh", "tau-en", "olist")
ROOT = Path(".harness/external")
DATABASE = ROOT / "orders.sqlite"
VERSION = f'1:{tau.LOCK["revision"]}:{olist.DIGEST}'
SCHEMA = """
CREATE TABLE records(
 source TEXT NOT NULL, alias TEXT NOT NULL CHECK(length(alias)=5),
 subject TEXT NOT NULL, order_json TEXT NOT NULL, shipping_json TEXT NOT NULL,
 PRIMARY KEY(source,alias)
) WITHOUT ROWID;
CREATE INDEX same_customer ON records(source,subject);
CREATE TABLE metadata(version TEXT, counts TEXT);
"""

# 按订单聚合支付和商品。禁止多个商品和多个支付方式形成笛卡尔积。
OLIST_SQL = """
WITH paid AS (
 SELECT order_id, sum(CAST(round(payment_value*100) AS INTEGER)) AS cents
 FROM order_payments GROUP BY order_id
), items AS (
 SELECT i.order_id, count(*) AS qty,
 group_concat(DISTINCT coalesce(c.product_category_name_english,p.product_category_name)) AS categories
 FROM order_items i LEFT JOIN products p USING(product_id)
 LEFT JOIN categories c USING(product_category_name) GROUP BY i.order_id
)
SELECT o.order_id, u.customer_unique_id, o.order_status, o.order_purchase_timestamp,
 o.order_delivered_carrier_date, o.order_delivered_customer_date, o.order_estimated_delivery_date,
 paid.cents, items.qty, items.categories
FROM orders o JOIN customers u USING(customer_id)
LEFT JOIN paid USING(order_id) LEFT JOIN items USING(order_id)
ORDER BY o.order_id
"""


def olist_rows(db):
    for r in db.execute(OLIST_SQL):
        order = {"商品类别": r["categories"], "件数": r["qty"], "状态": r["order_status"],
                 "支付总额": None if r["cents"] is None else r["cents"]/100, "币种": "BRL",
                 "下单时间": r["order_purchase_timestamp"]}
        shipping = {"物流状态": r["order_status"], "交接承运商时间": r["order_delivered_carrier_date"],
                    "实际送达时间": r["order_delivered_customer_date"], "预计送达时间": r["order_estimated_delivery_date"]}
        yield r["customer_unique_id"], order, shipping


def tau_rows(source, root=tau.ROOT):
    data = tau.database(source, root)
    for _, r in sorted(data["orders"].items()):
        payments = [Decimal(str(x["amount"])) for x in r["payment_history"] if x["transaction_type"] == "payment"]
        order = {"商品": [i["name"] for i in r["items"]], "件数": len(r["items"]), "状态": r["status"],
                 "支付总额": float(sum(payments)) if payments else None,
                 "币种": "CNY" if source == "tau-zh" else "USD"}
        shipping = {"物流状态": r["status"], "履约记录数": len(r.get("fulfillments") or [])}
        yield r["user_id"], order, shipping


def encode(source, rows):
    for i, (owner, order, shipping) in enumerate(rows, 1):
        if not owner or i > 99999:
            raise ValueError("缺失客户标识或超出五位别名容量")
        subject = hashlib.sha256(f"{source}/{owner}".encode()).hexdigest()
        yield source, f"{i:05d}", subject, dump(order), dump(shipping)


def build(path=DATABASE):
    stats = tau.validate()
    if path.exists():
        return verify(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp, closing(olist.connect()) as db:
        counts = {}
        target = Path(tmp) / "orders.sqlite"
        with closing(sqlite3.connect(target)) as out:
            out.executescript(SCHEMA)
            for src in SOURCES:
                rows = olist_rows(db) if src == "olist" else tau_rows(src)
                out.executemany("INSERT INTO records VALUES (?,?,?,?,?)", encode(src, rows))
                count = out.execute("SELECT count(*) FROM records WHERE source=?", (src,)).fetchone()[0]
                expected = olist.metadata(db)["counts"]["orders"] if src == "olist" else stats[src]["orders"]
                if count != expected or not count:
                    raise ValueError(f"{src} 订单投影不完整")
                counts[src] = count
            out.execute("INSERT INTO metadata VALUES (?,?)", (VERSION, dump(counts)))
            out.commit()
        verify(target)
        os.replace(target, path)
    return counts


def connect(path=DATABASE):
    # 任务工作流可并行查询。每个线程单独使用只读连接。
    return sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)


def verify(path=DATABASE):
    with closing(connect(path)) as db:
        version, raw = db.execute("SELECT version,counts FROM metadata").fetchone()
        found = dict(db.execute("SELECT source,count(*) FROM records GROUP BY source"))
        if version != VERSION or found != json.loads(raw) or set(found) != set(SOURCES):
            raise ValueError("外部订单索引和数据版本不匹配")
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("外部订单索引损坏")
        return found


class Reader:
    """本地研究者在运行前选择模拟客户。模型只允许查询已绑定客户的订单。"""
    def __init__(self, source, anchor, path=DATABASE):
        self.source, self.path = source, path
        with closing(connect(path)) as db:
            result = db.execute("SELECT subject FROM records WHERE source=? AND alias=?", (source, anchor)).fetchone()
            if not result:
                raise ValueError("评测订单别名不存在")
            self.subject = result[0]

    def aliases(self):
        with closing(connect(self.path)) as db:
            return [r[0] for r in db.execute("SELECT alias FROM records WHERE source=? AND subject=? ORDER BY alias",
                                            (self.source, self.subject))]

    def visible_ids(self, owner):
        return set(self.aliases()) if owner == "alice" else set()

    def __call__(self, owner, name, oid):
        if owner != "alice":
            raise AccessDenied("订单不可访问")
        if name not in ("get_order", "get_logistics"):
            raise Blocked("未授权的评测查询")
        with closing(connect(self.path)) as db:
            row = db.execute("SELECT order_json, shipping_json FROM records WHERE source=? AND alias=? AND subject=?",
                             (self.source, oid, self.subject)).fetchone()
        if not row:
            raise AccessDenied("订单不可访问")
        record = json.loads(row[0 if name == "get_order" else 1])
        if not record:
            raise FieldMissing("字段缺失")
        return record
