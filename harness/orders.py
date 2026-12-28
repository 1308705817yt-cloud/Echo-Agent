"""公共订单投影与归属校验，旧样本仅在归档回归中显式加载。"""
import json
from pathlib import Path

from .common import AccessDenied, dump
from .common import Blocked as Blocked  # 保留已有调用方的异常导入路径

STATUSES = {"processing": "退款处理中", "settled": "模拟退款已到账", "failed": "退款失败，等待人工重试"}
def migrate(db, fixture=None):
    db.execute("""CREATE TABLE IF NOT EXISTS orders(
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, product TEXT NOT NULL,
        cents INTEGER NOT NULL CHECK(cents>0), status TEXT NOT NULL, days INTEGER,
        shipment TEXT NOT NULL)""")
    if fixture:
        rows = json.loads((Path(fixture)/"orders.json").read_text(encoding="utf-8"))
        db.executemany("INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?,?)",
                       [(*row[:-1], dump(row[-1])) for row in rows])
    columns = {row["name"] for row in db.execute("PRAGMA table_info(refunds)")}
    if "status" not in columns:
        db.execute("ALTER TABLE refunds ADD COLUMN status TEXT NOT NULL DEFAULT 'processing'")
    if "version" not in columns:
        db.execute("ALTER TABLE refunds ADD COLUMN version INTEGER NOT NULL DEFAULT 0")
    db.execute("""CREATE TABLE IF NOT EXISTS refund_events(
        order_id TEXT, version INTEGER, status TEXT NOT NULL, created REAL,
        PRIMARY KEY(order_id,version))""")
    db.execute("""INSERT OR IGNORE INTO refund_events
        SELECT order_id,version,status,created FROM refunds""")
    db.execute("CREATE INDEX IF NOT EXISTS ticket_lookup ON tickets(owner,order_id,created)")
    db.execute("""CREATE TABLE IF NOT EXISTS inference(
        turn_id TEXT PRIMARY KEY, detail TEXT NOT NULL)""")


def visible_orders(db, owner, ids):
    """一次复核一批历史订单，分批限制 SQLite 绑定参数数量。"""
    ids = list(ids)
    found = set()
    for start in range(0, len(ids), 500):
        batch = ids[start:start+500]
        marks = ",".join("?" for _ in batch)
        rows = db.execute(f"SELECT id FROM orders WHERE owner=? AND id IN ({marks})", (owner, *batch))
        found.update(row["id"] for row in rows)
    return found


def require_order(db, owner, order_id):
    if not visible_orders(db, owner, [order_id]):
        raise AccessDenied("订单不可访问")


def get_order(db, owner, order_id):
    row = db.execute("""SELECT o.product, o.cents, o.status, o.days, r.status AS payment
        FROM orders o LEFT JOIN refunds r ON r.order_id=o.id AND r.owner=o.owner
        WHERE o.id=? AND o.owner=?""", (order_id, owner)).fetchone()
    if not row:
        raise AccessDenied("订单不可访问")
    data = {"商品": row["product"], "价格": row["cents"] / 100,
            "实付分": row["cents"], "状态": row["status"], "签收天数": row["days"]}
    if row["payment"] is not None:
        data["退款状态"] = STATUSES[row["payment"]]
    return data


def get_logistics(db, owner, order_id):
    row = db.execute("SELECT shipment,status FROM orders WHERE id=? AND owner=?",
                     (order_id, owner)).fetchone()
    if not row:
        raise AccessDenied("订单不可访问")
    return json.loads(row["shipment"]) or {"最新物流": row["status"]}
