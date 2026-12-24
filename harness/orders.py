"""只在首次建库时填充演示订单。后续查询和审批使用数据库当前值。"""
import json

from .store import dump

STATUSES = {"processing": "退款处理中", "settled": "模拟退款已到账", "failed": "退款失败，等待人工重试"}
SEED = [
    ("10088", "alice", "iPhone 17", 599_900, "运输中", None),
    ("10089", "alice", "iPad", 399_900, "已签收", 3),
    ("10090", "alice", "蓝牙耳机", 19_900, "未发货", None),
    ("10091", "bob", "旅行包", 9_900, "未发货", None),
    ("10092", "alice", "键盘", 50_000, "已签收", 7),
    ("10093", "alice", "茶杯", 3_900, "已签收", 10),
]
SHIPMENTS = {
    "10088": {"快递公司": "顺丰速运", "快递单号": "SF10088001",
              "最新物流": "已到达上海分拨中心", "物流状态": "运输中"},
    "10089": {"快递公司": "京东物流", "快递单号": "JD10089001",
              "最新物流": "包裹已签收", "物流状态": "已签收"},
}


class Blocked(Exception):
    """仅返回预定义的业务错误。"""


def migrate(db):
    db.execute("""CREATE TABLE IF NOT EXISTS orders(
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, product TEXT NOT NULL,
        cents INTEGER NOT NULL CHECK(cents>0), status TEXT NOT NULL, days INTEGER,
        shipment TEXT NOT NULL)""")
    db.executemany("INSERT OR IGNORE INTO orders VALUES(?,?,?,?,?,?,?)",
                   [(*row, dump(SHIPMENTS.get(row[0], {}))) for row in SEED])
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


def get_order(db, owner, order_id):
    row = db.execute("SELECT * FROM orders WHERE id=? AND owner=?", (order_id, owner)).fetchone()
    if not row:
        raise Blocked("订单不可访问")
    data = {"商品": row["product"], "价格": row["cents"] / 100,
            "实付分": row["cents"], "状态": row["status"], "签收天数": row["days"]}
    payment = db.execute("SELECT status FROM refunds WHERE order_id=? AND owner=?",
                         (order_id, owner)).fetchone()
    if payment:
        data["退款状态"] = STATUSES[payment["status"]]
    return data


def get_logistics(db, owner, order_id):
    row = db.execute("SELECT shipment,status FROM orders WHERE id=? AND owner=?",
                     (order_id, owner)).fetchone()
    if not row:
        raise Blocked("订单不可访问")
    return json.loads(row["shipment"]) or {"最新物流": row["status"]}


def eligible(order):
    return order["状态"] == "未发货" or (
        order["状态"] == "已签收" and order["签收天数"] is not None
        and 0 <= order["签收天数"] <= 7)
