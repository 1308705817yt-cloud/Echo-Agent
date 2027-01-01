"""订单投影、归属校验与退款记录。"""
from .common import AccessDenied


def setup_orders(db):
    db.execute("""CREATE TABLE IF NOT EXISTS orders(
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, product TEXT NOT NULL,
        cents INTEGER NOT NULL CHECK(cents>0), status TEXT NOT NULL, days INTEGER,
        shipment TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS refund_events(
        order_id TEXT, version INTEGER, status TEXT NOT NULL, created REAL,
        PRIMARY KEY(order_id,version))""")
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
