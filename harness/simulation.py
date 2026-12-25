"""仅向隔离内存库写入演示数据。"""
import random
import time
from .operations import scan


def seed_demo(store):
    from .service import Service
    from .aftersales import transition
    if store.db.execute("PRAGMA database_list").fetchone()["file"]:
        raise ValueError("演示只允许在内存库中初始化")
    svc = Service(store)
    now = time.time()
    for i, (q, minutes) in enumerate([("我想申请退款10089", 76), ("我很生气，要投诉", 36),
                                       ("转人工", 15), ("我的账户被盗了", 6)]):
        result = svc.chat("alice", f"demo-{i}", q)
        with store.transaction() as db:
            db.execute("UPDATE tickets SET created=? WHERE id=?", (now-minutes*60, result["ticket"]))
            db.execute("UPDATE notifications SET created=? WHERE ticket=?", (now-minutes*60, result["ticket"]))
    svc.chat("alice", "payment", "申请退款10090")
    svc.chat("alice", "payment", "确认退款10090")
    transition(store,"10090","fail",0)
    scan(store)


def seed_orders(store, seed, count=10000):
    """保留原来六笔订单，额外构造客户、商品、状态、签收天数和价格。"""
    if store.db.execute("PRAGMA database_list").fetchone()["file"] or not 1 <= count <= 70000:
        raise ValueError("只能在内存库中生成 1 到 70000 笔订单")
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        sku = (i*37) % 100
        status = rng.choices(["已签收", "未发货", "运输中"], [6,2,2])[0]
        days = rng.randrange(12) if status == "已签收" else None
        rows.append((str(20000+i), f"buyer-{(i*17+i//1000)%1000}", f"商品 {sku:03}",
                     (49+sku*12)*100, status, days, "{}"))
    with store.transaction() as db:
        db.executemany("INSERT INTO orders VALUES(?,?,?,?,?,?,?)", rows)
