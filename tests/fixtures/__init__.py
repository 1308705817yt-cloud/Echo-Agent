"""为协议回归提供可控的只读工具输出。零售端到端测试另用完整快照。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness.common import dump
from harness.knowledge import Knowledge
from harness.orders import require_order
from harness.store import Store


def protocol_session(store, owner, sid):
    with store.transaction() as db:
        db.execute("INSERT INTO retail_sessions VALUES (?,?,?,?)", (sid, owner, sid, 1e12))


def protocol_store(test):
    folder = Path(test.enterContext(TemporaryDirectory()))
    # 查询协议使用最小合成字段，允许测试独立改变归属、金额和物流。
    (folder / "protocol.md").write_text(
        "# 发票\n请在发票中心提交开票申请。\n"
        "# 保修\n商品保修请提供购买凭据。\n"
        "# 蓝牙耳机\n配对时请先打开蓝牙。\n"
        "# 运费\n快递费用由配送方式决定。\n", encoding="utf-8")
    store = Store(":memory:")
    test.addCleanup(store.db.close)
    protocol_session(store, "alice", "s")
    rows = [
        ("10088", "alice", "iPhone 17", 599900, "运输中", None,
         {"快递公司": "顺丰速运", "最新物流": "上海中转", "物流状态": "运输中"}),
        ("10089", "alice", "iPad", 399900, "已签收", 3, {"最新物流": "已签收"}),
        ("10090", "alice", "蓝牙耳机", 19900, "未发货", None, {}),
        ("10091", "bob", "旅行包", 15000, "未发货", None, {}),
        ("10092", "alice", "键盘", 50000, "已签收", 7, {}),
        ("10093", "alice", "茶杯", 3900, "已签收", 10, {}),
    ]
    with store.transaction() as db:
        db.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)",
                       [(*row[:-1], dump(row[-1])) for row in rows])

    def read(db, owner, name, oid):
        require_order(db, owner, oid)
        row = db.execute("SELECT * FROM orders WHERE id=? AND owner=?", (oid,owner)).fetchone()
        if name == "get_order":
            status = {"未发货": "pending", "运输中": "processed", "已签收": "delivered"}
            return {"单号":oid, "原始状态":status.get(row["status"]), "商品":row["product"],
                    "实付元":row["cents"]/100, "状态":row["status"], "签收天数":row["days"]}
        if name == "get_logistics":
            return json.loads(row["shipment"]) or {"最新物流":row["status"]}
        if name == "get_status":
            return {"状态":row["status"]}
        raise AssertionError(name)

    test.enterContext(patch("harness.retail_data.read", read))
    return store, Knowledge(folder)
