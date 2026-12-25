"""用隔离内存库复演异常、巡检、后续工单和次日复盘。"""
import json
import time
from harness import operations
from . import sandbox
from harness.decisions import DAY, timeline
from harness.learning import assess
from harness.service import Service
from harness.store import Store


def walkthrough():
    store = Store(":memory:")
    try:
        svc = Service(store)
        # 历史与当前使用不同订单。只在此隔离库内平移事件时间。
        with store.transaction() as db:
            db.executemany("INSERT INTO orders VALUES(?,?,?,?,'未发货',NULL,'{}')",
                           [(str(i), "alice", "蓝牙耳机" if i < 30008 else "键盘", 19900)
                            for i in range(30000,30024)])
        for i in range(30010,30024):
            svc.chat("alice", str(i), f"查订单{i}")
        with store.transaction() as db:
            db.execute("UPDATE turns SET created=created-?", (2*DAY,))
        for i in range(30000,30010):
            if i < 30006:
                svc.chat("alice", str(i), f"申请退款{i}")
                svc.chat("alice", str(i), f"确认退款{i}")
            else:
                svc.chat("alice", str(i), f"查订单{i}")
        for i in range(10):
            svc.chat("alice", f"old{i}", "投诉快递延误")
        start = time.time()
        operations.scan(store, start)
        before = operations.dashboard(store, start)
        first = svc.chat("alice", "next", "投诉快递延误")
        svc.tools.resolve(first["ticket"], "close", "已联系承运方")
        assess(store, first["ticket"], False, "carrier")
        follow = svc.chat("alice", "later", "投诉快递延误")
        ticket = next(r for r in store.tickets() if r["id"] == follow["ticket"])
        for i in range(30010,30020):
            svc.chat("alice", "next"+str(i), f"查订单{i}")
        operations.scan(store, start+DAY)
        decision = timeline(store.db, start+DAY)[-1]
        return dict(decision=decision, guide=ticket["summary"]["guide"],
                    advice=ticket["summary"]["advice"], queue=len(before["queue"]),
                    replay=sandbox.replay_decision(decision))
    finally:
        store.db.close()


if __name__ == "__main__":
    print(json.dumps(walkthrough(), ensure_ascii=False, indent=2))
