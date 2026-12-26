"""可复现的经营沙盘。只使用临时内存库、本地知识和模拟客户。"""
import argparse
from contextlib import closing
import json

from . import decisions, operations
from .aftersales import transition
from .knowledge import Knowledge
from .service import Service
from .store import Store

ARTICLE = "换手机重新配对时，请先断开旧设备，再长按电源键 3 秒并在新手机上搜索耳机。"
DAY = decisions.DAY
SIZE = 16


def cohort(service, start, at, affected):
    """每批两位客户始终退货，其余受影响客户在没有换机指引时退货。"""
    store = service.store
    with store.transaction() as db:
        db.executemany("INSERT INTO orders VALUES(?,?,?,19900,'已签收',2,'{}')",
                       [(str(start+i), "alice", "蓝牙耳机") for i in range(SIZE)])
    sample = ""
    for i in range(SIZE):
        oid, owner = str(start+i), "alice"
        question = "蓝牙耳机换手机怎么重新配对" if i < affected else "蓝牙耳机续航多久"
        result = service.chat(owner, oid, oid + question)
        if i == 0:
            sample = result["answer"]
        useful = i >= affected or "断开旧设备" in result["answer"]
        store.rate(owner, oid, result["id"], useful)
        if not useful or i >= SIZE-2:
            quote = service.chat(owner, oid, "申请退款" + oid)
            if quote["outcome"] != "confirm":
                raise RuntimeError("沙盘未生成有效报价")
            service.chat(owner, oid, "确认退款" + oid)
            transition(store, oid, "settle", 0)
        # 业务执行使用真实会话时钟，仅将归档事件投放到对应的模拟观察窗。
        with store.transaction() as db:
            db.execute("UPDATE turns SET created=? WHERE sid=?", (at, oid))
            db.execute("UPDATE feedback SET created=? WHERE turn_id=?", (at, result["id"]))
            db.execute("UPDATE refunds SET created=? WHERE order_id=?", (at, oid))
            db.execute("UPDATE refund_events SET created=? WHERE order_id=?", (at, oid))
    return sample


def run(action="preview", cycles=1):
    if action not in ("preview", "approve", "skip") or not 1 <= cycles <= 6:
        raise ValueError("无效的演示参数")
    store = Store(":memory:")
    with closing(store.db):
        original = Service(store, learn=False)
        updated = Service(store, kb=Knowledge(supplements={"蓝牙耳机": ARTICLE}), learn=False)
        reports = []
        for i in range(cycles):
            # 独立重放相同故障，窗口间隔超过八天，历史校准仍在 90 天内。
            now, start = (100 + 10*i)*DAY, 30000 + 100*i
            cohort(original, start, now-2*DAY, 0)
            before = cohort(original, start+SIZE, now-3600, 12)
            operations.scan(store, now)
            current = next((r for r in decisions.timeline(store.db, now) if r["active"]), None)
            refund = next((f for f in current["findings"] if f["metric"] == "refund"), None) if current else None
            if not refund:
                reports.append(dict(suggestion="", before=before, status="没有达到退款率异常阈值"))
                break
            topics = store.rows("""SELECT c.topic, count(DISTINCT c.order_id) AS n
                FROM contacts c JOIN turns t ON t.id=c.turn_id JOIN refunds r ON r.order_id=c.order_id
                WHERE t.created>? AND t.created<=? AND t.created<=r.created AND t.intent!='refund'
                GROUP BY c.topic ORDER BY n DESC, c.topic""", now-DAY, now)
            proposed = bool(topics and topics[0]["topic"] == "配对" and
                            refund["segments"][0]["label"] == "蓝牙耳机" and
                            any(a["metric"] == "refund" for a in current["plans"][0]["actions"]))
            report = dict(baseline=refund["past"], spike=refund["recent"], topics=topics,
                          product=refund["segments"][0]["label"], before=before,
                          suggestion=ARTICLE if proposed else "", prior=current["estimates"]["refund"])
            reports.append(report)
            if action == "preview" or not proposed:
                break
            approved = action == "approve"
            with store.transaction() as db:
                db.execute("""UPDATE decisions SET report=json_set(report,'$.applied',json(?))
                              WHERE id=?""", (json.dumps(approved), current["id"]))
            report["after"] = cohort(updated if approved else original, start+2*SIZE, now+3600, 12)
            operations.scan(store, now+DAY)
            record = next(r for r in decisions.timeline(store.db, now+DAY) if r["id"] == current["id"])
            report["review"] = record["review"]
            report["next"] = decisions.estimates_from_reviews(store.db, now+DAY)["refund"]
        return dict(action=action, cycles=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("preview", "approve", "skip"), default="preview")
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(run(args.action, args.cycles), ensure_ascii=False, indent=2))
