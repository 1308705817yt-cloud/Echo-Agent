"""可重复的订单变体测试。新订单、金额与状态均取自隔离数据库。"""
import json
import random
from collections import Counter
from .service import Service
from .store import Store
from .simulation import seed_orders
from .aftersales import REVIEW
from .policy import LIMIT


def evaluate(seed=617):
    import os
    if not os.getenv("HARNESS_REPLAY_DIR"):
        from .retail_validation import audit
        return audit()

    rng = random.Random(seed)
    store = Store(":memory:")
    failed = []
    counts = Counter()
    try:
        seed_orders(store, seed)
        service = Service(store)
        rows = store.rows("""SELECT * FROM orders WHERE id >= '20000' AND status='未发货'""")
        for i, row in enumerate(rng.sample(rows, 320)):
            oid = row["id"]
            category = i%8
            paid = row["cents"]//100
            with store.transaction() as db:
                if category != 7:
                    db.execute("UPDATE orders SET owner='alice' WHERE id=?", (oid,))
            neg = rng.choice(["我没有要求", "不要帮我", "别给我", "没有申请", "不打算申请"])
            amount = rng.choice(["壹佰元","二十块","１２.５元","人民币三十元","一半","0.5元","两百","部分"])
            name, question, facts = [
                ("否定", f"{oid} {neg}退款", ()),
                ("金额", f"{oid} 申请退款{amount}", ("核对指定",)),
                ("询问", f"如果我申请退款{oid}可以吗？", ()),
                ("全额", f"申请退款 {oid}", (str(paid),)),
                ("复合", f"订单{oid}多少钱，退货运费谁出，怎么开发票？", (str(paid),"买家承担","开票")),
                ("撤回", f"订单{oid}申请退款", (str(paid),)),
                ("咨询", f"{oid} 退款重买怎么选？", (str(paid),"工作日","无法承诺")),
                ("隔离", f"查订单{oid}", ("不可访问",)),
            ][category]
            counts[name] += 1
            result = service.chat("alice",oid,question)
            review = store.rows("SELECT * FROM tickets WHERE order_id=? AND reason=?",oid,REVIEW)
            pending = store.load("alice",oid).get("pending")
            request = category in (3,5)
            ok = (all(x in result["answer"] for x in facts)
                  and bool(review) == (request and row["cents"]>LIMIT)
                  and bool(pending) == (request and row["cents"]<=LIMIT)
                  and not result["degraded"] and (category != 4 or result["outcome"] == "resolved"))
            if category==7:
                ok &= row["product"] not in result["answer"]
            if category==5:
                service.chat("alice",oid,f"取消退款 {oid}")
                ok &= not store.load("alice",oid).get("pending") and not store.rows(
                    "SELECT id FROM tickets WHERE order_id=? AND status='open'", oid)
            if not ok:
                failed.append(dict(name=name, question=question, outcome=result["outcome"]))
        return {"seed":seed,"counts":dict(counts),"total":sum(counts.values()),"failures":failed,
                "unexpected_refunds":len(store.refunds())}
    finally:
        store.db.close()


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(int(bool(report["failures"] or report["unexpected_refunds"])))
