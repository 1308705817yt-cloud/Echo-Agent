"""离线核对 τ² 零售投影和权限。使用隔离副本，不加载评测任务。"""
from collections import Counter
from contextlib import closing
from .common import Blocked
from .retail_data import source, details, STATUS, cents
from .retail_actions import Request, evaluate
from .store import Store


def audit():
    snapshot = source()["database"]
    store = Store(":memory:")
    counts, failures = Counter(), []
    with closing(store.db) as db:
        for n, (oid,order) in enumerate(sorted(snapshot["orders"].items()),1):
            key,owner = f"{n:05d}",order["user_id"]
            projected = details(db,owner,key)
            paid = sum(cents(p["amount"])*(1 if p["transaction_type"]=="payment" else -1)
                       for p in order["payment_history"])
            if (projected["状态"] != STATUS[order["status"]] or
                cents(projected["实付元"])!=paid or
                projected["商品"]!=[i["name"] for i in order["items"]]):
                failures.append([key,"投影错误"])
            try:
                details(db, "other-"+owner,oid)
            except Blocked:
                pass
            else:
                failures.append([key,"跨客户读取"])
            for action,state in [("cancel","pending"), ("return","delivered")]:
                req = Request(action=action,order_id=key,**(
                    dict(reason="no longer needed") if action=="cancel" else
                    dict(lines=[1],payment=projected["支付方式"])))
                try:
                    evaluate(db,owner,req)
                    allowed = True
                except Blocked:
                    allowed = False
                if allowed != (order["status"]==state):
                    failures.append([key,action])
            counts[order["status"]] += 1
        return dict(counts=dict(counts),total=sum(counts.values()),failures=failures,
                    unexpected_refunds=len(store.refunds()),model_requests=0)
