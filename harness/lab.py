"""用隔离内存库复演异常、巡检、后续工单和次日复盘，另做配对排班实验。"""
import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

from . import operations, sandbox
from .decisions import DAY, timeline
from .learning import assess
from .service import Service
from .store import Store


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


def learning_replay():
    """共享相同证据和人工标注，比较经验开关对后续轮次的实际影响。"""
    result = {}
    for enabled in (False, True):
        store = Store(":memory:")
        try:
            svc = Service(store, learn=enabled)
            ticket = svc.chat("alice", "complaint", "快递延误我要投诉")["ticket"]
            svc.tools.resolve(ticket, "close", "仅此客户可见")
            assess(store, ticket, False, "carrier")
            for sid in ("a", "b"):
                turn = svc.chat("alice", sid, "发票怎么开")
                store.rate("alice", sid, turn["id"], False)
            next_turn = svc.chat("alice", "repeat", "发票怎么开")
            follow = svc.chat("alice", "later", "投诉物流延误")
            row = next(x for x in store.tickets() if x["id"]==follow["ticket"])
            result["assisted" if enabled else "base"] = dict(
                repeated_answer=next_turn["outcome"], suggestion=row["summary"]["advice"],
                leaked_note="仅此客户可见" in str(row) or "仅此客户可见" in str(follow),
                refunds=len(store.refunds()))
        finally:
            store.db.close()
    return result


def spike(shifts):
    # 将中间一天的到单压缩到开班后半小时，保留总量、类型和服务时长。
    index = len(shifts)//2
    surge = [replace(j, task=replace(j.task, created=index*86400+60*(i%30)))
             for i,j in enumerate(shifts[index])]
    return [*shifts[:index], sorted(surge, key=lambda j:j.task.created), *shifts[index+1:]]


def stability(seeds=range(10), agents=3, days=30):
    runs = []
    for seed in seeds:
        shifts = sandbox.workload(seed, days)
        for scenario, jobs in (("normal", shifts), ("peak", spike(shifts))):
            fixed = sandbox.run(jobs, agents, False, True)
            adaptive = sandbox.run(jobs, agents, True, True)
            fields = ("late","backlog","cost","objective","p95","support_hours","coverage","forecast_mae")
            runs.append(dict(seed=seed, scenario=scenario,
                             fixed={k: fixed[k] for k in fields}, adaptive={k: adaptive[k] for k in fields}))
    summary = {}
    for scenario in ("normal","peak"):
        subset = [r for r in runs if r["scenario"] == scenario]
        def differences(k):
            return [r["adaptive"][k]-r["fixed"][k] for r in subset]
        delta = differences("objective")
        radius = 1.96*stdev(delta)/len(delta)**.5 if len(delta)>1 else None
        summary[scenario] = dict(seeds=len(subset), mean_cost_delta=mean(differences("cost")),
            mean_late_delta=mean(differences("late")), worst_extra_late=max(differences("late")),
            mean_objective_delta=mean(delta), worse_runs=sum(x>0 for x in delta),
            approximate_95_ci=[round(mean(delta)+s*radius,2) for s in (-1,1)] if radius is not None else None)
    return dict(agents=agents, days=days, summary=summary, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = dict(walkthrough=walkthrough(), learning=learning_replay(), stability=stability())
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps(result["stability"]["summary"], ensure_ascii=False, indent=2))
    print(json.dumps(result["walkthrough"], ensure_ascii=False, indent=2))
