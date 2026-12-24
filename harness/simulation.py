"""可重放的客服排队实验。相同到达时间、处理时长和坐席数，只切换调度策略。"""
import argparse
import heapq
import json
import math
import random
import time
from statistics import mean

from .operations import Task, TARGETS, dispatch_key, scan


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


def generate(seed, count=240):
    rng = random.Random(seed)
    jobs = []
    # 一班 8 小时，上午和下午各有一个到达高峰。服务时长不提供给调度器。
    for index in range(count):
        hour = rng.choices(range(8), [1,3,1,1,1,3,1,1])[0]
        created = hour*3600 + rng.randrange(3600)
        kind = rng.choices(["normal","urgent","review","security","payment"], [50,14,24,5,7])[0]
        job = Task(str(index),kind,created,"","")
        jobs.append((job,rng.randint(2,9)*60))
    return sorted(jobs,key=lambda x: (x[0].created,x[0].key))


def simulate(jobs, agents, strategy):
    if agents < 1:
        raise ValueError("坐席数量必须为正")
    free = [0]*agents
    waiting, results = [], []
    cursor = now = 0
    while cursor < len(jobs) or waiting:
        # 同时到达的多单可分给不同空闲坐席，但时钟不能回退到到达之前。
        now = max(now, heapq.heappop(free))
        if not waiting:
            now = max(now,jobs[cursor][0].created)
        while cursor < len(jobs) and jobs[cursor][0].created <= now:
            job, duration = jobs[cursor]
            rank = dispatch_key(job) if strategy == "deadline" else (job.created,job.key)
            heapq.heappush(waiting,(rank,job,duration))
            cursor += 1
        _, job, duration = heapq.heappop(waiting)
        results.append((job.kind,now-job.created,now>job.deadline))
        heapq.heappush(free,now+duration)
    return results


def compare(days=7, agents=3, seed=42):
    if days < 1:
        raise ValueError("天数必须为正")
    runs = {"fifo": [], "deadline": []}
    for day in range(days):
        jobs = generate(seed+day)
        for strategy in runs:
            runs[strategy].extend(simulate(jobs, agents, strategy))
    report = {"days":days,"agents":agents,"seed":seed,"cases":len(runs["fifo"])}
    for strategy, outcomes in runs.items():
        waits = sorted(x[1] for x in outcomes)
        report[strategy] = {
            "breaches":sum(x[2] for x in outcomes),
            "on_time_pct":round(100*mean(not x[2] for x in outcomes),2),
            "p95_wait_min":round(waits[math.ceil(len(waits)*.95)-1]/60,2),
            "by_kind": {kind:{"count":sum(x[0]==kind for x in outcomes),
                               "late":sum(x[0]==kind and x[2] for x in outcomes)}
                        for kind in TARGETS}}
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(compare(**vars(parser.parse_args())),ensure_ascii=False,indent=2))
