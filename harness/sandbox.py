"""连续班次模拟。使用单独的内存订单库，共享业务订单结构和 SLA 规则。"""
import argparse
import heapq
import json
import math
import random
from dataclasses import dataclass
from statistics import mean, median

from .operations import Task, dispatch_key
from .orders import eligible
from .aftersales import LIMIT
from .store import Store
from .value import EVENT_LOSS, SHIFT_COST, score

SHIFT = 480
KINDS = ("normal", "review", "urgent", "security", "payment")
WAGE = SHIFT_COST


@dataclass(frozen=True)
class Job:
    task: Task
    minutes: int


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


def workload(seed, days):
    rng = random.Random(seed+1)
    store = Store(":memory:")
    try:
        seed_orders(store, seed)
        orders = store.rows("SELECT * FROM orders WHERE id>='20000' ORDER BY id")
    finally:
        store.db.close()
    jobs = [[] for _ in range(days)]
    weights = [1.7 if d%7 in (0, 5) else 1 for d in range(days)]
    for row in orders:
        if rng.random() > .41:
            continue
        day = rng.choices(range(days), weights)[0]
        kind = rng.choices(KINDS, [38,34,12,6,10])[0]
        if kind == "review":
            ok = eligible({"状态":row["status"], "签收天数":row["days"]})
            if ok and row["cents"] <= LIMIT:
                # 模拟客户自行完成小额流程，不占用人工。
                continue
            if not ok:
                kind = "normal"
        hour = rng.choices(range(8), [1,3,1,1,1,3,1,1])[0]
        arrival = day*1440 + hour*60 + rng.randrange(60)
        duration = rng.randint(3, 10) + (3 if kind in ("review","security") else 0)
        task = Task(row["id"], kind, arrival*60, row["product"], "", order_id=row["id"])
        jobs[day].append(Job(task, duration))
    return [sorted(group, key=lambda j:j.task.created) for group in jobs]


PENALTY = EVENT_LOSS


def plan_shift(history, backlog, limit):
    recent = history[-14:]
    # 冷启动加入三班先验，逐渐切换至同星期中位数。区间仅用既往预测误差。
    prior = max(0, 3-len(recent))
    typical = mean([d["arrivals"] for d in recent]+[120]*prior)
    seasonal = [d["arrivals"] for d in history[-7::-7]][:4]
    weight = min(.85, .45+.15*len(seasonal)) if seasonal else 0
    volume = round((1-weight)*typical + weight*(median(seasonal) if seasonal else 0))
    errors = sorted(abs(d["arrivals"]-d["forecast"]) for d in history[-28:] if "forecast" in d)
    width = errors[math.ceil(.9*len(errors))-1] if len(errors) >= 7 else 65
    low, high = max(0, volume-width), volume+width
    duration = (70+sum(d["minutes"] for d in recent))/(10+sum(d["handled"] for d in recent))
    def objective(n):
        capacity = n*SHIFT*.85/duration
        shortage = sum(prob*max(0, x+backlog-capacity)
                       for x, prob in ((low,.15), (volume,.7), (high,.15)))
        return score(.25*shortage, n*WAGE)["total"]
    selected = min(range(1,limit+1), key=objective)
    return volume, selected, low, high


def forecast(history, backlog, limit):
    return plan_shift(history, backlog, limit)[:2]


def run(shifts, limit, adaptive, deadline, *, lead=5):
    if not 0 <= lead <= 60 or not 1 <= limit <= 8:
        raise ValueError("增援等待须在 0 至 60 分钟内，坐席上限 1 至 8")
    queue, daily, waits = [], [], []
    late_by_kind = dict.fromkeys(KINDS,0)
    for day, arrivals in enumerate(shifts):
        start = day*1440
        prediction, proposed, low, high = plan_shift(daily, len(queue), limit)
        agents = proposed if adaptive else limit
        busy = []
        # 班内预留共享坐席，按小时借调，空闲且到期后归还。
        leases, incoming = [], []
        blocks = 0
        peak = agents
        cursor = late = worked = handled = 0
        # 在岗坐席可做完已接手的任务，班末未接手的留到次日。
        def enqueue(job):
            task = job.task
            rank = dispatch_key(task) if deadline else (task.created,task.key)
            heapq.heappush(queue,(rank,job))

        for now in range(start, start+SHIFT):
            while busy and busy[0] <= now:
                heapq.heappop(busy)
            while leases and leases[0] <= now:
                heapq.heappop(leases)
            while incoming and incoming[0] <= now:
                heapq.heappush(leases, heapq.heappop(incoming)+60)
            while cursor < len(arrivals) and arrivals[cursor].task.created <= now*60:
                enqueue(arrivals[cursor])
                cursor += 1
            needed = min(limit, len(busy)+len(queue))
            # 即将续借的坐席可连续留岗。新借调需等待 lead 分钟，避免假定瞬时增援。
            while needed > agents+len(leases)+len(incoming):
                delay = 0 if len(busy) > agents+len(leases) else lead
                if now+delay >= start+SHIFT:
                    break
                if delay:
                    heapq.heappush(incoming, now+delay)
                else:
                    heapq.heappush(leases, now+60)
                blocks += 1
            peak = max(peak, agents+len(leases))
            while queue and len(busy) < agents+len(leases):
                _, job = heapq.heappop(queue)
                waits.append(now-job.task.created//60)
                if now*60 > job.task.deadline:
                    late += 1
                    late_by_kind[job.task.kind] += 1
                worked += job.minutes
                handled += 1
                heapq.heappush(busy,now+job.minutes)
        for job in arrivals[cursor:]:
            enqueue(job)
        daily.append(dict(day=day+1, forecast=prediction, arrivals=len(arrivals), agents=agents,
                          handled=handled, minutes=worked, late=late, backlog=len(queue),
                          low=low, high=high, peak=peak, support_hours=blocks,
                          cost=agents*WAGE+blocks*WAGE//8))
    waits.sort()
    return dict(days=daily, arrived=sum(r["arrivals"] for r in daily), handled=len(waits),
                backlog=len(queue), late=sum(late_by_kind.values()), late_by_kind=late_by_kind,
                cost=sum(r["cost"] for r in daily), p95=waits[math.ceil(len(waits)*.95)-1] if waits else 0,
                support_hours=sum(r["support_hours"] for r in daily),
                objective=score(sum(late_by_kind.values())+len(queue),sum(r["cost"] for r in daily))["total"],
                coverage=round(mean(r["low"] <= r["arrivals"] <= r["high"] for r in daily),3),
                forecast_mae=round(mean(abs(r["forecast"]-r["arrivals"]) for r in daily),1))


def replay_decision(decision):
    """只复盘已执行且有可比样本的业务事件。前后观测无法排除自然回落。"""
    items = [r for r in decision["review"] if "observation" in r]
    selected = {a["metric"]: a for a in decision["plans"][0]["actions"]}
    gross = sum(r["observation"]["control"] for r in items)
    cost = sum(r["actual"]["cost"] for r in items)
    return dict(metrics=[r["metric"] for r in items], baseline=score(gross),
                predicted=score(gross-sum(selected[r["metric"]]["prevented"] for r in items), cost),
                guided=score(sum(r["actual"]["events"] for r in items), cost))


def experiment(agents=3, days=30, seed=42):
    if not 1 <= agents <= 8 or not 1 <= days <= 90:
        raise ValueError("坐席上限 1 至 8 人，天数 1 至 90")
    shifts = workload(seed, days)
    report = {"orders":10000, "days":days, "limit":agents, "seed":seed, "cost_per_shift":WAGE,
            "fixed":run(shifts,agents,False,False), "adaptive":run(shifts,agents,True,True),
            "fixed_deadline":run(shifts,agents,False,True), "adaptive_fifo":run(shifts,agents,True,False)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(experiment(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
