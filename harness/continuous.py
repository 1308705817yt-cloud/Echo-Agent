"""持续履约实验。模拟表与客服订单、工单及付款完全隔离。"""
import argparse
import json
import math
import random
import threading
from pathlib import Path

from .investigation import ACTIONS, HORIZON, alert, investigate, learned, metrics
from .orders import Blocked
from .store import Store, dump
from .value import EVENT_LOSS, score

RETAIN = 120
CALL_LIMIT = 12
INTERVAL = 3


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS sim_clock(
        id INTEGER PRIMARY KEY CHECK(id=1), tick INTEGER, orders INTEGER, seed INTEGER,
        budget INTEGER, slots INTEGER, version INTEGER, decisions INTEGER, net REAL)""")
    db.execute("INSERT OR IGNORE INTO sim_clock VALUES(1,0,0,42,360,2,0,0,0)")
    db.execute("""CREATE TABLE IF NOT EXISTS sim_batches(
        tick INTEGER PRIMARY KEY, quiet INTEGER, summary TEXT, shipments TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS sim_trials(
        start INTEGER PRIMARY KEY, due INTEGER, report TEXT, result TEXT)""")


def shipments(seed, tick, start, intervention=None):
    """先固定当批各订单的随机冲击，再计算不干预与执行两种结果。调查工具看不到潜在结果。"""
    rng = random.Random(seed*1000003+tick)
    cycle, phase = divmod(tick-1, 12)
    incident = random.Random(seed+cycle*7919)
    axis = incident.choice(["hub","carrier","region"])
    group = incident.randrange(3)
    # 有些冲击会自行消退，干预也可能完全没有收益。
    duration = incident.choice([1,4,4,5,5])
    count = rng.randint(115,155)
    name = intervention["action"] if intervention else ""
    target = intervention["target"] if intervention else {}
    capacity = ACTIONS[name]["capacity"] if name else 0
    rows = []
    for index in range(count):
        hub = rng.randrange(3)
        dims = dict(hub=hub, carrier=rng.randrange(3), region=hub if rng.random()<.3 else rng.randrange(3),
                    product=rng.randrange(5), channel=rng.randrange(2))
        affected = dims[axis]==group and 5<=phase<5+duration
        labels = {"hub":("华东仓","华南仓","华北仓"),"region":("东区","南区","北区"),
                  "carrier":("远航","星桥","晨风"),"product":("耳机","手机","平板","茶杯","键盘"),
                  "channel":("自营","平台")}
        row = {k:labels[k][v] for k,v in dims.items()}
        chosen = capacity>0 and all(row[k]==v for k,v in target.items())
        capacity -= int(chosen)
        # 延误会提高售后概率。调度改变延误，告知改变延误后的投诉概率。保留改派失误风险。
        delay, issue, remedy, adverse, refund = [rng.random() for _ in range(5)]
        delayed = delay < (.79 if affected else .065)
        control = issue < (.62 if delayed else .012)
        actual_delay = delayed
        if chosen and name in ("reroute","expedite"):
            efficacy = (.72 if axis=="carrier" else .46) if name=="reroute" else (.53 if axis=="hub" else .32)
            actual_delay = (delayed and remedy>=efficacy) or adverse<(.04 if name=="reroute" else .01)
        probability = .62 if actual_delay else .012
        if chosen and name=="notify" and actual_delay:
            probability *= .74
        issue_now = issue < probability
        row.update(id=start+index+1, delay=int(actual_delay), refund=int(issue_now and refund<.28),
                   complaint=int(issue_now and refund>=.28), issue=int(issue_now),
                   treated=int(chosen), control=int(control))
        rows.append(row)
    return rows


def paired(rows):
    control = sum(r["control"] for r in rows)
    actual = sum(r["issue"] for r in rows)
    return dict(n=len(rows), treated=sum(r["treated"] for r in rows),
                control=control, actual=actual, exposed=sum(r["control"]*r["treated"] for r in rows),
                saved=control-actual, changed=sum(r["control"]!=r["issue"] for r in rows))


def finish(report, end):
    counts = {k:sum(b[k] for b in report["batches"]) for k in report["batches"][0]}
    cost = report["plans"][0]["cost"]
    base = score(counts["control"])
    active = score(counts["actual"], cost)
    net = round(base["total"]-active["total"],2)
    # 对同订单损失差计算描述性区间。批次间相关和模拟假设限制外推。
    n = counts["n"]
    se = EVENT_LOSS*math.sqrt(max(0,(n*counts["changed"]-counts["saved"]**2)/(n-1)))
    ci = [round(net+s*1.96*se,2) for s in (-1,1)]
    verdict = ("仅观察" if not report["action"] else "样本不足" if counts["changed"]<5
               else "净收益为正" if ci[0]>0 else "净损失" if ci[1]<0 else "证据不足")
    return dict(**counts, end=end, action=report["action"], segment=segment(report),
                baseline=base, execution=active,
                net=net, interval=ci, verdict=verdict, error=round(net-report["expected_net"],2))


def segment(report):
    return sorted(report["target"]["target"]) if report["target"] else []


def calibration(results, tick, axes=None):
    # 仓库积压与承运商延误的干预效果未必可迁移。按调查维度分层，不使用生成器内的隐含原因。
    return learned([dict(r,control=r["exposed"]) for r in results if r["action"]
                    and (axes is None or r.get("segment")==axes)], tick)


class Simulation:
    """单实例单步推进。模型调用在写事务外执行，版本检查防止旧结果覆盖暂停或调参。"""
    def __init__(self, store, model=None, *, learn=True):
        self.store, self.model = store, model
        self.learn = learn
        self.running = False
        self.remaining = 0
        self.error = ""
        self.gate = threading.Lock()
        with store.transaction() as db:
            setup(db)

    def clock(self):
        return self.store.rows("SELECT * FROM sim_clock")[0]

    def history(self):
        return [json.loads(r["result"]) for r in self.store.rows(
            "SELECT result FROM sim_trials WHERE result IS NOT NULL ORDER BY start DESC LIMIT 60")][::-1]

    def control(self, command, *, budget=360, slots=2, online=False):
        if command not in ("start","pause","step") or not 0<=budget<=2000 or not 0<=slots<=8:
            raise Blocked("无效模拟参数")
        if command=="step":
            if self.running:
                raise Blocked("请先暂停自动模拟")
            return self.advance(resources=(budget, slots))
        with self.store.transaction() as db:
            if command=="start":
                if self.running:
                    raise Blocked("模拟已经运行")
                if online and self.model is None:
                    raise Blocked("当前未启用在线模型")
                db.execute("UPDATE sim_clock SET budget=?,slots=?,version=version+1",(budget,slots))
                self.remaining = CALL_LIMIT if online else 0
                self.running = True
                self.error = ""
            else:
                db.execute("UPDATE sim_clock SET version=version+1")
                self.running, self.remaining = False, 0
        return self.snapshot()

    def advance(self, automatic=False, resources=None):
        if not self.gate.acquire(blocking=False):
            raise Blocked("上一个批次正在调查中")
        try:
            with self.store.lock:
                state = self.clock()
                if resources:
                    state["budget"], state["slots"] = resources
                if self.running != automatic:
                    raise Blocked("模拟运行状态已变化")
                allowance = self.remaining
            self._step(state, allowance)
        finally:
            self.gate.release()
        return self.snapshot()

    def _step(self, state, allowance):
        tick = state["tick"]+1
        pending = self.store.rows("SELECT * FROM sim_trials WHERE result IS NULL")
        report = json.loads(pending[0]["report"]) if pending else None
        action = report["plans"][0]["actions"][0] if report and report["action"] else None
        intervention = dict(action=action["metric"],target=report["target"]["target"]) if action else None
        rows = shipments(state["seed"], tick, state["orders"], intervention)
        info = dict(tick=tick, **metrics(rows), phase="巡检", cost=0, net=None)
        result, decision, quiet = None, None, False
        if report:
            info["phase"] = "执行" if action else "观察"
            info["cost"] = report["plans"][0]["cost"] if not report["batches"] else 0
            report["batches"].append(paired(rows))
            if tick==pending[0]["due"]:
                result = finish(report, tick)
                info.update(phase="复盘", net=result["net"])
        else:
            past = self.store.rows("SELECT shipments FROM sim_batches WHERE quiet=1 ORDER BY tick DESC LIMIT 8")
            history = [r for b in past for r in json.loads(b["shipments"])]
            signal = alert(rows,history) if len(past)>=5 else None
            if signal:
                results = self.history() if self.learn else []
                estimates = calibration([], tick)
                decision = investigate(rows,history,signal,estimates,state["budget"],state["slots"],
                                       self.model,allowance,
                                       estimate_target=lambda target: calibration(results,tick,sorted(target)),
                                       still_running=lambda: self.running and self.clock()["version"]==state["version"])
                chosen = decision["plans"][0]["actions"]
                decision.update(start=tick,due=tick+HORIZON,batches=[],
                                action=chosen[0]["metric"] if chosen else "")
                info["phase"] = "异常"
            else:
                quiet = True
                if len(past)<5:
                    info["phase"] = "积累基线"
        with self.store.transaction() as db:
            if not db.execute("""UPDATE sim_clock SET tick=?,orders=orders+?,version=version+1,
                    decisions=decisions+?,net=net+?,budget=?,slots=? WHERE version=?""",
                    (tick,len(rows),int(bool(decision)),result["net"] if result else 0,
                     state["budget"],state["slots"],state["version"])).rowcount:
                raise Blocked("状态已变更，旧批次未提交")
            db.execute("INSERT INTO sim_batches VALUES(?,?,?,?)",(tick,int(quiet),dump(info),dump(rows)))
            if decision:
                db.execute("INSERT INTO sim_trials VALUES(?,?,?,NULL)",(tick,tick+HORIZON,dump(decision)))
            if report:
                db.execute("UPDATE sim_trials SET report=?,result=? WHERE start=?",
                           (dump(report),dump(result) if result else None,report["start"]))
            db.execute("DELETE FROM sim_batches WHERE tick<=?",(tick-RETAIN,))
            db.execute("DELETE FROM sim_trials WHERE start<=?",(tick-6*RETAIN,))
            if decision:
                self.remaining -= decision["calls"]

    def snapshot(self):
        with self.store.lock:
            state = self.clock()
            history = self.history()
            trials = [dict(**json.loads(x["report"]),result=json.loads(x["result"] or "null"))
                      for x in self.store.rows("SELECT * FROM sim_trials ORDER BY start DESC LIMIT 6")]
            series = [json.loads(x["summary"]) for x in self.store.rows(
                "SELECT summary FROM sim_batches ORDER BY tick DESC LIMIT 32")][::-1]
            axes = segment(trials[0]) if trials else []
            return dict(**state, running=self.running, busy=self.gate.locked(), error=self.error,
                        series=series, trials=trials, profile_axes=axes,
                        profiles=calibration(history if self.learn else [],state["tick"],axes),
                        model_available=self.model is not None, remaining=self.remaining, interval=INTERVAL,
                        event_loss=EVENT_LOSS, labels={k:v["label"] for k,v in ACTIONS.items()})


def experiment(seed=42, batches=120, model=None, *, learn=True):
    if not 1<=batches<=720:
        raise ValueError("单次报告限 1 到 720 批，工作台可持续运行")
    store = Store(":memory:")
    try:
        sim = Simulation(store,model,learn=learn)
        with store.transaction() as db:
            db.execute("UPDATE sim_clock SET seed=?", (seed,))
        sim.control("start",online=model is not None)
        for _ in range(batches):
            sim.advance(automatic=True)
        sim.control("pause")
        windows = [json.loads(row["result"]) for row in store.rows(
            "SELECT result FROM sim_trials WHERE result IS NOT NULL ORDER BY start")]
        return dict(**sim.snapshot(), windows=windows)
    finally:
        store.db.close()


def compare(seeds=range(10), batches=120):
    """保持订单与随机冲击不变，比较固定先验与根据历史调整的策略。"""
    from statistics import mean, stdev
    def summary(run):
        results = run["windows"]
        return dict(net=run["net"], cost=sum(r["execution"]["cost"] for r in results),
                    saved=sum(r["saved"] for r in results), windows=len(results),
                    losses=sum(r["net"]<0 for r in results),
                    mae=round(mean(abs(r["error"]) for r in results),2) if results else None)
    pairs = []
    for seed in seeds:
        base = experiment(seed, batches, learn=False)
        tuned = experiment(seed, batches)
        def exposure(run):
            return [(w["end"],w["n"],w["control"]) for w in run["windows"]]
        if exposure(base)!=exposure(tuned):
            raise ValueError("对照样本不一致")
        pairs.append(dict(seed=seed, orders=base["orders"], fixed=summary(base), learned=summary(tuned),
                          delta=tuned["net"]-base["net"]))
    delta = [row["delta"] for row in pairs]
    radius = 1.96*stdev(delta)/math.sqrt(len(delta)) if len(delta)>1 else None
    return dict(batches=batches, runs=pairs, mean_delta=mean(delta), worse=sum(x<0 for x in delta),
                better=sum(x>0 for x in delta), approximate_95_ci=(
                    [round(mean(delta)+s*radius,2) for s in (-1,1)] if radius is not None else None))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--compare", action="store_true", help="10 个种子离线对照历史校准")
    parser.add_argument("--project-key", action="store_true")
    args = parser.parse_args()
    from .model import DeepSeek, use_project_key
    if args.project_key:
        if not args.live:
            parser.error("需要同时指定 --live")
        use_project_key()
    if args.compare and args.live:
        parser.error("多种子对照仅支持离线模式")
    data = compare(range(args.seed,args.seed+10),args.batches) if args.compare else experiment(
        args.seed,args.batches,DeepSeek() if args.live else None)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
    if args.compare:
        print(dump({k:v for k,v in data.items() if k!="runs"}))
        raise SystemExit
    print(dump({k:data[k] for k in ("tick","orders","decisions","net","profiles")}))
    for trial in data["trials"]:
        print(dump({k:trial[k] for k in ("start","selected_by","calls","fallback","inference")}))
