"""固定种子、共同随机冲击下的模拟干预对照。"""
import argparse
import json
import math
from pathlib import Path
from harness.continuous import Simulation
from harness.store import Store, dump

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
    from harness.model import DeepSeek, use_project_key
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
