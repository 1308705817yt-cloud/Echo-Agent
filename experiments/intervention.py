"""固定种子的巡检模拟。"""
import json
from harness.continuous import Simulation
from harness.store import Store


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
