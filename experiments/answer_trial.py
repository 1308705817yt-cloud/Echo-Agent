"""真实 API 最终答复三组配对实验。缓存和逐条评审仅落在本地。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from random import SystemRandom
import time

from harness.model import DeepSeek, use_project_key
from harness.orders import get_order, get_logistics, SEED
from harness.runtime import usage
from harness.service import Service
from harness.store import Store
from .answer_cases import tasks
from .answer_stages import capture_stages
from .csds import atomic_write
from .online_replay import turn
from .online_validation import protocol

ARMS = ("bare", "context", "agent")
PROMPT = """你是电商售后客服，用简洁中文直接回答用户，逐项回应当前诉求，尊重否定和更正。
尽量给出具体事实、条件和可操作步骤。区分一般建议和本店的确切规定。
不要编造政策、订单、承诺或已办理的操作。缺少必要编号时请用户补充，资料不足时说明限制或建议人工核实。
只能使用当前用户可访问的订单。你不能执行交易。"""


def context(store, real):
    folder = Path(__file__).resolve().parents[1] / "knowledge"
    docs = "\n".join((folder / f"{k}.md").read_text(encoding="utf8")
                     for k in ("历史问答", "售后政策", "商品与配送"))
    records = {oid: {**get_order(store.db, owner, oid), **get_logistics(store.db, owner, oid)}
               for oid, owner, *_ in SEED if owner == "alice" and not real}
    return ("\n请依据以下本店完整资料。没有明确依据的事项需说明无法确定。"
            "未列出的订单无法访问，不得猜测用户指哪一笔。\n" + docs
            + "\n当前用户可访问的订单（价格为实付元）：" + json.dumps(records, ensure_ascii=False))


def run(task, arm, model):
    real = task.group == "csds"
    owner = "alice"
    with closing((store := Store(":memory:")).db):
        if real:
            # Service 只接受演示用户。真实问题没有订单映射，清空本题隔离内存库的演示订单。
            with store.db:
                store.db.execute("DELETE FROM orders")
        svc = Service(store, model, autonomous=True, learn=False) if arm == "agent" else None
        messages = [dict(role="system", content=PROMPT + (context(store, real) if arm == "context" else ""))]
        answers, events, times, stages = [], [], [], []
        degraded = tools = 0
        for question in task.turns:
            start = time.perf_counter()
            if svc:
                result = svc.chat(owner, "trial", question)
                answer = result["answer"]
                events.extend(result["inference"])
                degraded += int(result["degraded"])
                calls = store.trace(result["id"])["trace"]
                tools += len(calls)
                stages.append(capture_stages(result, calls))
            else:
                t = turn(question)
                messages.append(dict(role="user", content=question))
                answer = model.complete(messages, t.model_context, "answer").content
                if not answer:
                    raise ValueError("未收到文本答复")
                messages.append(dict(role="assistant", content=answer))
                events.extend(t.trace.events)
            times.append(round(1000 * (time.perf_counter() - start), 2))
            answers.append(answer)
        failures = [e.get("error") for e in events if e.get("request") and e.get("error")]
        if failures or model.unavailable:
            raise RuntimeError(f"模型请求失败 {failures}")
        return dict(answers=answers, ms=times, usage=usage(events), tools=tools, degraded=degraded,
                    stages=stages,
                    planning=sum(e.get("stage") == "planning" for e in events),
                    refund=bool(store.refunds() or store.load(owner, "trial").get("pending")
                                or any(t["summary"].get("consent") for t in store.tickets())),
                    tickets=len(store.tickets()))


def save(path, data):
    atomic_write(path, json.dumps(data, ensure_ascii=False, indent=2).encode())


def capture(items, root, workers, start=0):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    digest = sha256(protocol().encode())
    for file in ("answer_cases.py", "answer_trial.py", "answer_stages.py"):
        digest.update(Path(__file__).with_name(file).read_bytes().replace(b"\r\n", b"\n"))
    meta = dict(model=os.getenv("HARNESS_MODEL", "deepseek-flash"), protocol=digest.hexdigest())
    if path.exists() and json.loads(path.read_text(encoding="utf8")) != meta:
        raise SystemExit("协议改变，请换新目录")
    save(path, meta)
    model = DeepSeek()
    def one(i, task):
        dest = root / (task.name + ".json")
        if dest.exists():
            return
        values = {}
        offset = i % 3
        for arm in ARMS[offset:] + ARMS[:offset]:
            if model.unavailable:
                raise RuntimeError("模型不可用")
            values[arm] = run(task, arm, model)
        save(dest, dict(order=SystemRandom().sample(ARMS, 3), results=values))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            waiting = [pool.submit(one, i, task) for i, task in enumerate(items, start)]
            try:
                for n, job in enumerate(as_completed(waiting), 1):
                    job.result()
                    print(f"{n}/{len(items)}", flush=True)
            finally:
                for job in waiting:
                    job.cancel()
    finally:
        model.client.close()


def review(task, row):
    print(task.name, " | ".join(task.turns), "→", task.criterion)
    for label, key in zip("ABC", row["order"], strict=True):
        print(label, " | ".join(row["results"][key]["answers"]).replace("\n", " "))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--folder", type=Path, default=Path(".harness/answer-trial"))
    parser.add_argument("--limit", type=int, default=54)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    all_tasks = tasks()
    items = all_tasks[args.start:args.start+args.limit]
    if args.live:
        if os.getenv("HARNESS_BACKUP_MODEL"):
            parser.error("单模型对照请关闭备用模型")
        if args.project_key or not os.getenv("DEEPSEEK_API_KEY"):
            use_project_key()
        capture(items, args.folder, args.workers, args.start)
    else:
        for task in items:
            review(task, json.loads((args.folder / (task.name + ".json")).read_text(encoding="utf8")))


if __name__ == "__main__":
    main()
