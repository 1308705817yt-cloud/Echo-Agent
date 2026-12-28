"""任务型 Agent 和一次性知识库原文直答。仅使用隔离的模拟库，默认不联网。"""
import argparse
from contextlib import closing
import json
import os
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from pathlib import Path
from time import perf_counter, time_ns

from harness.common import dump
from harness.knowledge import Knowledge
from harness.model import DEFAULT_VERSION, DeepSeek, use_project_key
from harness.privacy import redact
from harness.runtime import model_budget, usage
from harness.service import Service
from harness.state import Turn
from harness.store import Store

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/fixtures/legacy"
OWNER = "alice"


def seed(db):
    orders = json.loads((DATA / "orders.json").read_text(encoding="utf-8"))
    with db:
        db.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", [
            (oid, OWNER, name, cents, status, days, dump(shipping))
            for oid, name, cents, status, days, shipping in orders])


def full_context():
    """唯一对照组直接使用公开 Markdown 原文，完全不读取业务库。"""
    if not os.getenv("HARNESS_REPLAY_DIR"):
        raise ValueError("历史对照仅允许在隔离回归中运行")
    files = sorted((Path(os.environ["HARNESS_REPLAY_DIR"]) / "knowledge").glob("*.md"))
    if not files:
        raise ValueError("知识库为空")
    return "\n\n".join(path.read_text(encoding="utf-8") for path in files)


def direct_input(context, question):
    return [dict(role="user", content="请根据以下知识库回答问题。\n\n" + context + "\n\n问题：" + redact(question))]


def run(service, context, cid, question, arm):
    diagnostics = {}
    start = perf_counter()
    if arm == "agent":
        result = service.chat(OWNER, cid, question)
        events = result["inference"]
        answer = result["answer"]
        elapsed = perf_counter() - start
        failed = result["degraded"] or result["outcome"] in ("failed", "blocked")
        plans = [e for e in events if e["stage"] == "query_plan"]
        final = next((e for e in reversed(events) if e["stage"] == "aggregate"), {})
        trace = service.store.trace(result["id"])["trace"]
        diagnostics = dict(
            route=result["route"], outcome=result["outcome"],
            queries=[q for p in plans for q in p["queries"]], ignored=sum(p["ignored"] for p in plans),
            quality=[e for e in events if e["stage"] in ("program_check", "answer_check")],
            sources=final.get("sources", []),
            records=[f'{c["tool"]}:{c["arguments"]["order_id"]}' for c in trace
                     if c["tool"] in ("get_order", "get_logistics", "get_status") and not c.get("error")],
            errors=[c["tool"] for c in trace if c.get("error")],
            stops=[e["reason"] for e in events if e["stage"] == "stop"],
        )
    elif arm == "direct":
        t = Turn(OWNER, cid, question, {}, DEFAULT_VERSION)
        msg = service.model.complete(direct_input(context, question),
                                turn=t.model_context, stage="answer", max_tokens=1024)
        elapsed = perf_counter() - start
        events = t.trace.events
        answer = (msg.content or "").strip()
        failed = not answer or bool(msg.tool_calls)
    else:
        raise ValueError("未知评测组")
    return dict(answer=answer, failed=failed, usage=usage(events),
                seconds=round(elapsed, 3), **diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="实际调用 DeepSeek，按量计费")
    parser.add_argument("--limit", type=int, help="只运行前 N 题")
    parser.add_argument("--cases", type=Path, default=DATA / "cases.txt", help="每行 编号|问题，后续列不发送")
    args = parser.parse_args()
    cases, seen = [], set()
    for line in args.cases.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cid, _, rest = line.partition("|")
        question = rest.partition("|")[0].strip()
        if not cid or cid in seen or not question or len(question) > 500:
            parser.error("题号应唯一，问题长度应为 1 到 500 字")
        cases.append((cid, question))
        seen.add(cid)
    if not cases:
        parser.error("题集不能为空")
    if args.limit is not None:
        if not 1 <= args.limit <= len(cases):
            parser.error("题数超出范围")
        cases = cases[:args.limit]
    with TemporaryDirectory() as folder:
        with ZipFile(ROOT / "archive" / "legacy-fixtures.zip") as archive:
            archive.extractall(folder)
        previous = os.environ.get("HARNESS_REPLAY_DIR")
        try:
            os.environ["HARNESS_REPLAY_DIR"] = folder
            compare(args, cases)
        finally:
            if previous is None:
                os.environ.pop("HARNESS_REPLAY_DIR", None)
            else:
                os.environ["HARNESS_REPLAY_DIR"] = previous


def compare(args, cases):
    kb, store = Knowledge(), Store(":memory:")
    with closing(store.db):
        seed(store.db)
        context = full_context()
        for _, question in cases:
            model_budget(direct_input(context, question), {})
        print(f"{len(cases)} 题，直答只读知识库原文。需要查订单的题单列。")
        if not args.live:
            print("仅检查数据和输入预算，未调用模型。")
            return
        use_project_key()
        model = DeepSeek()
        path = ROOT / ".harness" / f"full-context-{time_ns()}.jsonl"
        path.parent.mkdir(exist_ok=True)
        print(path)
        with closing(model.client), path.open("x", encoding="utf-8") as out:
            service = Service(store, model, kb=kb, learn=False)
            for index, (cid, question) in enumerate(cases):
                arms = ("agent", "direct") if index % 2 == 0 else ("direct", "agent")
                pair = dict(id=cid, question=question, model=os.getenv("HARNESS_MODEL", "deepseek-flash"))
                for arm in arms:
                    pair[arm] = run(service, context, cid, question, arm)
                pair["uses_business_data"] = bool(pair["agent"]["records"] or "operation" in pair["agent"]["route"])
                print(dump(pair), file=out, flush=True)
                print(cid, *(f'{a} {pair[a]["usage"]["requests"]} 次' for a in arms))


if __name__ == "__main__":
    main()
