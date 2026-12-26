"""仅复查主实验中丢失标注主题的窗口。独立复测，结果不回填主实验。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from harness.binding import bind
from harness.model import DeepSeek, use_project_key
from harness.router import route
from harness.state import ClassificationInput
from . import csds, online_replay as replay
from .online_metrics import metering
from .online_validation import prepare, protocol


def select(samples, results):
    for (chunks, gold), rows in zip(samples, results, strict=True):
        lost = (gold & set().union(*(r["model"] for r in rows))) - set().union(*(r["harness"] for r in rows))
        for text, row in zip(chunks, rows, strict=True):
            topics = lost.intersection(row["model"])
            if topics:
                yield text, topics, row


def audit(text, model):
    t = replay.turn(text)
    try:
        choice = model.classify(ClassificationInput(text, (), False, t.model_context))
    except Exception as exc:
        return [], [], type(exc).__name__, replay.meter(t.trace.events)
    query = bind(text, {})
    decision = route(query, replay.Replay(choice), t.model_context)
    after = replay.plan(replay.turn(text), replay.Replay(choice))
    if decision.degraded:
        reason = next((e["error"] for e in t.trace.events if e["stage"] == "fallback"), "fallback")
    elif decision.intent == "clarify" and query.resolve(choice.reference) is None:
        reason = "unresolved_reference"
    elif decision.intent in ("unclear", "unknown", "too_many", "security", "restricted"):
        reason = decision.intent
    else:
        reason = "other_route"
    return replay.native(choice), after, reason, replay.meter(t.trace.events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".harness/online-audit.json"))
    args = parser.parse_args()
    version = protocol()
    cache = Path(".harness/online-replay") / version
    samples = prepare(csds.verified(csds.ROOT, "val"))
    rows = [json.loads((cache / f"{i}.json").read_text(encoding="utf8")) for i in range(len(samples))]
    cases = list(select(samples, rows))
    if args.project_key:
        use_project_key()
    model = DeepSeek()
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda case: audit(case[0], model), cases))
    finally:
        model.client.close()
    counts = Counter()
    for (_, expected, _), (raw, after, reason, _) in zip(cases, results, strict=True):
        if not expected.intersection(raw):
            counts["not_recalled_again"] += 1
        elif expected.intersection(raw) - set(after):
            counts[reason] += 1
        else:
            counts["retained_on_repeat"] += 1
    report = dict(protocol=version, windows=len(cases), repeat=counts,
                  originally_empty=sum(not r["harness"] for _, _, r in cases),
                  originally_degraded=sum(r["degraded"] for _, _, r in cases),
                  meter=metering([r[-1] for r in results]))
    if model.unavailable or protocol() != version:
        raise SystemExit("授权失效或协议已变更")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    csds.atomic_write(args.output, (json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    print(report)


if __name__ == "__main__":
    main()
