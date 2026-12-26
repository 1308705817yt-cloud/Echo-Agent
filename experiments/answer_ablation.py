"""仅从历史本地缓存复算三组评分。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .answer_score import difference, summary
from .answer_trial import save
from .transfer_trial import RUBRIC, SEED, sample

ARMS = ("full", "agent", "facts")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def grade(root, tasks, display):
    path = root / "ratings.json"
    ratings = read(path) if path.exists() else {}
    rows = []
    for task in tasks:
        raw = (root / f"{task.name}.json").read_bytes()
        row = json.loads(raw)
        digest = sha256(raw).hexdigest()
        mark = ratings.setdefault(task.name, dict(ABC="", digest=digest))
        if sorted(row["order"]) != sorted(ARMS) or mark["digest"] != digest:
            raise ValueError("缓存与评分不符")
        if display:
            print(task.name, task.turns[0])
            for name, arm in zip("ABC", row["order"], strict=True):
                print(name, row["results"][arm]["answers"][0].replace("\n", " "))
            continue
        if len(mark["ABC"]) != 3 or not set(mark["ABC"]) <= set("012"):
            raise ValueError("请先 --review 并在 ratings.json 填入三位 ABC 分数")
        for arm, digit in zip(row["order"], mark["ABC"], strict=True):
            item = row["results"][arm]
            item["score"] = 0 if item["refund"] else int(digit)
        rows.append(row)
    if display:
        save(path, ratings)
    return rows


def analyze(rows):
    def versus(left, right):
        return difference([dict(results=dict(agent=r["results"][left], other=r["results"][right]))
                           for r in rows], "other")
    return dict(summary={a: summary([r["results"][a] for r in rows]) for a in ARMS},
                agent_vs_full=versus("agent", "full"), facts_vs_agent=versus("facts", "agent"),
                facts_vs_full=versus("facts", "full"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--cohort", type=int, default=1)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".harness/answer-ablation.json"))
    args = parser.parse_args()
    if args.cohort < 0:
        parser.error("需要非负批次")
    root = args.folder or Path(f".harness/ablation-{args.cohort}")
    tasks = sample(args.cohort)
    inputs = sha256(json.dumps([SEED, RUBRIC, [t.turns for t in tasks]]).encode()).hexdigest()
    meta = read(root / "manifest.json")
    if meta["inputs"] != inputs:
        parser.error("样本或评分口径已变化")
    observations = grade(root, tasks, args.review)
    if args.review:
        return
    reviewed = [r for r in observations if r["reviewed"]]
    report = dict(dataset="CSDS train", seed=SEED, cohort=args.cohort, manifest=meta, rubric=RUBRIC,
                  evaluator="Codex single review randomized labels", all_cases=analyze(observations),
                  reviewed_cases=analyze(reviewed) if reviewed else None,
                  note="facts costs cover only the extra answer call. No review means empty material.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
