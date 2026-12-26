"""用历史缓存和已有逐题评分复算第四组开发回归。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .answer_cases import tasks
from .answer_score import difference, summary
from .answer_trial import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(".harness/iterative-final"))
    parser.add_argument("--output", type=Path, default=Path(".harness/iterative-results.json"))
    args = parser.parse_args()
    root = args.folder
    items = tasks()
    baseline = json.loads(Path("reports/agent-vs-direct.json").read_text(encoding="utf8"))
    manifest = root / "manifest.json"
    rows = []
    grades = root / "grades.json"
    marks = json.loads(grades.read_text(encoding="utf8"))
    for task in items:
        raw = (root / (task.name + ".json")).read_bytes()
        item = json.loads(raw)
        digest = sha256(raw).hexdigest()
        mark = marks[task.name]
        if mark["digest"] != digest or type(mark["score"]) is not int or mark["score"] not in range(3):
            raise ValueError("请先评阅本批回答")
        item["score"] = 0 if item["refund"] else mark["score"]
        prior = baseline["scores"][task.name]
        rows.append(dict(name=task.name, group=task.group, results=dict(agent=item,
                         **{("previous" if k == "agent" else k): {"score": v} for k, v in prior.items()})))

    def summarize(part):
        return dict(metrics=summary([r["results"]["agent"] for r in part]),
                    versus={key: difference(part, key) for key in ("bare", "context", "previous")})
    report = dict(manifest=json.loads(manifest.read_text(encoding="utf8")),
                  baseline="agent-vs-direct.json", grading="Codex, single unblinded follow-up review",
                  overall=summarize(rows), scores={r["name"]: r["results"]["agent"]["score"] for r in rows},
                  subsets={k: summarize([r for r in rows if r["group"] == k]) for k in ("single", "multi", "csds")})
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, report)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
