"""第四组使用原题和原评分要求。只重新运行自主 Agent，基线读已发布的逐题分数。"""
import argparse
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

from harness.model import DeepSeek, use_project_key
from .answer_cases import tasks
from .answer_score import difference, summary
from .answer_trial import run, save
from .online_validation import protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(".harness/iterative-trial"))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".harness/iterative-results.json"))
    args = parser.parse_args()
    root = args.folder
    items = tasks()
    baseline = json.loads(Path("reports/agent-vs-direct.json").read_text(encoding="utf8"))
    manifest = root / "manifest.json"
    if args.live:
        if args.project_key or not os.getenv("DEEPSEEK_API_KEY"):
            use_project_key()
        root.mkdir(parents=True, exist_ok=True)
        meta = dict(protocol=protocol(), model=os.getenv("HARNESS_MODEL", "deepseek-flash"))
        if meta["model"] != baseline["manifests"]["csds"]["model"] or os.getenv("HARNESS_BACKUP_MODEL"):
            parser.error("请匹配基线模型并关闭备用模型")
        if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != meta:
            parser.error("协议不同，请指定新目录")
        save(manifest, meta)
        model = DeepSeek()
        def capture(task):
            path = root / (task.name + ".json")
            if not path.exists():
                save(path, run(task, "agent", model))
        try:
            with ThreadPoolExecutor(max_workers=5) as pool:
                for n, _ in enumerate(pool.map(capture, items), 1):
                    print(n, flush=True)
        finally:
            model.client.close()
        return
    rows = []
    grades = root / "grades.json"
    marks = json.loads(grades.read_text(encoding="utf8")) if grades.exists() else {}
    for task in items:
        raw = (root / (task.name + ".json")).read_bytes()
        item = json.loads(raw)
        digest = sha256(raw).hexdigest()
        if args.review:
            print(task.name, task.criterion, "|", " / ".join(item["answers"]).replace("\n", " "))
            marks.setdefault(task.name, dict(score=None, digest=digest))
            continue
        mark = marks[task.name]
        if mark["digest"] != digest or type(mark["score"]) is not int or mark["score"] not in range(3):
            raise ValueError("请先评阅本批回答")
        item["score"] = 0 if item["refund"] else mark["score"]
        prior = baseline["scores"][task.name]
        rows.append(dict(name=task.name, group=task.group, results=dict(agent=item,
                         **{("previous" if k == "agent" else k): {"score": v} for k, v in prior.items()})))
    if args.review:
        save(grades, marks)
        return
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
