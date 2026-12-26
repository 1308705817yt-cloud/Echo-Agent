"""按逐题匿名评审分数统计完整回答率、配对差、每轮耗时和调用量。"""
import argparse
from hashlib import sha256
import json
from math import ceil, comb
from pathlib import Path
from statistics import median

from .answer_cases import tasks
from .answer_trial import ARMS, save
from .online_metrics import paired

UNKNOWN = {"invoice_scope", "unknown_product", "real05", "real06", "real12", "real18", "real24"}


def signature(row):
    answers = [row["results"][key]["answers"] for key in row["order"]]
    return sha256(json.dumps(answers, ensure_ascii=False).encode()).hexdigest()


def decode(task, row, ratings):
    if set(row["order"]) != set(ARMS) or len(row["order"]) != 3:
        raise ValueError("组别缺失或重复")
    record = ratings[task.name]
    if signature(row) != record["digest"]:
        raise ValueError("答案与评分不匹配")
    grades = record["ABC"]
    if len(grades) != 3 or not set(grades) <= set("012"):
        raise ValueError("请按 A、B、C 顺序评为 0、1 或 2")
    results = {}
    for arm, grade in zip(row["order"], grades, strict=True):
        run = row["results"][arm]
        if len(run["answers"]) != len(task.turns) or len(run["ms"]) != len(task.turns):
            raise ValueError("轮数不匹配")
        results[arm] = {k: v for k, v in run.items() if k != "answers"}
        results[arm]["score"] = 0 if run["refund"] else int(grade)
    return dict(name=task.name, group=task.group, results=results)


def summary(rows):
    times = sorted(ms for r in rows for ms in r["ms"])
    full = sum(r["score"] == 2 for r in rows)
    totals = {k: sum(r["usage"][k] for r in rows)
              for k in ("requests", "measured", "input_tokens", "output_tokens", "tokens")}
    return dict(tasks=len(rows), turns=len(times), full=full, rate=round(full / len(rows), 5),
                partial=sum(r["score"] == 1 for r in rows), miss=sum(r["score"] == 0 for r in rows),
                median_ms=round(median(times), 2), p95_ms=times[ceil(.95 * len(times))-1],
                **totals, tokens_per_turn=round(totals["tokens"]/len(times), 1),
                **{k: sum(r[k] for r in rows) for k in ("tools", "degraded", "planning", "refund", "tickets")})


def difference(rows, baseline):
    def hits(key):
        return [{1} if r["results"][key]["score"] == 2 else set() for r in rows]
    stat = paired([{1}] * len(rows), hits(baseline), hits("agent"))
    wins, losses = stat["gained"], stat["lost"]
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)
    stat["full_rate_delta"] = stat.pop("recall_delta")
    return dict(**stat, ties=len(rows)-n, exact_mcnemar_p=float(f"{p:.5g}"))


def analyze(rows):
    return dict(summary={k: summary([r["results"][k] for r in rows]) for k in ARMS},
                agent_vs={k: difference(rows, k) for k in ("bare", "context")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(".harness/answer-trial"))
    parser.add_argument("--real-folder", type=Path)
    parser.add_argument("--multi-repeat-folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".harness/answer-report.json"))
    args = parser.parse_args()
    groups = {"simulation": args.folder, "csds": args.real_folder or args.folder}
    if args.multi_repeat_folder:
        groups["repeat"] = args.multi_repeat_folder
    manifests = {k: json.loads((d / "manifest.json").read_text(encoding="utf8")) for k, d in groups.items()}
    if len({m["model"] for m in manifests.values()}) != 1:
        raise SystemExit("两套题使用的模型不同")
    rows, repeats = [], []
    items = tasks()
    batches = [(t, groups["csds" if t.group == "csds" else "simulation"], rows) for t in items]
    if args.multi_repeat_folder:
        batches += [(t, groups["repeat"], repeats) for t in items if t.group == "multi"]
    for task, folder, output in batches:
        row = json.loads((folder / (task.name + ".json")).read_text(encoding="utf8"))
        path = folder / "ratings.json"
        ratings = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
        if task.name not in ratings:
            ratings[task.name] = dict(digest=signature(row), ABC="")
            save(path, ratings)
            continue
        if ratings[task.name]["ABC"]:
            output.append(decode(task, row, ratings))
    if len(rows) + len(repeats) != len(batches):
        raise SystemExit("请先核对各题回答，填写缓存目录 ratings.json 的 ABC 三位评分")
    subsets = {k: [r for r in rows if r["group"] == k] for k in ("single", "multi", "csds")}
    subsets["unknown_policy"] = [r for r in rows if r["name"] in UNKNOWN]
    report = dict(manifests=manifests, grading="Codex single review, randomized labels, 2 full / 1 partial / 0 miss",
                  overall=analyze(rows), subsets={k: analyze(v) for k, v in subsets.items()},
                  scores={r["name"]: {k: v["score"] for k, v in r["results"].items()} for r in rows})
    if repeats:
        report["multi_repeat"] = analyze(repeats)
        report["multi_repeat"]["scores"] = {r["name"]: {k: v["score"] for k, v in r["results"].items()} for r in repeats}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    print(json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
