"""第 4 批聚合与对应关系校验。只导出统计，不导出问题、答复、目标或参考证据。"""
from collections import Counter
import json
from pathlib import Path

from .answer_score import summary, difference
from .answer_stages import fingerprint, stage_summary
from harness.privacy import evidence_key
from harness.knowledge import Knowledge
from .answer_trial import save
from .paired_tools import reference_rows

ROOT = Path(".harness/stage-4")
ARMS = ("legacy", "reference", "visible", "draft", "gate", "agent")

PAIRS = (("legacy", "agent"), ("reference", "visible"), ("visible", "draft"),
         ("draft", "gate"), ("gate", "agent"), ("draft", "agent"), ("reference", "agent"))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def bundle(root, i):
    return {name: read(root / str(i) / (name+".json")) for name in ("agent", "legacy", "reference", "visible")}


def answers(b):
    a = b["agent"]
    return {**{n: b[n]["answers"][0] for n in ("legacy", "reference", "visible")},
            "draft": a["draft"], "gate": a["gate"], "agent": a["row"]["answers"][0]}


def score(cache, blind, grades):
    if (grades["digest"] != fingerprint(blind) or len(blind) != len(cache)
            or len(cache) != len(grades["grades"])):
        raise ValueError("评分与展示顺序不一致")
    rows = []
    for b, mark, digits in zip(cache, blind, grades["grades"], strict=True):
        texts = answers(b)
        variants = mark["variants"]
        if (fingerprint(b) != mark["digest"] or set(variants) != set(texts.values())
                or len(variants) != len(set(variants)) or len(variants) != len(digits)
                or set(digits) - set("012")):
            raise ValueError("缓存或分数校验失败")
        lookup = dict(zip(variants, map(int, digits), strict=True))
        row = {k: lookup[v] for k, v in texts.items()}
        for k in ("legacy", "agent"):
            actual = b[k]["row"] if k == "agent" else b[k]
            if actual["refund"]:
                row[k] = 0
        rows.append(row)
    return rows


def comparison(rows):
    counts = {k: [sum(r[k] == v for r in rows) for v in (0, 1, 2)] for k in ARMS}
    pairs = {}
    for a, b in PAIRS:
        pairs[a + "_to_" + b] = difference([
            dict(results=dict(agent=dict(score=r[b]), other=dict(score=r[a]))) for r in rows], "other")
    return dict(n=len(rows), scores_0_1_2=counts, pairs=pairs)


def total(records):
    return {k: sum(r["usage"][k] for r in records) for k in
            ("requests", "measured", "input_tokens", "output_tokens", "tokens")}


def report():
    manifest, refs = read(ROOT / "manifest.json"), read(ROOT / "reference.json")
    if fingerprint(refs) != manifest["reference"] or len(refs) != 36:
        raise ValueError("参考标注已变化")
    blind, grades = read(ROOT / "blind.json"), read(ROOT / "scores.json")
    cache = [bundle(ROOT, i) for i in range(len(blind))]
    rows = score(cache, blind, grades)
    if len(rows) != len(refs):
        raise ValueError("样本数量不符")
    agent = [b["agent"]["row"] for b in cache]
    stages = [r["stages"][0] for r in agent]
    needed = [bool(r["ids"]) for r in refs]
    def group(predicate):
        return comparison([r for i, r in enumerate(rows) if predicate(i)])
    docs = Knowledge().docs
    coverage = Counter()
    for i, b in enumerate(cache):
        required = {evidence_key(r) for r in reference_rows(refs[i]["ids"], docs)}
        view = {evidence_key(r) for r in b["agent"]["packet"]["facts"]}
        if b["reference"].get("reused") and view != required:
            raise ValueError("可见与预选证据不一致")
        if not required:
            continue
        for name, stage in (("legacy", b["legacy"]["stages"][0]), ("agent", stages[i])):
            hits = {h for s in stage["searches"] for h in s["hits"]}
            coverage[name + "_searched"] += int(bool(stage["searches"]))
            coverage[name + "_retrieved_all"] += int(required <= hits)
        coverage["agent_visible_all"] += int(required <= view)
    records = {}
    for k in ("legacy", "agent", "visible", "reference"):
        records[k] = [dict(b[k] if k != "agent" else agent[i], score=rows[i][k])
                      for i, b in enumerate(cache) if not b[k].get("reused")]
    for b in cache:
        if b["reference"].get("reused") and b["reference"]["answers"] != b["visible"]["answers"]:
            raise ValueError("复用记录无效")
    costs = [r for arm in records.values() for r in arm]
    first = [read(ROOT / str(i) / "first-replay.json") for i in range(len(rows))]
    def mixed(r):
        return {"search", "replies"}.issubset(r["fields"]) and r["action"] == "Answer"
    def boundary(i):
        s = stages[i]
        if not needed[i]:
            return "no_public_target"
        if not s["searches"]:
            return "no_search_degraded" if s["degraded"] else "no_search"
        return "search_attempted"
    return dict(manifest=manifest, grades_digest=fingerprint(grades), distinct=sum(len(m["variants"]) for m in blind),
                all_cases=comparison(rows), policy_required=group(lambda i: needed[i]),
                no_required_policy=group(lambda i: not needed[i]),
                sent_to_review=group(lambda i: cache[i]["agent"]["sent"]),
                review_returned=group(lambda i: bool(stages[i]["checks"])),
                observed={k: summary(v) for k,v in records.items()},
                reference_reused=len(rows)-len(records["reference"]),
                original_usage=total(costs), stages=stage_summary(agent), policy_coverage=coverage,
                legacy_stages=stage_summary(records["legacy"]),
                public_evidence=Counter(boundary(i) for i in range(len(rows))),
                outcomes=Counter(s["outcome"] for s in stages),
                empty_gate=sum(not b["agent"]["gate"] for b in cache),
                after_filter_recovered=sum(r["draft"] == r["agent"] == 2 and r["gate"] != 2 for r in rows),
                posthoc_routing_replay=dict(n=len(first), usage=total(first),
                    actions=Counter(r["action"] for r in first), mixed_to_answer=sum(map(mixed, first)),
                    mixed_policy=sum(mixed(r) and n for r,n in zip(first, needed, strict=True)),
                    search_present=sum("search" in r["fields"] for r in first)),
                total_usage=total(costs + first))


if __name__ == "__main__":
    result = report()
    save(Path("reports/stage-paired-4.json"), result)
    for k in ("original_usage", "total_usage", "public_evidence", "all_cases"):
        print(k, json.dumps(result[k], ensure_ascii=False))
