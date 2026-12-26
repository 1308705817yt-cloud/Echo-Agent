"""第 5 批只读汇总。评分文件与匿名展示、全量逐题缓存相互绑定。"""
from collections import Counter
import json
from pathlib import Path

from harness.privacy import evidence_key
from harness.knowledge import Knowledge
from .answer_score import difference, summary
from .answer_stages import fingerprint, stage_summary
from .answer_trial import save
from .paired_tools import reference_rows
from .stage_score import bundle, comparison, read, score, total

ROOT = Path(".harness/stage-5")
DIGEST = "602f963084cf745a879ce6fb4336d5d0d92f3394360ce8038e1895053b56e780"


def compare(rows):
    if not rows:
        return None
    result = comparison(rows)
    result["pairs"]["visible_to_agent"] = difference([
        dict(results=dict(agent=dict(score=r["agent"]), other=dict(score=r["visible"]))) for r in rows], "other")
    return result


def report(root=ROOT):
    manifest, refs = read(root / "manifest.json"), read(root / "reference.json")
    blind, grades = read(root / "blind.json"), read(root / "scores.json")
    if (len(refs) != len(blind) or len(refs) != 36 or fingerprint(refs) != manifest["reference"]
            or manifest["inputs"] != DIGEST or grades["manifest"] != fingerprint(manifest)):
        raise ValueError("输入、参考标注或评分绑定不一致")
    cache = [bundle(root, i) for i in range(len(blind))]
    if fingerprint([(b["agent"]["packet"]["question"],) for b in cache]) != DIGEST:
        raise ValueError("输入次序不一致")
    rows = score(cache, blind, grades)
    docs = Knowledge().docs
    records = {k: [] for k in ("agent", "legacy", "reference", "visible")}
    coverage = Counter()
    first = Counter()
    outcomes = Counter()
    review_paths = {}
    assembly = Counter()
    outcomes_by_grade = Counter()
    public = []
    sent = []
    for b, marks, ref in zip(cache, rows, refs, strict=True):
        a = b["agent"]
        stage, = a["row"]["stages"]
        outcomes[stage["outcome"]] += 1
        outcomes_by_grade[stage["outcome"] + "_" + str(marks["agent"])] += 1
        assembly[f'{marks["gate"]}_to_{marks["agent"]}'] += 1
        if not a["sent"]:
            path = "not_sent"
        elif not stage["checks"]:
            path = "no_coverage_after_review"
        elif any(c["rejection"] == "citation_mismatch" for c in stage["checks"]):
            path = "citation_mismatch"
        elif all(c["accepted"] for c in stage["checks"]):
            path = "accepted"
        else:
            path = "other_withheld"
        bucket = review_paths.setdefault(path, Counter())
        bucket["n"] += 1
        bucket["degraded"] += stage["degraded"]
        bucket["parsed_review"] += any(e.get("parsed") == "review" for e in stage["actions"])
        bucket["draft_full"] += marks["draft"] == 2
        bucket["lost_full"] += marks["draft"] == 2 and marks["gate"] != 2
        bucket["gained_full"] += marks["draft"] != 2 and marks["gate"] == 2
        bucket["final_full"] += marks["agent"] == 2
        selected = reference_rows(ref["ids"], docs)
        visible = a["packet"]["facts"]
        if b["reference"].get("reused") and (selected != visible or
                b["reference"]["answers"] != b["visible"]["answers"]):
            raise ValueError("直接回答复用无效")
        for name, group in records.items():
            row = a["row"] if name == "agent" else b[name]
            if not row.get("reused"):
                group.append(dict(row, score=marks[name]))
        if a["sent"]:
            sent.append(marks)
        elif a["draft"] != a["gate"] or a["draft"] != a["row"]["answers"][0]:
            raise ValueError("未送审的草稿口径不一致")
        needed = {evidence_key(r) for r in selected}
        view = {evidence_key(r) for r in visible}
        actual = next((v["keys"] for v in reversed(stage["views"]) if v["purpose"] == "decide"), [])
        if view != set(actual):
            raise ValueError("可见证据投影不一致")
        if not needed:
            continue
        public.append(marks)
        retrieved = {}
        for name, s in (("legacy", b["legacy"]["stages"][0]), ("agent", stage)):
            retrieved[name] = {h for query in s["searches"] for h in query["hits"]}
            coverage[name + "_searched"] += int(bool(s["searches"]))
            coverage[name + "_retrieved_all"] += int(needed <= retrieved[name])
        used = {h for c in stage["checks"] for h in c["used"]}
        accepted = {h for c in stage["checks"] if c["accepted"] for h in c["used"]}
        coverage["agent_visible_all"] += int(needed <= view)
        coverage["agent_accepted_use_all"] += int(needed <= accepted)
        coverage["agent_including_fallback_use_all"] += int(needed <= used)
        if marks["agent"] == 2:
            reason = "complete"
        elif not stage["searches"]:
            reason = "no_search"
        elif not needed <= retrieved["agent"]:
            reason = "not_retrieved"
        elif not needed <= view:
            reason = "not_visible"
        elif not a["sent"]:
            reason = "no_draft"
        elif marks["draft"] != 2:
            reason = "visible_but_draft_incomplete"
        elif marks["gate"] != 2:
            reason = "review_loss"
        else:
            reason = "assembly_loss"
        first[reason] += 1
    failed = [read(p) for p in root.glob("*/failure-*.json")]
    billed = [r for arm in records.values() for r in arm]
    return dict(manifest=manifest, grades_digest=fingerprint(grades),
                distinct=sum(len(b["variants"]) for b in blind), all_cases=compare(rows),
                policy_required=compare(public), no_required_policy=compare([
                    r for r, ref in zip(rows, refs, strict=True) if not ref["ids"]]),
                sent_to_review=compare(sent), outcomes=outcomes, policy_coverage=coverage,
                outcomes_by_grade=outcomes_by_grade, review_paths=review_paths,
                assembly_transitions=assembly,
                first_observable_public_gap=first,
                empty_gate=sum(not b["agent"]["gate"] for b in cache),
                observed={k: summary(v) for k, v in records.items() if v},
                stages=stage_summary(records["agent"]), legacy_stages=stage_summary(records["legacy"]),
                reference_reused=len(rows)-len(records["reference"]), successful_usage=total(billed),
                failed_attempts=Counter(f["error"] for f in failed), extra_usage=total(failed),
                total_usage=total(billed+failed))


if __name__ == "__main__":
    result = report()
    save(Path("reports/stage-paired-5.json"), result)
    for k in ("all_cases", "policy_coverage", "first_observable_public_gap", "total_usage"):
        print(k, json.dumps(result[k], ensure_ascii=False))
