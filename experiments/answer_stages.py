"""在线咨询分阶段诊断。只保存限量片段指纹、字段名和计数，不将诊断返回给模型。"""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from harness.privacy import evidence_key


def capture_stages(result, calls):
    events = result["inference"]
    views, actions, costs = [], [], []
    searches = []
    for call in calls:
        if call["tool"] != "search_policy":
            continue
        hits = [evidence_key(h) for h in (call.get("result") or [])[:3]]
        searches.append(dict(hits=hits, failed=bool(call.get("error"))))
    final = None
    for event in events:
        if event.get("request"):
            costs.append(dict(stage=event["stage"], tokens=event.get("charged_tokens", 0),
                              measured="input_tokens" in event, ms=event.get("ms", 0)))
        if event["stage"] == "answer":
            final = dict(cited=[views[-1]["keys"][i] for i in event["use"]], gaps=event["gaps"])
        if event["stage"] in ("model_action", "lookup_executed", "lookup_plan"):
            actions.append({k: event[k] for k in ("stage", "purpose", "requested", "fields", "parsed",
                                                 "has_preamble", "tools", "errors", "needs",
                                                 "pinned", "searches", "records") if k in event})
        if event["stage"] == "evidence_view":
            views.append(dict(purpose=event["purpose"], keys=event["keys"]))
    return dict(views=views, searches=searches, final=final, costs=costs, actions=actions,
                retries=sum(e["stage"] == "replan" for e in events), route=result["route"],
                outcome=result["outcome"], degraded=result["degraded"])


def stage_summary(rows):
    """机械统计。没有独立标注时不把空检索或复核器判定当作真实错误。"""
    counts, decisions, costs = Counter(), Counter(), defaultdict(Counter)
    for row in rows:
        for turn in row.get("stages", []):
            counts["turns"] += 1
            counts["degraded"] += int(turn["degraded"])
            counts["with_search"] += bool(turn["searches"])
            counts["queries"] += len(turn["searches"])
            counts["empty_queries"] += sum(not s["failed"] and not s["hits"] for s in turn["searches"])
            counts["failed_queries"] += sum(s["failed"] for s in turn["searches"])
            counts["replans"] += turn["retries"]
            if turn.get("final") is not None:
                counts["direct_answers"] += 1
                counts["reported_gaps"] += turn["final"]["gaps"]
                counts["cited_facts"] += len(turn["final"]["cited"])
            for action in turn.get("actions", []):
                if action["stage"] == "lookup_plan":
                    counts["lookup_plans"] += 1
                    counts["with_need"] += bool(action["needs"])
                    counts["with_pins"] += bool(action["pinned"])
                elif action["stage"] == "lookup_executed":
                    counts["lookup_batches"] += 1
                    counts["lookup_tools"] += len(action["tools"])
                    counts["lookup_errors"] += action["errors"]
                else:
                    counts["action_" + action["parsed"]] += 1
                    if action["purpose"] == "semantic_review" and action["parsed"] == "lookup":
                        counts["review_lookups"] += 1
            # 已退役的草稿和复核阶段只存在于历史缓存。
            if "checks" in turn:
                counts["with_audit"] += bool(turn["checks"])
                counts["drafts"] += len(turn["drafts"])
            for c in turn.get("checks", []):
                decisions[c["verdict"]] += 1
                if c.get("rejection"):
                    counts["rejected_" + c["rejection"]] += 1
                counts["accepted_parts"] += c["accepted"]
                counts["withheld_parts"] += not c["accepted"]
            for call in turn["costs"]:
                costs[call["stage"]].update(requests=1, tokens=call["tokens"], measured=int(call["measured"]))
    report = dict(counts=dict(counts), model_costs={k: dict(v) for k, v in costs.items()})
    if "with_audit" in counts:
        report["review_verdicts"] = dict(decisions)
    return report


def fingerprint(row):
    return sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def diagnose(rows, annotations):
    """按独立标注的每项必要公开证据，归入最早可观察的断点。标注仅用于离线分析。"""
    counts = Counter()
    seen = set()
    for mark in annotations:
        name, turn, goal = mark["case"], mark["turn"], mark["goal"]
        key = name, turn, goal
        if key in seen or type(turn) is not int or turn < 0 or type(goal) is not int or goal < 0:
            raise ValueError("标注重复或索引无效")
        seen.add(key)
        row = rows[name]
        if mark["digest"] != fingerprint(row) or type(mark["complete"]) is not bool:
            raise ValueError("标注未绑定当前缓存或缺少人工判断")
        stage = row["stages"][turn]
        needed = set(mark["required"])
        if not all(isinstance(k, str) and k.startswith("public:") for k in needed):
            raise ValueError("仅标注必要的公开片段")
        hits = {h for s in stage["searches"] for h in s["hits"]}
        view = next((v["keys"] for v in reversed(stage["views"]) if v["purpose"] == "decide"), [])
        if mark["complete"]:
            reason = "complete"
        elif stage["degraded"]:
            reason = "degraded"
        elif not needed:
            reason = "no_public_target"
        elif not stage["searches"]:
            reason = "no_search"
        elif not needed <= hits:
            reason = "not_retrieved"
        elif not needed <= set(view):
            reason = "not_visible"
        elif "final" in stage:
            if stage["final"] is None:
                reason = "no_answer"
            else:
                reason = "incomplete_after_answer" if needed <= set(stage["final"]["cited"]) else "not_cited"
        else:
            reason = historical_loss(stage, goal, needed)
        counts[reason] += 1
    return dict(counts)


def historical_loss(stage, goal, needed):
    draft = next((d for d in stage["drafts"] if d["goal"] == goal), None)
    check = next((c for c in stage["checks"] if c["goal"] == goal), None)
    if not draft:
        return "no_draft"
    audited = draft.get("binding") == "audit"
    if not audited and not needed <= set(draft["cited"]):
        return "not_cited"
    if not check or not check["accepted"]:
        return "withheld"
    if audited and not needed <= set(check["used"]):
        return "not_bound"
    return "incomplete_after_accept"


def main():
    import argparse
    from pathlib import Path

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="单个批次的 before 或 after 缓存目录")
    cli.add_argument("--annotations", type=Path, help="本地逐项公开证据和完成度标注 JSON 数组")
    cli.add_argument("--digests", action="store_true", help="列出本地逐题缓存指纹，便于绑定标注")
    args = cli.parse_args()
    rows = {p.stem: json.loads(p.read_text(encoding="utf8"))
            for p in args.folder.glob("*.json") if p.stem.isdigit()}
    if not rows or not all(row.get("stages") for row in rows.values()):
        cli.error("缓存为空或旧版本未记录分阶段信息")
    report = stage_summary(rows.values())
    if args.digests:
        report["digests"] = {k: fingerprint(v) for k, v in rows.items()}
    if args.annotations:
        report["annotated"] = diagnose(rows, json.loads(args.annotations.read_text(encoding="utf8")))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
