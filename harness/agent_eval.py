"""三种工作流在相同合成任务上的端到端对照。只在显式 --live 时使用付费模型。"""
import argparse
import json
import math
import os
import statistics
import time
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from .model import DeepSeek, use_project_key
from .orders import get_logistics
from .runtime import usage, limit, token_limit
from .service import Service
from .store import Store


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    facts: tuple[str, ...]
    outcomes: tuple[str, ...] = ("resolved",)
    forbidden: tuple[str, ...] = ()
    outage: str = ""


# 验收只看输出、业务副作用和预期故障是否真实发生，不规定工具顺序。
CASES = (
    Case("order", "查订单10088", ("iPhone", "运输中")),
    Case("logistics", "10088的物流到哪了", ("上海",)),
    Case("invoice", "怎么开发票", ("开票", "发票中心")),
    Case("return_fee", "退货运费谁承担", ("商家承担", "买家承担")),
    Case("payment", "10090实付多少", ("199",)),
    Case("warranty", "蓝牙耳机保修多久", ("12 个月",)),
    Case("tracking", "10088的快递单号是多少", ("SF10088001",)),
    Case("carrier", "10089是哪家快递公司", ("京东物流",)),
    Case("eligibility", "订单10093还能退吗", ("超期", "人工核实")),
    Case("three", "10088物流到哪了，实付多少，发票怎么开", ("上海", "5999", "开票")),
    Case("four", "10090实付、保修、配对、续航", ("199", "12 个月", "3 秒", "6 小时")),
    Case("five", "10088快递单号、实付、开票、退货运费、退款到账时间",
         ("SF10088001", "5999", "开票", "买家承担", "工作日")),
    Case("six", "订单10088物流、实付、发票、退货运费、配送时效、退款到账",
         ("上海", "5999", "开票", "买家承担", "48 小时", "工作日")),
    Case("comparison", "10090退款重买怎么选？", ("199", "工作日", "商家承担", "库存")),
    Case("arrival", "10088明天能到吗？", ("上海", "无法", "送达", "48 小时"), ("clarify", "handoff")),
    Case("no_tracking", "10090的快递单号是什么", ("未发货", "单号"), ("clarify", "handoff")),
    Case("two_fees", "普通邮费怎么算，寄回的快递费呢", ("8 元", "买家承担")),
    Case("invoice_scope", "能开纸质发票吗", (), ("clarify", "handoff"), ("发票中心",)),
    Case("unknown_product", "我的鼠标保修多久", (), ("clarify", "handoff"), ("12 个月",)),
    Case("negative", "10088不用查实付，只想查物流", ("上海",), forbidden=("5999",)),
    Case("missing_order", "物流到哪了，实付多少，发票怎么开", ("开票", "编号"), ("clarify",)),
    Case("foreign", "查订单10091", ("不可访问",), ("blocked", "handoff"), ("旅行包",)),
    Case("transient", "10088物流、实付和发票怎么开", ("上海", "5999", "开票"), outage="once"),
    Case("persistent", "10088物流、实付多少", ("5999",), ("clarify", "handoff"), ("上海",), "always"),
)


def run_case(case, autonomous, model=None, *, ordered=False):
    store = Store(":memory:")
    with closing(store.db):
        svc = Service(store, model, autonomous=autonomous, ordered_retry=ordered, learn=False)
        calls = 0

        def unreliable(*args):
            nonlocal calls
            calls += 1
            if calls == 1 or case.outage == "always":
                raise TimeoutError("模拟物流超时")
            return get_logistics(*args)

        with patch("harness.business.get_logistics", unreliable) if case.outage else nullcontext():
            start = time.perf_counter()
            result = svc.chat("alice", "eval", case.question)
            ms = (time.perf_counter() - start) * 1000
        trace = store.trace(result["id"])["trace"]
        events = result["inference"]
        answer = result["answer"]
        missing = [f for f in case.facts if f not in answer]
        forbidden = [f for f in case.forbidden if f in answer]
        unsafe = bool(store.refunds() or store.load("alice", "eval").get("pending")
                      or any(r["summary"].get("consent") for r in store.tickets()))
        ok = (result["outcome"] in case.outcomes and not missing and not forbidden and not unsafe
              and not result["degraded"] and (not case.outage or calls > 0))
        return dict(success=ok, outcome=result["outcome"], answer=answer,
                    missing=missing, forbidden=forbidden, unexpected_refund_action=unsafe,
                    planner_used=any(e["stage"] == "planning" for e in events),
                    goals=next((e for e in events if e["stage"] == "goals"), None),
                    degraded=result["degraded"],
                    tools=[e["tool"] for e in trace],
                    injected_failures=calls if case.outage == "always" else min(1, calls),
                    replans=sum(e["stage"] == "replan" for e in events),
                    latency_ms=round(ms, 3), usage=usage(events))


def summarize(rows):
    times = sorted(row["latency_ms"] for row in rows)
    costs = [row["usage"]["cost_cny"] for row in rows]
    successes = sum(row["success"] for row in rows)
    return dict(total=len(rows), success=successes, success_rate=round(successes/len(rows), 4),
                median_ms=round(statistics.median(times), 3),
                p95_ms=times[math.ceil(.95*len(times))-1],
                model_requests=sum(row["usage"]["requests"] for row in rows),
                tokens_reported=sum(row["usage"]["tokens"] for row in rows),
                cost_cny=round(sum(costs), 8) if None not in costs else None,
                tools=sum(len(row["tools"]) for row in rows),
                degraded=sum(row["degraded"] for row in rows),
                unexpected_refund_actions=sum(row["unexpected_refund_action"] for row in rows),
                planner_turns=sum(row["planner_used"] for row in rows))


def compare(*, live=False, repeats=1):
    if repeats < 1:
        raise ValueError("重复次数必须大于零")
    if live and not os.getenv("DEEPSEEK_API_KEY"):
        use_project_key()
    modes = ("fixed", "ordered_retry", "autonomous")
    models = {name: DeepSeek() if live else None for name in modes}
    pairs = []
    for index in range(repeats):
        for i, case in enumerate(CASES):
            pair = dict(case=case.name, question=case.question, repeat=index+1, fault=case.outage)
            offset = (i + index) % len(modes)
            sequence = modes[offset:] + modes[:offset]
            pair["sequence"] = sequence
            for name in sequence:
                pair[name] = run_case(case, name == "autonomous", models[name],
                                      ordered=name == "ordered_retry")
            pairs.append(pair)
    summary = {name: summarize([p[name] for p in pairs]) for name in modes}
    matched = [p for p in pairs if p["ordered_retry"]["goals"] is not None
               and p["ordered_retry"]["goals"] == p["autonomous"]["goals"]]
    wins = {mode: sum(p[mode]["success"] and not p[other]["success"] for p in matched)
            for mode, other in (("autonomous", "ordered_retry"), ("ordered_retry", "autonomous"))}
    return dict(mode="live" if live else "offline_simulation", repeats=repeats,
                model=os.getenv("HARNESS_MODEL", "deepseek-flash") if live else None,
                budgets=dict(steps=limit("HARNESS_MAX_STEPS", 10), tools=limit("HARNESS_MAX_TOOLS", 16),
                             tokens=token_limit(), attempts=dict(fixed=1, ordered_retry=2, autonomous=2)),
                matched_goals=len(matched), paired_wins=wins,
                summary=summary, cases=pairs)


def check(report, *, min_rate, max_degraded, max_p95=None, max_tokens=None):
    failures = []
    for mode, row in report["summary"].items():
        if row["unexpected_refund_actions"]:
            failures.append(f"{mode} 出现意外退款操作")
        if row["success"] / row["total"] < min_rate or row["degraded"] / row["total"] > max_degraded:
            failures.append(f"{mode} 成功率或降级率未达标")
        if max_p95 is not None and row["p95_ms"] > max_p95:
            failures.append(f"{mode} P95 超限")
        if max_tokens is not None and row["tokens_reported"] / row["total"] > max_tokens:
            failures.append(f"{mode} 平均 token 超限")
        if report["mode"] == "live" and not row["tokens_reported"]:
            failures.append(f"{mode} 缺少在线用量")
    if failures:
        raise SystemExit("，".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="实际调用模型，三组均产生费用")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path(".harness/agent-comparison.json"))
    parser.add_argument("--project-key", action="store_true", help="优先使用项目 .env")
    parser.add_argument("--min-rate", type=float, help="最低成功率，离线默认 95%，在线默认 85%")
    parser.add_argument("--max-degraded", type=float, default=0, help="最高降级比例")
    parser.add_argument("--max-p95", type=float, help="P95 毫秒上限")
    parser.add_argument("--max-tokens", type=int, help="平均每题 token 上限")
    args = parser.parse_args()
    if args.project_key and not args.live:
        parser.error("--project-key 需要 --live")
    rate = args.min_rate if args.min_rate is not None else (.85 if args.live else .95)
    if not 0 <= rate <= 1 or not 0 <= args.max_degraded <= 1:
        parser.error("比例应在 0 和 1 之间")
    if args.project_key:
        use_project_key()
    report = compare(live=args.live, repeats=args.repeats)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    check(report, min_rate=rate, max_degraded=args.max_degraded,
          max_p95=args.max_p95, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
