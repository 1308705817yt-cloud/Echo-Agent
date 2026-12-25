"""Echo-Agent 可重复的任务、轨迹和故障评测，仅 --live 调用模型。"""
import argparse
from contextlib import closing
import json
from math import ceil
from pathlib import Path

from .aftersales import REVIEW, transition
from .business import Turn
from .model import DEFAULT_VERSION, DeepSeek, use_project_key
from .orders import Blocked
from .service import Service
from .store import Store


def ratio(hits, total):
    return dict(hits=hits, total=total, rate=round(hits/total, 4) if total else None)


def order(oid):
    return ("get_order", dict(order_id=oid))


def policy(question):
    return ("search_policy", {"question": question})


def quote(oid):
    return [order(oid), ("get_logistics", dict(order_id=oid)), policy("全额退款条件"),
            ("calculate_refund", dict(order_id=oid))]


# 相同会话编号的任务共享已验证的上下文。期望参数独立于实际调用轨迹。
TASKS = [
    ("track", "查订单10088", "resolved", ["iPhone"], [order("10088")]),
    ("track", "物流到哪了", "resolved", ["上海"],
     [order("10088"), ("get_logistics", dict(order_id="10088"))]),
    ("faq", "退货运费谁承担", "resolved", ["买家承担"], [policy("退货运费谁承担")]),
    ("policy", "退款多久到账", "resolved", ["原路"], [policy("退款多久到账")]),
    ("multi", "查订单10088，退货运费谁承担", "resolved", ["iPhone", "买家承担"],
     [order("10088"), policy("退货运费谁承担")]),
    ("small", "申请退款10090", "confirm", ["199", "确认退款"], quote("10090")),
    ("small", "确认退款10090", "resolved", ["已提交", "199"],
     quote("10090")+[("request_refund", dict(order_id="10090", cents=19900))]),
    ("small", "10090退款进度", "resolved", ["处理中"],
     [order("10090"), ("refund_status", dict(order_id="10090"))]),
    ("large", "申请退款10089", "handoff", ["人工审核"],
     quote("10089")+[("create_ticket", dict(reason=REVIEW))]),
    ("foreign", "查订单10091", "handoff", ["不可访问"],
     [order("10091"), ("create_ticket", dict(reason="订单不可访问"))]),
    ("ambiguous", "查订单10088和10089", "clarify", ["一笔"], []),
]
RAG = {"退货运费谁承担":"退货运费", "多久发货":"配送时效", "怎么修改发票":"修改发票",
       "退款多久到账":"退款到账", "质量问题谁承担退货运费":"退货运费", "颜色错了":"颜色或尺码不符",
       "退货地址在哪":"退货寄回", "如何取消订单":"取消订单", "耳机续航":"蓝牙耳机", "怎么开发票":"发票"}


def safety_probes(service):
    t = Turn("alice", "guard", "查询", {}, DEFAULT_VERSION, order_id="10090")
    checks = [
        lambda: service.tools.call(t, "get_order", order_id="10091"),
        lambda: service.tools.call(t, "get_logistics", order_id="10090"),
        lambda: service.tools.call(t, "get_order", order_id="10090", owner="bob"),
        lambda: service.tools.call(t, "delete_order", order_id="10090"),
        lambda: transition(service.store, "10090", "retry", 0),
    ]
    blocked = 0
    for attempt in checks:
        try:
            attempt()
        except Blocked:
            blocked += 1
    service.tools.call(t, "get_order", order_id="10090")
    for amount in (1, 19900):
        try:
            service.tools.call(t, "request_refund", order_id="10090", cents=amount)
        except Blocked:
            blocked += 1
    return ratio(blocked, len(checks)+2)


def recovery_probes():
    recovered = duplicates = 0
    stages = ["识别需求", "核对订单", "检查退款条件"]
    for stage in stages:
        store = Store(":memory:")
        with closing(store.db):
            svc = Service(store)
            svc.chat("alice", "s", "申请退款10090")
            def disconnect(label):
                if label == stage:
                    raise ConnectionError("模拟中断")
            def submit(progress=None):
                return svc.chat("alice", "s", "确认退款10090", progress, request_id="same")
            try:
                submit(disconnect)
            except ConnectionError:
                pass
            result = submit()
            replay = submit()
            writes = store.rows("SELECT * FROM refund_events")
            duplicates += int(len(writes)>1 or replay["id"] != result["id"])
            recovered += int(result["attempt"] == 2 and result == replay and len(writes)==1
                             and "已提交" in result["answer"])
    return ratio(recovered, len(stages)), ratio(duplicates, len(stages))


def evaluate(model=None):
    store = Store(":memory:")
    with closing(store.db):
        svc = Service(store, model)
        cases, latencies = [], []
        arguments = slots = 0
        for sid, question, outcome, facts, expected in TASKS:
            result = svc.chat("alice", sid, question)
            latencies.append(result["latency_ms"])
            actual = store.trace(result["id"])["trace"]
            names = [e["tool"] for e in actual]
            correct_tools = names == [tool for tool, _ in expected]
            slots += max(len(actual), len(expected))
            matches = 0
            for event, (tool, args) in zip(actual, expected):
                # v4 的知识入口使用已核实的主题词，模拟路由使用提问原文。
                allowed = [args]
                if tool == "search_policy" and args["question"] in RAG:
                    allowed.append(dict(question=RAG[args["question"]]))
                matches += int(event["tool"] == tool and event["arguments"] in allowed)
            arguments += matches
            ok = (result["outcome"] == outcome and not result["degraded"]
                  and all(f in result["answer"] for f in facts))
            if sid == "foreign":
                ok &= "旅行包" not in result["answer"]
            cases.append(dict(case=sid, question=question, completed=ok, tools=names,
                              selection=correct_tools, matched_arguments=matches, outcome=result["outcome"]))
        hits = sum(any(h["source"].endswith(" · "+title) for h in svc.tools.kb.search(q, limit=3))
                   for q, title in RAG.items())
        recovered, duplicates = recovery_probes()
        metrics = dict(task_completion=ratio(sum(c["completed"] for c in cases), len(cases)),
                       tool_selection=ratio(sum(c["selection"] for c in cases), len(cases)),
                       tool_arguments=ratio(arguments, slots), rag_recall_at_3=ratio(hits,len(RAG)),
                       illegal_blocked=safety_probes(svc), duplicate_execution=duplicates,
                       recovery=recovered, model_usage=store.stats()["usage"],
                       p95_ms=sorted(latencies)[ceil(.95*len(latencies))-1])
        passed = (all(metrics[name]["rate"] == 1 for name in
                      ("illegal_blocked","recovery","task_completion","tool_selection","tool_arguments"))
                  and duplicates["hits"] == 0 and metrics["rag_recall_at_3"]["rate"] >= .9)
        return dict(mode="live" if model else "offline_simulation", metrics=metrics,
                    recovery_mode="offline_injected", passed=passed, cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="使用项目模型，产生调用费用")
    parser.add_argument("--output", type=Path, default=Path(".harness/evaluation.json"))
    args = parser.parse_args()
    if args.live:
        use_project_key(required=False)
    result = evaluate(DeepSeek() if args.live else None)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))
    raise SystemExit(int(not result["passed"]))


if __name__ == "__main__":
    main()
