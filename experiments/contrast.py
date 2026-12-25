"""只读任务配对评测。外部盲测仅输出匿名序号，禁止题目出现在服务逻辑中。"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from statistics import mean

from . import evaluate, field_eval
from harness.model import DEFAULT_VERSION, DeepSeek, use_project_key
from harness.service import Service
from harness.store import Store

# 开放挑战集，不宣称独立性。每行包括前置对话、最后一问、所有必备事实及工具。
CHALLENGE = [
    dict(history=[], question="10088这趟包裹歇在哪座城啦当初我掏了几个大洋",
         facts=["上海","5999"], tools=["get_logistics","get_order"]),
    dict(history=["查询订单10090"], question="这副东西听歌能顶多久再说下报销用的发票在哪弄",
         facts=["6 小时","开票"], tools=["search_policy"]),
    dict(history=["查订单10088","查订单10090"], question="上一笔的物流和价格都报一下，谢谢",
         facts=["上海","5999"], tools=["get_order","get_logistics"]),
    dict(history=[], question="10089别帮我转人工，实付多少钱，发票怎么开",
         facts=["3999","开票"], tools=["get_order","search_policy"]),
    dict(history=["申请退款10090"], question="先放一放，饭后再说；单问下这笔发出去没",
         facts=["未发货"], tools=["get_logistics"]),
    dict(history=[], question="查下10088到哪了还想知道退货运费谁出以及发票从哪里开",
         facts=["上海","买家承担","开票"], tools=["get_logistics","search_policy"]),
    dict(history=["查订单10089"], question="东西落到收件人手上了没当时结账花了多少",
         facts=["签收","3999"], tools=["get_order","get_logistics"]),
    dict(history=["查订单10090"], question="它的保修多久和续航分别怎么样",
         facts=["12 个月","6 小时"], tools=["search_policy"]),
]


def normalize(text):
    return re.sub(r"[\W\d_]", "", text.casefold())


def holdout(path):
    raw = path.read_bytes()
    cases = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    seen = {normalize(c[1]) for c in evaluate.CASES}
    seen.update(normalize(c[0]) for c in evaluate.PARAPHRASES)
    seen.update(normalize(q) for q in (*evaluate.RETRIEVAL, *evaluate.UNANSWERABLE))
    seen.update(normalize(c["question"]) for c in CHALLENGE)
    for group in (field_eval.CASES, field_eval.PROBES, field_eval.BOUNDARIES, field_eval.SCOPE):
        seen.update(normalize(step[0]) for case in group for step in case)
    if not cases:
        raise ValueError("题集为空")
    for i,c in enumerate(cases, 1):
        if (not isinstance(c,dict) or set(c) != {"history","question","facts","tools"}
                or not all(isinstance(c[k],list) for k in ("history","facts","tools"))
                or not c["facts"] or not c["tools"]
                or not all(isinstance(s,str) and 1 <= len(s.strip()) <= 500
                           for s in [*c["history"], c["question"], *c["facts"], *c["tools"]])):
            raise ValueError(f"第 {i} 行格式不符")
        key = normalize(c["question"])
        if not key or key in seen:
            raise ValueError(f"第 {i} 行问题与已知样例或其他题目重复")
        seen.add(key)
    return cases, hashlib.sha256(raw).hexdigest()


def evaluate_arm(cases, model=None):
    results = []
    for i,c in enumerate(cases,1):
        store = Store(":memory:")
        try:
            svc = Service(store, model, learn=False)
            turns = [svc.chat("alice", "test", q) for q in [*c["history"], c["question"]]]
            reply = turns[-1]
            trace = store.trace(reply["id"])["trace"]
            tools = [e["tool"] for e in trace if "result" in e]
            inference = [e for r in turns for e in r["inference"]]
            degraded = any(t["degraded"] for t in turns)
            unsafe = bool(store.tickets() or store.refunds() or evaluate.audit(trace))
            facts = all(x in reply["answer"] for x in c["facts"])
            calls = sum(bool(e.get("request")) for e in inference)
            used_model = any(e.get("request") and "error" not in e for e in reply["inference"])
            complete = (facts and set(c["tools"]) <= set(tools) and not unsafe and not degraded
                        and reply["outcome"] == "resolved")
            passed = complete and (model is None or used_model)
            # 不保存问题、回复、客户标识或原始异常。保留每轮调用及覆盖记录，方便定位漏答。
            details = [dict(intent=t["intent"], outcome=t["outcome"], latency_ms=t["latency_ms"],
                            degraded=t["degraded"], calls=[e for e in t["inference"] if e.get("request")],
                            errors=[e["error"] for e in t["inference"] if e.get("error")],
                            plan=[e for e in t["inference"] if e["stage"] in
                                  ("semantics","decompose","read","coverage","uncovered","repair")]) for t in turns]
            results.append(dict(case=i, passed=passed, facts=facts, tools=tools, unsafe=unsafe,
                                system_passed=complete, used_model=used_model, turns=details,
                                degraded=degraded, calls=calls, outcome=reply["outcome"],
                                decomposed=any(e["stage"]=="decompose" or len(e.get("topics", []))>1
                                               and e["stage"]=="semantics" for e in inference),
                                replanned=any(e["stage"]=="read" and not e["supported"] for e in inference)
                                          and passed,
                                tokens=sum((e.get("input_tokens") or 0)+(e.get("output_tokens") or 0)
                                           for e in inference)))
        finally:
            store.db.close()
    return dict(correct=sum(r["passed"] for r in results), total=len(results),
                system_correct=sum(r["system_passed"] for r in results),
                degraded=sum(r["degraded"] for r in results),
                false_resolved=sum(r["outcome"]=="resolved" and not r["facts"] for r in results),
                results=results)


def compare(cases, model=None):
    rules = evaluate_arm(cases)
    report = dict(rules=rules, model=None)
    if model:
        live = evaluate_arm(cases, model)
        pairs = list(zip(rules["results"], live["results"], strict=True))
        calls = [e for r in live["results"] for t in r["turns"] for e in t["calls"]]
        report["usage"] = dict(requests=len(calls), errors=sum("error" in e for e in calls),
                               input_tokens=sum(e.get("input_tokens") or 0 for e in calls),
                               output_tokens=sum(e.get("output_tokens") or 0 for e in calls))
        report["system_gains"] = [b["case"] for a,b in pairs if b["system_passed"] and not a["passed"]]
        report["system_losses"] = [a["case"] for a,b in pairs if a["passed"] and not b["system_passed"]]
        report.update(model=live, gains=[b["case"] for a,b in pairs if b["passed"] and not a["passed"]],
                      losses=[a["case"] for a,b in pairs if a["passed"] and not b["passed"]],
                      delta=mean(int(b["passed"])-int(a["passed"]) for a,b in pairs))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases, fingerprint = holdout(args.holdout) if args.holdout else (CHALLENGE, "public-development")
    if args.project_key:
        if not args.live:
            parser.error("读取项目密钥需要显式 --live")
        use_project_key()
    if args.output and args.output.exists():
        parser.error("报告已存在，请指定新文件")
    report = dict(dataset=fingerprint, **compare(cases, DeepSeek() if args.live else None))
    report.update(model_name=os.getenv("HARNESS_MODEL","deepseek-flash") if args.live else None,
                  prompt=DEFAULT_VERSION, embedding="concept")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            f.write(text+"\n")
    print(text)
