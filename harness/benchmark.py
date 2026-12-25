"""本地复现报告。默认只运行离线规则，不覆盖仓库中的已发布实验。"""
import argparse
import json
import os
import sys
from pathlib import Path

from .embeddings import BGE, REVISION
from .evaluate import evaluate
from .field_eval import run, PROBES, BOUNDARIES, SCOPE
from .knowledge import Knowledge
from .model import DEFAULT_VERSION, DeepSeek, use_project_key
from .simulation import compare


def benchmark(kb=None, model=None):
    report = {
        "environment": {"python": sys.version.split()[0],
                        "model": os.getenv("HARNESS_MODEL", "deepseek-flash") if model else None,
                        "embedding": REVISION if kb else None},
        "rosters": [compare(7, n) for n in (2, 3, 4)],
        "results": {},
    }
    groups = [("rules", None, None)]
    if kb:
        groups.append(("rules_bge", None, kb))
    if model:
        groups.append(("deepseek_bge" if kb else "deepseek", model, kb))
    for name, backend, index in groups:
        regression = evaluate(DEFAULT_VERSION, backend, kb=index)
        field = run(backend, index)
        probes = run(backend, index, cases=PROBES)
        boundaries = run(backend, index, cases=BOUNDARIES)
        report["results"][name] = {"boundaries": boundaries, "scope": run(backend, index, cases=SCOPE),
                                   "regression": regression, "field": field, "probes": probes}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bge", action="store_true")
    parser.add_argument("--live", action="store_true", help="付费评估全部合成对话")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(".harness/latest.json"))
    args = parser.parse_args()
    if args.project_key:
        if not args.live:
            parser.error("--project-key 需要 --live")
        use_project_key()
    if args.output.exists() and args.output.resolve() != Path(".harness/latest.json").resolve():
        parser.error("请指定新的文件名，避免覆盖现有报告")
    report = benchmark(Knowledge(embed=BGE()) if args.bge else None,
                       DeepSeek() if args.live else None)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(args.output)
    failed = False
    for name, data in report["results"].items():
        reg, field, probes = data["regression"], data["field"], data["probes"]
        oral = reg["paraphrases"]
        print(name, "业务回归", reg["passed"], "口语", oral["correct"], "/", oral["size"],
              "多场景", field["correct"], "/", field["turns"], "新题复测", probes["correct"], "/", probes["turns"])
        boundaries = data["boundaries"]
        print(name, "授权与复合问题", boundaries["correct"], "/", boundaries["turns"])
        print(name, "商品与追问", data["scope"]["correct"], "/", data["scope"]["turns"])
        failed |= data["scope"]["correct"] != data["scope"]["turns"]
        failed |= boundaries["correct"] != boundaries["turns"]
        failed |= not reg["passed"] or bool(field["degraded"] or probes["degraded"])
        if name == "rules":
            # 固定离线基线，单独避免口语和多轮能力悄悄退步。
            failed |= oral["correct"] < 10 or field["correct"] < 22 or probes["correct"] < 16
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
