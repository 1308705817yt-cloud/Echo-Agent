"""CSDS 验证集配对实验。默认只核对规模，--live 才会调用 DeepSeek。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path

from harness.knowledge import Knowledge
from harness.model import DeepSeek, use_project_key
from . import csds, online_replay
from .csds_eval import label, mapped_topics, questions


def prepare(rows):
    # 只在本地决定哪些会话可评分。传给推理函数的唯一数据集字段是清洗后的提问。
    samples = []
    for row in rows:
        targets = mapped_topics(map(label, row["QA"]))
        if targets:
            samples.append((list(online_replay.windows(questions(row))), targets))
    return samples


def protocol():
    root = Path(__file__).resolve().parents[1]
    paths = [Path(online_replay.__file__), *sorted((root / "knowledge").glob("*.md"))]
    digest = sha256(csds.protocol().encode())
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    for key in ("HARNESS_MODEL", "HARNESS_BACKUP_MODEL", "HARNESS_MAX_STEPS",
                "HARNESS_MAX_TOOLS", "HARNESS_TOKEN_BUDGET"):
        digest.update(f"{key}={os.getenv(key, '')}".encode())
    return digest.hexdigest()


def collect(inputs, cache, model, workers):
    """缓存只有枚举预测与计数。按固定输入顺序恢复，临时文件原子落盘。"""
    cache.mkdir(parents=True, exist_ok=True)
    kb = Knowledge()

    def replay(index, chunks):
        path = cache / f"{index}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf8"))
        records = []
        for chunk in chunks:
            if model.unavailable:
                raise SystemExit("模型授权不可用，已停止提交")
            item = online_replay.predict(chunk, model, kb)
            if model.unavailable:
                raise SystemExit("模型授权不可用，未缓存该会话")
            records.append(item)
        csds.atomic_write(path, json.dumps(records, ensure_ascii=False).encode())
        return records

    results = [None] * len(inputs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(replay, i, texts): i for i, texts in enumerate(inputs)}
        for n, job in enumerate(as_completed(jobs), 1):
            results[jobs[job]] = job.result()
            if n % 25 == 0 or n == len(jobs):
                print(f"已完成 {n}/{len(jobs)}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="对选定的验证会话发起付费请求")
    mode.add_argument("--cached", action="store_true", help="只从完整的本地回放记录生成汇总")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--limit", type=int, help="按原始顺序取前 N 段可评分会话")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--output", type=Path, default=Path(".harness/online-summary.json"))
    args = parser.parse_args()
    if args.project_key and not args.live:
        parser.error("--project-key 需要 --live")
    version = protocol()
    samples = prepare(csds.verified(csds.ROOT, "val"))
    if args.limit is not None and not 1 <= args.limit <= len(samples):
        parser.error("无效样本量")
    selected = samples[:args.limit]
    inputs, targets = zip(*selected)
    cache = Path(".harness/online-replay") / version
    print(f"验证集 {len(inputs)}/{len(samples)} 段可评分对话，合计 {sum(map(len, inputs))} 个窗口", flush=True)
    if args.live:
        if args.project_key or not os.getenv("DEEPSEEK_API_KEY"):
            use_project_key()
        model = DeepSeek()
        try:
            results = collect(inputs, cache, model, args.workers)
        finally:
            model.client.close()
    elif args.cached:
        results = [json.loads((cache / f"{i}.json").read_text(encoding="utf8")) for i in range(len(inputs))]
    else:
        return
    if protocol() != version:
        raise SystemExit("回放期间协议已变更")
    from .online_metrics import summarize
    report = summarize(targets, results)
    report.update(protocol=version, model=os.getenv("HARNESS_MODEL", "deepseek-flash"),
                  dataset="CSDS", split="val", available=len(samples), sessions=len(inputs),
                  source_sessions=csds.FILES["val"][0], sha256=csds.FILES["val"][2])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    csds.atomic_write(args.output, (json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    print(json.dumps(report["routing"], ensure_ascii=False))
    meters = [report["classification"], report["evidence"]["autonomous"]["extra_model"]]
    if not meters[0]["measured"] or any(m["measured"] < m["requests"] for m in meters):
        raise SystemExit("在线用量缺失，请复核汇总")
    if report["degraded_windows"]:
        raise SystemExit(f"有 {report['degraded_windows']} 个降级窗口，已保留在分母中，请复核汇总")


if __name__ == "__main__":
    main()
