"""同一批 DeepSeek 输出跨版本回放。只保留枚举分类和计数，不保存对话。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path

from harness.knowledge import Knowledge
from harness.model import DeepSeek, use_project_key
from harness.state import ClassificationInput
from . import csds, online_replay as replay
from .online_validation import prepare, protocol
from .routing_delta import compare, evaluate


def capture_window(text, model, kb):
    t = replay.turn(text)
    try:
        choice = model.classify(ClassificationInput(text, (), False, t.model_context))
        error = None
    except Exception as exc:
        if model.unavailable:
            raise SystemExit("模型授权不可用") from None
        choice, error = None, type(exc).__name__
    return dict(choice=choice.model_dump(mode="json") if choice else None, error=error,
                meter=replay.meter(t.trace.events), before=evaluate(text, choice, kb))


def capture(inputs, folder, model, workers, metadata):
    folder.mkdir(exist_ok=True, parents=True)
    manifest = folder / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != metadata:
        raise SystemExit("已有不同版本的基线，请指定新的 --folder")
    csds.atomic_write(manifest, json.dumps(metadata).encode())
    kb = Knowledge()

    def run(i, chunks):
        path = folder / f"{i}.json"
        if path.exists():
            return
        rows = []
        for text in chunks:
            if model.unavailable:
                raise SystemExit("模型授权不可用")
            rows.append(capture_window(text, model, kb))
        csds.atomic_write(path, json.dumps(rows, ensure_ascii=False).encode())

    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(run, i, chunks) for i, chunks in enumerate(inputs)]
        for n, task in enumerate(as_completed(tasks), 1):
            task.result()
            if n % 50 == 0 or n == len(tasks):
                print(f"已保存 {n}/{len(tasks)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-live", action="store_true", help="付费采集基线，默认仅回放")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--folder", type=Path, default=Path(".harness/paired-routing"))
    parser.add_argument("--output", type=Path, default=Path(".harness/routing-delta.json"))
    args = parser.parse_args()
    samples = prepare(csds.verified(csds.ROOT, "val"))
    inputs, targets = zip(*samples)
    fingerprint = sha256(json.dumps(inputs).encode()).hexdigest()
    if args.capture_live:
        if args.project_key or not os.getenv("DEEPSEEK_API_KEY"):
            use_project_key()
        meta = dict(inputs=fingerprint, protocol=protocol(), model=os.getenv("HARNESS_MODEL", "deepseek-flash"))
        print("基线版本", meta["protocol"], flush=True)
        model = DeepSeek()
        try:
            capture(inputs, args.folder, model, args.workers, meta)
        finally:
            model.client.close()
        return
    manifest = json.loads((args.folder / "manifest.json").read_text(encoding="utf8"))
    if manifest["inputs"] != fingerprint:
        raise SystemExit("回放的输入窗口与基线不一致")
    rows = [json.loads((args.folder / f"{i}.json").read_text(encoding="utf8")) for i in range(len(inputs))]
    report = compare(inputs, targets, rows, Knowledge())
    report.update(model=manifest["model"], before=manifest["protocol"], after=protocol())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csds.atomic_write(args.output, (json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    print(json.dumps(report["routing"], ensure_ascii=False))


if __name__ == "__main__":
    main()
