"""阶段实验的限量资料、草稿投影及历史缓存读取。"""
import json
from pathlib import Path

from harness.privacy import redact
from .answer_trial import save

ROOT = Path(".harness/stage-4")
ARMS = ("legacy", "reference", "visible", "draft", "gate", "agent")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def reference_rows(ids, docs):
    if len(ids) > 6 or len(set(ids)) != len(ids):
        raise ValueError("片段超限")
    rows = []
    for i in ids:
        if type(i) is not int or not 0 <= i < len(docs):
            raise ValueError("无效片段")
        d = docs[i]
        rows.append(dict(id=len(rows), source=redact(d.metadata["source"], limit=80),
                         text=redact(d.page_content, limit=400)))
    return rows


def bundle(root, i):
    return {name: read(root / str(i) / (name+".json")) for name in ("agent", "legacy", "reference", "visible")}


def answers(b):
    a = b["agent"]
    return {**{n: b[n]["answers"][0] for n in ("legacy", "reference", "visible")},
            "draft": a["draft"], "gate": a["gate"], "agent": a["row"]["answers"][0]}
