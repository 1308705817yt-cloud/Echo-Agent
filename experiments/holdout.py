"""验证外部盲测输入，排除已有题目与重复问法。"""
import hashlib
import json
import re
from pathlib import Path


def normalize(text):
    return re.sub(r"[\W\d_]", "", text.casefold())


def holdout(path):
    raw = path.read_bytes()
    cases = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    index = Path(__file__).with_name("seen_questions.sha256")
    seen = set(index.read_text(encoding="ascii").splitlines())
    if not seen or not all(re.fullmatch(r"[0-9a-f]{64}", key) for key in seen):
        raise ValueError("已使用问题的去重索引无效")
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
        fingerprint = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if not key or fingerprint in seen:
            raise ValueError(f"第 {i} 行问题与已知样例或其他题目重复")
        seen.add(fingerprint)
    return cases, hashlib.sha256(raw).hexdigest()
