from hashlib import sha256
import re


def redact(text, *, limit=500):
    text = re.sub(r"(?<!\d)1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)", "[已隐藏]", text)
    text = re.sub(r"(?i)(sk-[\w-]+|[\w.+-]+@[\w.-]+|\d{6,}|(?:密码|验证码|密钥)\s*[:：]?\s*\S+)", "[已隐藏]", text)
    return text[:limit]


def public_excerpt(source, text):
    return dict(source=redact(source, limit=80), text=redact(text, limit=400))


def evidence_key(row):
    """位置 id 只在一个包内有效。公开片段跨步骤按投影指纹追踪，私有记录只记字段类别。"""
    if "source" not in row:
        return "record:" + row["topic"]
    item = public_excerpt(row["source"], row["text"])
    content = item["source"] + "\0" + item["text"]
    return "public:" + sha256(content.encode()).hexdigest()[:20]
