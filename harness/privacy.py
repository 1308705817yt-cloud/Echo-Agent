import re


def redact(text, *, limit=500):
    text = re.sub(r"(?<!\d)1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)", "[已隐藏]", text)
    text = re.sub(r"(?i)(sk-[\w-]+|[\w.+-]+@[\w.-]+|\d{6,}|(?:密码|验证码|密钥)\s*[:：]?\s*\S+)", "[已隐藏]", text)
    return text[:limit]
