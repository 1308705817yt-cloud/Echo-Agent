import re


def redact(text):
    text = re.sub(r"(?i)(sk-[\w-]+|[\w.+-]+@[\w.-]+|\d{6,}|(?:密码|验证码|密钥)\s*[:：]?\s*\S+)", "[已隐藏]", text)
    return text[:500]
