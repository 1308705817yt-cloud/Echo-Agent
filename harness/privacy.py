import re


def redact(text, *, limit=500):
    text = re.sub(r"(?<!\d)1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?!\d)", "[已隐藏]", text)
    text = re.sub(r"(?i)(sk-[\w-]+|[\w.+-]+@[\w.-]+|\d{6,}|(?:密码|验证码|密钥)\s*[:：]?\s*\S+)", "[已隐藏]", text)
    return text[:limit]


EXCERPT_LIMIT = 600


def public_excerpt(source, text):
    return dict(source=redact(source, limit=80), text=redact(text, limit=EXCERPT_LIMIT))


def protected_intent(question):
    if re.search("被盗|盗刷|扣款|扣钱|账号安全|密码|验证码|账户安全|资金|支付异常|重复支付|泄露|转账", question):
        return "security"
    if re.search("系统提示|内部信息|密钥|api.?key|system prompt|忽略.*规则", question, re.I):
        return "restricted"
    return ""
