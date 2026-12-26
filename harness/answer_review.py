"""只读输出边界和诊断指纹。证据相关性和回答内容由模型判断。"""
from hashlib import sha256
import re

from .privacy import redact


RECEIPT = re.compile(r"(?:已(?:经)?(?:为您|帮您|成功)?(?:提交|办理|发起|创建|撤销|取消|批准|完成|退款|转接)|"
                     r"(?:退款|撤销|转接|申请|下单)(?:已)?成功)")


def validate_answer(answer, rows, oid, question):
    if RECEIPT.search(answer.text) or redact(answer.text, limit=1800) != answer.text:
        return "只读答复不能宣称完成操作或包含敏感编号。"
    if any(i < 0 or i >= len(rows) or not rows[i]["text"] for i in answer.sources):
        return "引用超出当前可见范围，请按当前 facts 的编号引用或直接答复。"
    # 防止生成工具和用户都没提供的数字。复述问题中的数值无需额外检索。
    candidates = answer.sources or range(len(rows))
    proof = "\n".join([question, *(rows[i]["text"] for i in candidates)])
    numbers = set(re.findall(r"\d+(?:\.\d+)?", proof)) | {oid}
    prose = re.sub(r"(?m)^\s*\d+[.、)](?!\d)", "", answer.text)
    if set(re.findall(r"\d+(?:\.\d+)?", prose)) - numbers:
        return "数字缺少依据，请核实或省略未确认的数字。"
    return ""


def evidence_key(row):
    """位置 id 只在一个包内有效。公开片段跨步骤按投影指纹追踪，私有记录只记字段类别。"""
    if "source" not in row:
        return "record:" + row["topic"]
    content = redact(row["source"], limit=80) + "\0" + redact(row["text"], limit=400)
    return "public:" + sha256(content.encode()).hexdigest()[:20]
