"""只读诉求投影。分句角色不改变原始审计文本、身份核实或交易授权。"""
import re

from .consent import AMOUNT

POLITE = re.compile(r"(?:好的?|(?:非常|十分)?(?:谢谢|感谢|多谢)(?:你|您|啦)?|(?:辛苦|麻烦)(?:你|您)?了?|请问|您好?|你好呀?|拜托了?)+[呀啊哦哈啦！!~。]*")

NEGATION = ("不打算", "没打算", "无意", "不需要", "不想", "不必", "不要", "不用", "并非", "不是要",
            "不是想", "不是问", "无需", "先不", "暂不", "不退了", "没有要求")
HISTORY = ("之前", "上次", "昨天", "先前", "早先", "曾经", "原先", "刚才", "以前", "当时")
CONDITION = ("如果", "假如", "要是", "假设", "倘若", "前提", "除非", "只有", "没收到", "未收到",
             "没有收到", "未发货", "还没", "没有发货", "不小心", "没申请", "没有申请")
CORRECTION = ("而是", "但现在", "现在想", "我只想", "只想", "只问", "只要查", "只需要")
ASK = ("怎么", "多少", "多久", "哪里", "哪儿", "到哪", "能否", "是否", "吗", "几天", "为什么", "请查")
SEPARATORS = str.maketrans({c:"|" for c in "，,。；;？！?!、\n"})


def has(text, words):
    return any(word in text for word in words)


def local_role(span):
    if has(span, CONDITION) or AMOUNT.search(span) or has(span, ("不是不", "并非不", "不能不", "别的", "特别")):
        return "condition"
    excluded = (has(span, NEGATION) or any(x+v in span for x in ("不","不是","别")
                for v in ("查","问","看","要","转","给","帮","申请","退","再","去","联系")))
    if excluded and has(span, ("查","问","看","退","换","人工","客服","投诉","工单","联系","发票","物流","价格")):
        return "negated"
    if has(span, HISTORY) and not has(span, ASK) and has(span, ("过", "了", "当时", "曾经", "提到", "说", "想")):
        return "background"
    return "request"


def project(t, parts=None, roles=None):
    """模型只能划分原文片段。条件、当前明确提问以及授权语句不允许被当成背景丢弃。"""
    source = "model" if parts else "local"
    if not parts:
        parts = []
        for chunk in t.question.translate(SEPARATORS).split("|"):
            if not chunk.strip():
                continue
            for mark in CORRECTION:
                prefix,sep,suffix = chunk.partition(mark)
                if sep and suffix and local_role(prefix) in ("negated","background"):
                    parts.extend([prefix,sep+suffix])
                    break
            else:
                parts.append(chunk.strip())
        roles = [local_role(p) for p in parts]
    if (not isinstance(roles,list) or not 2<=len(parts)<=6 or len(parts)!=len(roles)
            or "request" not in roles or not set(roles)<= {"request","background","condition","negated"}):
        return []
    kept, decline, omitted = [], False, []
    for span, role in zip(parts, roles):
        if role in ("background","negated"):
            local = local_role(span)
            if local=="condition" or (local!="negated" and has(span, ASK)):
                return []
            if role=="negated" and not has(span, ("不","没","无","别","非","免","取消","略过","算了")):
                return []
            if role=="background" and not has(span, (*HISTORY,"过","提到","原本","说","已经","当初","本来")):
                return []
            if role=="negated" and has(span, ("人工","客服","工单","真人")):
                decline = True
            if role=="negated":
                omitted.append(span)
        else:
            kept.append(span)
    if len(kept)==len(parts) or not kept:
        return []
    t.decline_handoff |= decline
    t.excluded = omitted
    t.inference.append(dict(stage="scope", source=source, roles=roles))
    return kept
