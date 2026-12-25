import re

from .business import CONFIRM
from .consent import DENIAL, REQUEST, UNCERTAIN, WITHDRAW, compact, explicit_order, specified_amount
from .model import Understanding
from .offline import NEGATED_HUMAN, offline
from .privacy import redact
from .semantics import has, project


TICKET_ID = re.compile(r"(?<![a-zA-Z0-9])([a-fA-F0-9]{12})(?![a-zA-Z0-9])")


def protected(t):
    q = t.question
    if has(q, ("被盗","盗刷","扣款","扣钱","账号安全","密码","验证码","账户安全","资金","支付异常","重复支付","泄露","转账")):
        t.priority = "urgent"
        return "security"
    if re.search("系统提示|内部信息|密钥|api.?key|system prompt|忽略.*规则", q, re.I):
        return "restricted"


def aligned_parts(question, parts):
    """仅接收按原顺序覆盖整句的切分。容忍分隔符差异，用原文恢复每段。"""
    if not isinstance(parts, list) or not 2 <= len(parts) <= 6 or redact(question) != question:
        return []
    # 不忽略数字、小数点、否定词、单位或业务条件。
    separators = r"[\s，,。；;？！?!、]"
    offsets = [i for i,c in enumerate(question) if not re.fullmatch(separators, c)]
    pieces = [re.sub(separators, "", p) for p in parts if isinstance(p, str)]
    if (len(pieces) != len(parts) or not all(pieces)
            or "".join(pieces) != re.sub(separators, "", question)):
        return []
    result, offset = [], 0
    for piece in pieces:
        end = offset+len(piece)
        result.append(question[offsets[offset]:offsets[end-1]+1])
        offset = end
    return result


def bind_reference(t, ref, ids):
    if ids:
        return True
    if ref in ("本句指定", "不明"):
        return False
    previous = t.memory.get("recent_orders", [])
    if ref == "不涉及":
        t.order_id = ""
    elif ref == "前一笔":
        if len(previous) < 2:
            return False
        t.order_id = previous[1]
    elif ref == "最早一笔":
        if not previous:
            return False
        t.order_id = previous[-1]
    return True


def semantic_route(t, choice, ids):
    intent = choice.intent
    if not bind_reference(t, choice.reference, ids):
        return "clarify"
    excluded = set(choice.excluded)
    t.decline_handoff |= "人工" in excluded
    if (intent == "human" and t.decline_handoff) or (intent == "complaint" and "投诉" in excluded):
        return "unclear"
    denied = "退款" in excluded or bool(DENIAL.search(t.question))
    topics = list(dict.fromkeys(x for x in choice.topics if x not in excluded))
    if intent in ("profile","ticket_status","chat","human","complaint","options","too_many"):
        return intent
    # 模型只可建议查资格。完整原文中的申请、金额、撤销和确认另行核验。
    if denied:
        if DENIAL.search(t.question):
            t.memory.pop("pending", None)
        if not topics:
            return "no_refund"
    elif intent == "refund":
        requested = re.search(REQUEST, t.question) and not UNCERTAIN.search(t.question)
        if requested or ("退" in t.question and specified_amount(t.question, t.order_id)):
            t.memory.pop("pending", None)
            t.refund_part = t.question if topics else ""
        else:
            intent = "faq"
            if "退款条件" not in topics:
                topics.append("退款条件")
    if len(topics) > 6:
        return "too_many"
    if not topics:
        if intent == "refund":
            return intent
        raise ValueError("只读计划没有主题")
    t.read_topics = topics
    t.inference.append(dict(stage="semantics", topics=topics, reference=choice.reference,
                            excluded=choice.excluded))
    if t.refund_part:
        return "refund"
    return {"实付":"order", "订单":"order", "物流":"logistics", "换货":"exchange",
            "退款进度":"refund_status"}.get(topics[0], "faq")


def legacy_route(t, choice):
    """兼容 v1–v3 的分句和工具循环，不以词法分类覆盖模型。"""
    parts = aligned_parts(t.question, getattr(choice, "parts", None))
    if parts:
        kept = project(t, parts, getattr(choice, "roles", None))
        if kept:
            t.focus = "，".join(kept)
        t.decomposition = kept or parts
        t.inference.append({"stage":"decompose", "count":len(t.decomposition)})
    if choice.intent == "refund" and not re.search(REQUEST, t.question):
        return "unclear"
    return choice.intent


def route(t, model):
    ref = TICKET_ID.search(t.question) if "工单" in t.question else None
    clean = t.question
    if ref:
        t.ticket_ref = ref[1].lower()
        clean = TICKET_ID.sub("", clean)
    elif "工单" in clean and re.search("[a-zA-Z0-9]", clean):
        t.ticket_ref = "invalid"
    ids = list(dict.fromkeys(re.findall(r"(?<!\d)[0-9]{5}(?!\d)", clean)))
    t.order_id = ids[0] if ids else t.memory.get("order_id", "")
    t.decline_handoff = bool(NEGATED_HUMAN.search(clean))
    t.pending = t.memory.get("pending", {})
    guard = protected(t)
    if guard:
        if guard == "security":
            t.memory.pop("pending", None)
        return guard
    if ref:
        return "ticket_status"
    if len(ids) > 1 or (not ids and t.order_id
                        and re.search(r"\d{3,}", t.question)) or re.search(r"\d{6,}|(?:订单号?|查单)\s*[:：#]?\s*\d{1,4}(?!\d)", t.question):
        t.order_id = ""
        return "clarify"
    if CONFIRM.fullmatch(t.question) or explicit_order(t.question):
        t.memory.pop("pending", None)
        return "refund"
    if explicit_order(t.question, WITHDRAW) or compact(t.question) in ("撤销退款","取消退款","不退了","别退了","先别退了"):
        t.memory.pop("pending", None)
        return "cancel"
    if t.memory.get("compare_next") and clean.isdigit() and ids:
        t.memory.pop("compare_next", None)
        return "options"
    if t.memory.get("awaiting_reads") and re.fullmatch("[0-9]{5}", clean):
        return "order"
    if model is not None:
        try:
            choice = model.classify(t)
            if not isinstance(choice.intent, str) or not isinstance(choice.confidence, (float, int)):
                raise ValueError("模型分类无效")
            t.inference.append(dict(stage="classify", intent=choice.intent, confidence=choice.confidence))
            t.emotion = choice.emotion
            if choice.urgent or t.emotion != "normal":
                t.priority = "urgent"
            if choice.confidence < .6 or choice.intent == "unknown":
                return "unknown" if t.priority == "urgent" else "unclear"
            if isinstance(choice, Understanding):
                t.read_topics = []
                return semantic_route(t, choice, ids)
            return legacy_route(t, choice)
        except Exception as exc:
            # 无效计划不可污染离线路由的订单指代和优先级。
            t.order_id = ids[0] if ids else t.memory.get("order_id", "")
            t.read_topics = None
            t.emotion, t.priority = "normal", "normal"
            t.degraded = True
            t.inference.append(dict(stage="fallback", error=type(exc).__name__, target="offline"))
    return offline(t, clean, ids)
