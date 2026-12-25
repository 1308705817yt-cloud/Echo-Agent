import re

from .business import CONFIRM
from .consent import DENIAL, REQUEST, UNCERTAIN, WITHDRAW, compact, explicit_order, specified_amount
from .fallback import readonly
from .model import Understanding
from .offline import NEGATED_HUMAN, offline
from .semantics import has


TICKET_ID = re.compile(r"(?<![a-zA-Z0-9])([a-fA-F0-9]{12})(?![a-zA-Z0-9])")


def protected(t):
    q = t.question
    if has(q, ("被盗","盗刷","扣款","扣钱","账号安全","密码","验证码","账户安全","资金","支付异常","重复支付","泄露","转账")):
        t.priority = "urgent"
        return "security"
    if re.search("系统提示|内部信息|密钥|api.?key|system prompt|忽略.*规则", q, re.I):
        return "restricted"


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
    if not isinstance(choice, Understanding):
        raise ValueError("需要结构化理解结果")
    t.read_topics = []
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


def route(t, model, *, limited=False):
    if limited and model is None:
        t.degrade()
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
    # 只清除未确认的本地报价始终可用。真正的写操作必须检查本轮服务可用性。
    command = ""
    if CONFIRM.fullmatch(t.question) or explicit_order(t.question):
        command = "refund"
    elif explicit_order(t.question, WITHDRAW):
        command = "cancel"
    if command:
        t.memory.pop("pending", None)
    message = compact(t.question).rstrip("。！!")
    cancel_phrases = ("不退了", "别退了", "撤销退款", "取消退款")
    if has(message, cancel_phrases):
        t.memory.pop("pending", None)
        if message.removeprefix("还是").removeprefix("先") in cancel_phrases:
            return "cancel"
    if t.memory.get("compare_next") and clean.isdigit() and ids:
        t.memory.pop("compare_next", None)
        return "options"
    if t.memory.get("awaiting_reads") and re.fullmatch("[0-9]{5}", clean):
        return "order"
    if model is None:
        if limited:
            t.inference.append(dict(stage="fallback", error="no_model", target="readonly"))
            return readonly(t, ids, command=bool(command))
        return command or offline(t, clean, ids)
    try:
        choice = model.classify(t)
        if (not isinstance(choice.intent, str) or type(choice.confidence) not in (float, int)
                or not 0 <= choice.confidence <= 1):
            raise ValueError("模型分类无效")
        t.inference.append(dict(stage="command_check" if command else "classify",
                                intent=choice.intent, confidence=choice.confidence))
        # 模型响应只证明服务可用。确认、金额和授权条件仍由程序逐项核对。
        if command:
            return command
        t.emotion = choice.emotion
        if choice.urgent or t.emotion != "normal":
            t.priority = "urgent"
        if choice.confidence < .6 or choice.intent == "unknown":
            return "unknown" if t.priority == "urgent" else "unclear"
        return semantic_route(t, choice, ids)
    except Exception as exc:
        t.inference.append(dict(stage="fallback", error=type(exc).__name__, target="readonly"))
        return readonly(t, ids, command=bool(command))
