"""离线演示沿用查询规划器的主题和工具映射。服务故障走独立的只读入口。"""
import re

from .policy import CONFIRM
from .consent import DENIAL, REQUEST, UNCERTAIN
from .planning import policy_topics, required_tool
from .state import Understanding
from .goals import DEFAULT_TOPICS, FIELD_NAMES, requested
from .knowledge import OTHER_PRODUCT, PRODUCT, SPEC
from .semantics import POLITE, has, local_role

NEGATED_HUMAN = re.compile(r"(?:不需要|不用|不想|不要|无需|别|不必|先不|不是要)(?:再|给我|帮我|麻烦|去|给)?(?:转接?|找|叫|联系|接入|开|建|创建)?(?:人工(?:客服)?|真人|客服|工单)")
DENIED_COMPLAINT = re.compile(r"(?:不是|不想|没打算|并非|不要|不用|没有)(?:要|想|来|打算)?(?:投诉|举报|给差评|索赔)")


READ_INTENTS = {"get_order": "order", "get_logistics": "logistics",
                "refund_status": "refund_status", "search_policy": "faq"}


def rules(q, has_order, emotion):
    if "工单" in q:
        return "human" if has(q, ("新建", "创建", "开个", "提交工单")) else "ticket_status"
    if has(q, ("人工", "真人", "找客服", "联系客服", "找人处理", "工作人员", "同事聊")):
        return "human"
    if emotion == "angry" or has(q, ("投诉", "举报", "差评", "赔偿")):
        return "complaint"
    if has(q, ("偏好", "简洁", "简短回复", "详细回复", "上次问", "我的资料")):
        return "profile"
    if has(q, ("重买", "重新买", "重新下单", "比较方案", "怎么选", "划算")):
        return "options"
    if has(q, ("换货", "颜色", "尺码", "错发", "发错", "色差")):
        return "exchange"
    if DENIAL.search(q):
        return "no_refund"
    if has(q, ("退款进展", "审核进度", "查退款", "退款结果", "售后记录", "退款审核")):
        return "refund_status"
    tool = required_tool(q)
    if tool == "refund_status":
        return "refund_status"
    if "退货" in q and has(q, ("申请", "办理", "帮忙办", "我要", "我想")) and not UNCERTAIN.search(q) and not policy_topics(q):
        return "refund"
    if has(q, ("退款", "退钱", "退费", "退货")) and tool != "search_policy":
        return "faq" if not has_order and UNCERTAIN.search(q) else "refund"
    if tool:
        return READ_INTENTS[tool]
    if has(q, ("没收到", "没送到", "没到", "催件", "快递单", "签没签")):
        return "logistics"
    if "查订单" in q or has_order and (q.isdigit() or has(q, ("订单", "查", "状态", "商品", "这单"))):
        return "order"
    return "chat" if POLITE.fullmatch(q) or q in ("在吗", "再见", "你好", "谢谢", "您好") else "faq"


def offline(clean, focus, has_id, has_order, decline_handoff):
    """只接收分类需要的输入，不接触会话、交易状态和执行器。"""
    query = focus or clean
    q = DENIED_COMPLAINT.sub("", NEGATED_HUMAN.sub("", query))
    emotion = "normal"
    if has(q, ("生气", "愤怒", "气死", "太差", "垃圾")):
        emotion = "angry"
    elif has(q, ("急", "马上", "赶紧")):
        emotion = "anxious"
    intent = rules(q, has_order, emotion)
    if ((decline_handoff and not NEGATED_HUMAN.sub("", clean).strip(" ，。？！"))
            or (focus and intent in ("refund", "profile"))
            or (not focus and intent in ("order", "logistics", "faq") and local_role(clean) == "negated")
            or ("确认退款" in clean and not CONFIRM.fullmatch(clean) and intent == "refund")):
        intent = "unknown"
    ref = "本句指定" if has_id else "最近一笔"
    if not has_id and intent in ("order", "logistics", "faq", "refund_status"):
        if SPEC.search(clean) and (PRODUCT.search(clean) or OTHER_PRODUCT.search(clean)) and not has(
                clean, ("这单", "这笔", "这件", "这款", "这副", "订单")):
            ref = "不涉及"
        elif has(clean, ("上一笔", "上一单", "前一笔", "之前那笔")):
            ref = "前一笔"
        elif has(clean, ("最早那", "第一笔", "第一单")):
            ref = "最早一笔"
    fields = {}
    topics = [x for x in requested(query, fields, has_order) if x != "方案比较"]
    if (intent in ("order", "logistics", "faq", "exchange")
            and re.search(REQUEST, clean) and not DENIAL.search(clean) and not focus):
        # 可能是复合申请。让原句校验器区分明确申请与条件、咨询。
        topics = []
    if intent == "no_refund":
        intent = "refund"
    if not topics and intent in DEFAULT_TOPICS:
        topics = [DEFAULT_TOPICS[intent]]
    if len(topics) > 6:
        intent, topics = "too_many", []
    return Understanding(intent=intent, topics=topics, reference=ref,
                         excluded=["退款"] if DENIAL.search(clean) else [],
                         fields=[label for label, key in FIELD_NAMES.items() if fields.get(key)],
                         confidence=1.0, emotion=emotion, urgent=emotion != "normal")
