"""离线演示沿用查询规划器的主题和工具映射。服务故障走独立的只读入口。"""
import re

from .business import CONFIRM
from .consent import DENIAL, UNCERTAIN
from .planning import policy_topics, required_tool
from .semantics import POLITE, has, local_role, project

NEGATED_HUMAN = re.compile(r"(?:不需要|不用|不想|不要|无需|别|不必|先不|不是要)(?:再|给我|帮我|麻烦|去|给)?(?:转接?|找|叫|联系|接入|开|建|创建)?(?:人工(?:客服)?|真人|客服|工单)")
DENIED_COMPLAINT = re.compile(r"(?:不是|不想|没打算|并非|不要|不用|没有)(?:要|想|来|打算)?(?:投诉|举报|给差评|索赔)")


READ_INTENTS = {"get_order": "order", "get_logistics": "logistics",
                "refund_status": "refund_status", "search_policy": "faq"}


def rules(t):
    q = DENIED_COMPLAINT.sub("", NEGATED_HUMAN.sub("", t.query))
    if has(q, ("生气", "愤怒", "气死", "太差", "垃圾")):
        t.emotion = "angry"
    elif has(q, ("急", "马上", "赶紧")):
        t.emotion = "anxious"
    if t.emotion != "normal":
        t.priority = "urgent"
    if "工单" in q:
        return "human" if has(q, ("新建", "创建", "开个", "提交工单")) else "ticket_status"
    if has(q, ("人工", "真人", "找客服", "联系客服", "找人处理", "工作人员", "同事聊")):
        return "human"
    if t.emotion == "angry" or has(q, ("投诉", "举报", "差评", "赔偿")):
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
        return "faq" if not t.order_id and UNCERTAIN.search(q) else "refund"
    if tool:
        return READ_INTENTS[tool]
    if has(q, ("没收到", "没送到", "没到", "催件", "快递单", "签没签")):
        return "logistics"
    if "查订单" in q or t.order_id and (q.isdigit() or has(q, ("订单", "查", "状态", "商品", "这单"))):
        return "order"
    return "chat" if POLITE.fullmatch(q) or q in ("在吗", "再见", "你好", "谢谢", "您好") else "faq"


def offline(t, clean, ids):
    if t.decline_handoff and not NEGATED_HUMAN.sub("", clean).strip(" ，。？！"):
        return "unclear"
    kept = project(t)
    if kept:
        t.focus = "，".join(kept)
    intent = rules(t)
    if DENIAL.search(clean) or intent in ("refund", "no_refund"):
        t.memory.pop("pending", None)
    if t.focus and intent in ("refund", "profile"):
        return "unclear"
    if not t.focus and intent in ("order", "logistics", "faq") and local_role(clean) == "negated":
        return "unclear"
    if "确认退款" in clean and not CONFIRM.fullmatch(clean) and intent == "refund":
        return "unclear"
    if not ids and intent in ("order", "logistics", "faq", "refund_status"):
        previous = t.memory.get("recent_orders", [])
        if has(clean, ("上一笔", "上一单", "前一笔", "之前那笔")):
            if len(previous) < 2:
                return "clarify"
            t.order_id = previous[1]
        elif has(clean, ("最早那", "第一笔", "第一单")):
            if not previous:
                return "clarify"
            t.order_id = previous[-1]
    return intent
