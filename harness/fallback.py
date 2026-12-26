"""模型不可用时仅查询和登记人工工单，不运行模拟环境的完整词法路由。"""
from .consent import compact
from .planning import STATUS
from .topics import Topic

ALLOWED = {Topic.LOGISTICS, Topic.DELIVERY, Topic.REFUND_TIME, Topic.REISSUE,
           Topic.REFUSE, Topic.INVOICE, Topic.MISSING, Topic.RETURN_COST, Topic.SHIPPING}

# 只接受完整的快捷查询，避免从复杂句中猜测订单或操作。
SHORTCUTS = {
    "订单": "订单", "查订单": "订单", "查询订单": "订单", "查单": "订单",
    "查物流": "物流", "查询物流": "物流", "订单物流": "物流",
    "查订单物流": "物流", "查询订单物流": "物流", "退款进度": "退款进度",
    "发票怎么开": "发票", "退款多久到账": "退款到账",
    **{topic.value: topic.value for topic in ALLOWED},
}


def readonly(question, order_id, *, command=False):
    """只返回快捷意图和目标，不改变会话状态。"""
    if command:
        return "paused", ()
    text = compact(question).strip("。?!")
    if text in ("人工", "转人工", "人工客服", "找人工"):
        return "human", ()
    key = text.replace(order_id, "", 1) if order_id else text
    if key in ("工单", "查工单", "查一下我的工单", "工单进度"):
        return "ticket_status", ()
    topic = SHORTCUTS.get(key)
    if not topic:
        return ("unclear" if "工单" in text or STATUS.search(text) else "unknown"), ()
    intent = {"订单": "order", "物流": "logistics", "退款进度": "refund_status"}.get(topic, "faq")
    return intent, ("订单", "实付") if topic == "订单" else (topic,)
