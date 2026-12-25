"""客服主题的唯一持久化词表。旧标签在读取时归一，不修改历史审计记录。"""
from enum import Enum


class Topic(str, Enum):
    ORDER = "订单"
    PAYMENT = "实付"
    LOGISTICS = "物流"
    REFUND = "退款"
    REFUND_STATUS = "退款进度"
    REFUND_TIME = "退款到账"
    REFUND_POLICY = "退款条件"
    RETURN_ADDRESS = "退货寄回"
    RETURN_COST = "退货运费"
    SHIPPING = "运费"
    DELIVERY = "配送时效"
    ADDRESS = "修改地址"
    CANCEL = "取消订单"
    EXCHANGE = "换货"
    REFUSE = "拒收"
    MISSING = "缺件"
    DAMAGE = "包装破损"
    WARRANTY = "保修"
    INVOICE = "发票"
    REISSUE = "修改发票"
    TAX = "专票"
    PAPER = "纸质"
    INSTALLMENT = "分期"
    BATTERY = "续航"
    PAIR = "配对"
    CHARGE = "充电"
    WATER = "防水"
    NOISE = "降噪"
    MATERIAL = "材质"
    CAPACITY = "容量"
    COMPLAINT = "投诉"
    TICKET = "工单"
    HUMAN = "人工"
    SECURITY = "安全"
    RESTRICTED = "受限"
    PROFILE = "偏好"
    CHAT = "闲聊"
    OPTIONS = "方案比较"
    OTHER = "其他"


ALIASES = {t.name.lower(): t for t in Topic}
ALIASES.update({
    "开票": Topic.INVOICE, "重开": Topic.REISSUE, "报销": Topic.INVOICE,
    "快递": Topic.LOGISTICS, "延误": Topic.LOGISTICS, "价格": Topic.PAYMENT,
    "质保": Topic.WARRANTY, "维修": Topic.WARRANTY, "包邮": Topic.SHIPPING,
    "配送": Topic.DELIVERY, "地址": Topic.ADDRESS, "补发": Topic.MISSING,
    "破损": Topic.DAMAGE, "错发": Topic.EXCHANGE, "尺码": Topic.EXCHANGE,
    "颜色": Topic.EXCHANGE, "ticket_status": Topic.TICKET, "order_summary": Topic.ORDER,
    "no_refund": Topic.REFUND, "cancel": Topic.REFUND,
})
ATTRIBUTES = (Topic.CHARGE, Topic.WATER, Topic.NOISE, Topic.MATERIAL, Topic.CAPACITY,
              Topic.TAX, Topic.PAPER, Topic.INSTALLMENT)


BY_LABEL = {t.value: t for t in Topic}


def canonical(key):
    values = {ALIASES.get(x, BY_LABEL.get(x, Topic.OTHER)).value for x in (key or "").split("+")}
    if len(values)>1:
        values.discard(Topic.OTHER.value)
    return "+".join(sorted(values))


def topic(turn):
    # 与回答核验复用同一个政策分类，避免独立的关键词列表与知识库漂移。
    from .planning import LOGISTICS, ORDER, PRICE, STATUS, clauses, policy_topics
    if turn.intent in ("security", "restricted", "human", "profile", "chat"):
        return canonical(turn.intent)
    if turn.intent=="unclear":
        return Topic.OTHER.value
    if turn.read_topics:
        return canonical("+".join(turn.read_topics + (["退款"] if turn.intent=="refund" else [])))
    query = turn.query
    labels = set()
    for span in clauses(query) or [query]:
        policies = policy_topics(span)
        labels.update(policies)
        labels.update(x.value for x in ATTRIBUTES if x.value in span)
        if STATUS.search(span):
            labels.add(Topic.REFUND_STATUS.value)
        elif not policies:
            if LOGISTICS.search(span):
                labels.add(Topic.LOGISTICS.value)
            if ORDER.search(span):
                labels.add(Topic.PAYMENT.value if PRICE.search(span) else Topic.ORDER.value)
    if turn.intent=="refund":
        labels.add(Topic.REFUND.value)
    return canonical("+".join(labels) or turn.intent)
