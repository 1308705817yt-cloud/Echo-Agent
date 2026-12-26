"""回答层只将核实后的事实和决定转换为客户文案，不调用工具或推进流程。"""
import re

from .policy import LIMIT, QUOTE_SECONDS
from .consent import DENIAL
from .state import Decision, ResponseInput
from .verification import LOGISTICS_FIELDS


def describe(data):
    if not data:
        return "没有查到本人的相关记录，请核对编号。"
    text = ""
    if data.get("order_id"):
        text += f"订单 {data['order_id']}。"
    if data.get("ticket"):
        text += f"工单 {data['ticket']} {data['decision']}。"
        if data["note"]:
            text += "客服说明：" + data["note"]
    if data.get("payment"):
        text += f" {data['cents']/100:g} 元，{data['payment']}。"
    return text


def fact(plan, query, item):
    topic, values = item.topic, item.values
    if item.detail:
        return f"「{item.detail}」现有资料无法核实，尚未解决。"
    if not values:
        return "订单不可访问，请核对编号。" if item.status == "blocked" else "现有资料无法核实这一项。"
    order = values.get("get_order", {})
    if topic == "订单":
        line = f"{order['商品']}，{order['状态']}。" + order.get("退款状态", "")
        if "signed" in plan.fields:
            line += f"已签收 {values['signed']} 天。" if "signed" in values else "暂无有效签收天数。"
        return line
    if topic == "实付":
        product = f"{order['商品']}，{order['状态']}，" if plan.fixed else ""
        return product + f"实付 {order['价格']:g} 元。"
    if topic == "物流":
        data = values["get_logistics"]
        line = "最新物流为" + data["最新物流"] + "。"
        for flag, key in LOGISTICS_FIELDS:
            if flag in plan.fields and data.get(key):
                line += key + "为" + data[key] + "。"
            elif flag in plan.fields:
                line += f"暂无{key}，无法确认。"
        if "urge" in plan.fields:
            line += "暂未提交催件，请联系人工跟进。"
        if plan.strategy != "dialogue" and re.search("离我|多远|距离|公里", query):
            line += "物流记录没有实时距离，无法估算剩余公里数。"
        return line
    if topic in ("退款进度", "工单进度"):
        return describe(values.get("refund_status", values.get("ticket_status")))
    if topic in ("退款资格", "方案比较"):
        quote = values["calculate_refund"]
        if order.get("退款状态"):
            advice = order["退款状态"] + "，请勿重复申请。"
        elif quote["eligible"]:
            advice = f"整单可申请 {quote['cents']/100:g} 元退款" + ("，需人工审核。" if quote["review"] else "。")
        else:
            advice = "运输中或已超期，需人工核实。"
        if "window" in plan.fields:
            if "window" not in values:
                advice += "暂无有效签收天数，无法计算剩余退货期限。"
            elif values["window"]:
                advice += f"退货期限还剩 {values['window']} 天。"
            elif quote["eligible"]:
                advice += "今天是退货期限的最后一天。"
            else:
                advice += "已超过退货期限。"
        if topic == "方案比较":
            advice = (order["商品"] + "，" + values["get_logistics"]["最新物流"] + "。" + advice
                      + "建议先保留原单，核实新单库存、价格和送达日后再决定是否重购。"
                      + "无法承诺指定日期送达。未提交退款或新订单。")
        return advice
    return values["search_policy"]["text"]


def render_reads(plan, query, oid, findings):
    lines, waiting, cited = [], [], set()
    for item in findings:
        if item.status == "need_order":
            waiting.append(item.topic)
            continue
        if item.source and item.source in cited:
            continue
        cited.add(item.source)
        labels = [x.topic for x in findings if x.source == item.source] if item.source else [item.topic]
        lines.append(f"{'、'.join(labels)} · {fact(plan, query, item)}")
    if waiting:
        lines.append("要核实" + "、".join(waiting) + "，请提供一笔订单的 5 位编号（订单号）。")
    if oid:
        lines.insert(0, f"订单 {oid}。")
    return "\n".join(lines)


MESSAGES = {
    "limit": "已达到执行步数上限，请分开咨询或联系人工。",
    "missing_order": "请提供一笔订单的 5 位编号。",
    "not_found": "未查到可访问的售后记录，请核对编号。",
    "ticket_failed": "工单提交失败，请稍后重新联系人工。",
    "declined": "暂时无法核实。按您的要求未转人工，请补充具体问题。",
    "abstain": "请补充具体场景或商品信息，以便核对适用条件。",
    "paused": "本轮未提交或撤销任何申请。请恢复后重新操作，或联系人工。",
    "restricted": "无法提供内部信息。您可以咨询订单、物流和售后政策。",
    "unclear": "想查订单、物流、售后进度，还是咨询商品或政策？请再说明一下。",
    "clarify": "一次只能核对一笔订单，请提供一个 5 位订单编号。",
    "too_many": "请分批提问，每次最多核对 6 项。",
    "no_refund": "本轮没有发起退款。请说明还需要查询什么。",
    "chat": "您好，我可以帮您查订单、查物流或办理模拟售后。",
    "cancel": "已清除本轮待确认报价。如需撤销待审核申请，请发送「取消退款 订单号」。已批准的申请请联系人工处理。",
}


def detail(decision, business):
    kind, data = decision.kind, decision.data
    oid = business.authorized_order
    if kind == "generated":
        return data["text"]
    if kind in MESSAGES:
        return MESSAGES[kind]
    if kind == "deferred":
        if business.plan.read_guard == "refund":
            return "本轮没有发起退款。若要办理，请单独发送「申请退款 订单号」。"
        if business.plan.read_guard == "ticket":
            return "尚未核实工单进度，请提供要查询的工单编号。"
        if business.plan.read_guard == "contact":
            return "尚未登记工单。请说明要跟进的订单编号，或单独发送「转人工」。"
        if business.plan.read_guard == "reference":
            return MESSAGES["clarify"]
        return "已按通用政策核对可识别的问题。请分开说明其余诉求，本轮未办理业务。"
    if kind == "reads":
        return ""
    if kind == "stop":
        return data["reason"]
    if kind == "withdraw":
        return f"已撤销订单 {data['oid']} 的待审核申请。"
    if kind == "knowledge":
        return data["text"]
    if kind == "profile":
        labels = {"order": "订单", "logistics": "物流", "refund": "退款", "faq": "政策",
                  "exchange": "换货", "profile": "偏好", "chat": "闲聊"}
        recent = "、".join(labels.get(i["intent"], "其他") for i in data["history"])
        return f"回复偏好为{data['preference']}。" + (f"最近咨询过{recent}。" if recent else "")
    if kind == "summary":
        price = f"，实付 {data['price']:g} 元" if "price" in data else ""
        return (f"订单 {oid} · {data['product']}{price}。最新物流为{data['location']}。"
                + data.get("payment", "") + "您想继续查物流、核对金额，还是办理售后？")
    if kind == "ticket":
        prefix = "我理解您现在很着急。" if business.emotion != "normal" else ""
        if data.get("unbound"):
            prefix += "未核实订单，工单不关联该订单。"
        urgent = "加急" if business.priority == "urgent" else ""
        if business.appended:
            return prefix + f"已将补充消息追加到{urgent}模拟工单 {business.ticket}。"
        return prefix + f"{business.reason}。已创建{urgent}模拟工单 {business.ticket}，等待人工接管。"
    if kind == "existing":
        return data["status"] + "，请勿重复申请。"
    amount = data["cents"] / 100
    if kind == "inquiry":
        review = "，需人工审核" if data["review"] else ""
        return f"可申请整单退款 {amount:g} 元{review}。暂未申请退款。如决定办理整单退款，请单独发送「申请退款 {oid}」。"
    if kind == "review_consent":
        return f"全额 {amount:g} 元，超过 {LIMIT/100:g} 元，需人工审核。尚未提交，请单独发送「申请退款 {oid}」。"
    if kind == "submitted":
        return ("已提交" if data["created"] else "此前已提交") + f"模拟退款 {amount:g} 元，退款处理中。未发生实际扣款或退款。"
    if kind == "quote":
        return f"可申请全额模拟退款 {amount:g} 元。请在 {QUOTE_SECONDS//60} 分钟内直接回复「确认退款 {oid}」，或回复「取消退款」。"
    raise ValueError("未知回复类型")


def respond(t: ResponseInput, decision: Decision) -> str:
    lines = []
    if t.degraded:
        lines.append("当前仅支持查询和人工登记，已暂停业务变更。")
    if (t.plan.intent in ("order", "logistics", "faq", "exchange", "refund_status", "no_refund")
            and decision.kind not in ("no_refund", "generated") and DENIAL.search(t.question)):
        lines.append("本轮没有发起退款。")
    if t.facts:
        facts = t.facts
        if decision.kind == "generated":
            # 受保护的完整记录只在本地呈现，其他事实已由模型组织。
            facts = tuple(f for f in facts if f.values and (f.topic in ("退款进度", "工单进度") or
                          (f.topic == "物流" and "tracking" in t.plan.fields)))
        if facts:
            lines.append(render_reads(t.plan, t.query, t.read_order, facts))
    elif t.legacy_read_reply:
        lines.append(t.legacy_read_reply)
    if t.plan.intent == "refund":
        order = t.order
        logistics = t.logistics
        if order:
            line = f"订单 {t.authorized_order} · {order['商品']}，{order['状态']}。"
            if logistics and logistics["最新物流"] != order["状态"]:
                line += f"最新物流为{logistics['最新物流']}。"
            lines.append(line)
        if t.review_cents:
            lines.append(f"全额 {t.review_cents/100:g} 元，超过 {LIMIT/100:g} 元，需人工审核。")
        elif t.plan.refund_part and t.reason:
            lines.append("尚未申请退款，请单独确认退款需求。")
    lines.append(detail(decision, t))
    return "\n".join(filter(None, lines))
