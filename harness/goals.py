"""抽取只读目标。模型的 v4 主题和原句的独立核对结果共同约束规划器。"""
from dataclasses import replace
import re

from .consent import DENIAL, REQUEST
from .planning import LOGISTICS, ORDER, PRICE, STATUS, clauses, policy_topics, segments_for
from .privacy import redact
from .semantics import local_role

DEFAULT_TOPICS = {"order": "订单", "logistics": "物流", "refund_status": "退款进度", "exchange": "换货"}
FIELD_NAMES = {"单号": "tracking", "承运商": "carrier", "预计送达": "eta"}
READ_INTENTS = {"order", "logistics", "refund_status", "ticket_status", "faq",
                "options", "exchange", "no_refund"}
TRACKING = re.compile("快递单号|物流单号|运单号|快递编号|(?:快递|物流).{0,8}单号")
CARRIER = re.compile("快递公司|物流公司|哪家快递|什么快递|承运商|(?:快递|物流).{0,5}(?:哪家|什么)公司|谁在送")
ETA = re.compile(r"(?:明天|后天|周[一二三四五六日]|今天|何时|什么时候|几号|多久能送).{0,6}(?:到(?!账)|送达|收到)|预计送达")
SIGNED = re.compile(r"(?:签收|收货|收到货).{0,5}(?:几天|多少天|多久|天数)")
WINDOW = re.compile(r"(?:还剩|还有|剩余|还可退|还能退).{0,5}(?:几天|多少天|多久)|(?:退货|退款).{0,4}(?:剩余|期限|截止)")
URGE = re.compile(r"催(?:一下|一催|件|下|促|快递|发货|配送)")
ATTRS = re.compile("防水|降噪|材质|容量|充电|充满|快充|无线充")
ELIGIBILITY = re.compile(r"(?:能否|能不能|还能|可以|能|可不可以).{0,3}退(?!货运费)|退款资格|退得了")
ORDER_TOPICS = {"订单", "实付", "物流", "退款进度", "退款资格", "方案比较"}


def requested(query, fields, has_order):
    """只补当前肯定的请求。编号本身不会产生读取金额的目标。"""
    goals = []
    for part in clauses(query) or [query]:
        if local_role(part) in ("negated", "background"):
            continue
        part = DENIAL.sub("", part)
        policies = policy_topics(part)
        # 具体订单先查预计到达，只有承运方未提供日期才补通用时效。
        if has_order and ETA.search(part) and "配送时效" in policies and "配送时效" not in part:
            policies.remove("配送时效")
        goals.extend(policies)
        if SIGNED.search(part):
            fields["signed"] = True
            goals.append("订单")
        if WINDOW.search(part) and ("退" in query or SIGNED.search(query)) and "退款到账" not in policies:
            fields["window"] = True
            goals.append("退款资格")
        if URGE.search(part):
            fields["urge"] = True
            goals.append("物流")
        logistics = False
        for flag, pattern in (("tracking", TRACKING), ("carrier", CARRIER), ("eta", ETA)):
            if (pattern.search(part) and "退款到账" not in policies
                    and not (flag == "eta" and "配送时效" in policies and not has_order)):
                fields[flag] = logistics = True
        if STATUS.search(part):
            goals.append("退款进度")
        elif (logistics
              or (LOGISTICS.search(part) and not SIGNED.search(part) and not policies and "退款" not in part)):
            goals.append("物流")
        if (PRICE.search(part) or ("金额" in part and "退" not in part)) and (not policies or "实付" in part):
            goals.append("实付")
        if ((ORDER.search(part) and not PRICE.search(part)) or re.search("订单状态|订单详情", part)
                or re.fullmatch(r"(?:请|帮我)?查(?:询)?订单号?\s*\d{0,5}", part)):
            goals.append("订单")
        if has_order and ELIGIBILITY.search(part):
            goals.append("退款资格")
        for attr in ATTRS.findall(part):
            goals.append(attr if attr in ("防水", "降噪", "材质", "容量") else "充电")
        if re.search("重买|重新买|重新下单|比较方案|划算", part):
            goals.append("方案比较")
    return list(dict.fromkeys(goals))


def uncovered_parts(question, plan, semantic, order_id, goals):
    """从原句逐段对照目标。未知分句留在本地，不交给模型生成工具参数。"""
    parts = segments_for(question)
    segments = {s["part"]: s for s in semantic.get("segments", [])}
    missing = []
    excluded = set(semantic.get("excluded", []))
    active = [p for p in parts if local_role(p) not in ("negated", "background") and p not in plan.excluded]
    for i, part in enumerate(parts):
        if local_role(part) in ("negated", "background") or part in plan.excluded:
            continue
        if re.fullmatch(r"(?:请|帮我|麻烦|查|看|核对|一下|订单号?|\s)*\d{5}", part):
            continue
        if (plan.refund_part or plan.read_guard == "refund") and re.search(REQUEST, part):
            continue
        if plan.intent == "ticket_status" and "工单" in part:
            continue
        segment = segments.get(i, {})
        if segment.get("role") in ("背景", "否定", "条件"):
            continue
        mapped = set(segment.get("topics", []))
        known = set(requested(part, {}, bool(order_id)))
        if (known or mapped) and (known | mapped) <= excluded:
            continue
        if "方案比较" in goals:
            known.discard("退款资格")
            if re.fullmatch(r"(?:订单)?\s*\d{0,5}\s*退[货款](?:重买|重新买|重新下单)(?:怎么选|划算吗|怎么比较)?", part):
                mapped.discard("其他")
            if ETA.search(part):
                known.discard("物流")
                if not known:
                    continue
        if "其他" in mapped or (known and not (known - excluded) <= set(goals)):
            missing.append(part)
        elif not known and not mapped:
            # 单句可由语义模型识别口语同义表达，多句不能用上一项的命中覆盖本项。
            if len(active) == 1 and "其他" not in goals and not segments and goals:
                continue
            if (local_role(part) == "condition" and not re.search("怎么|如何|吗|多少|多久", part)
                    or re.fullmatch("我?不退了|先别退了|我不想退了", part)
                    or "方案比较" in goals and re.search("重买|怎么选|比较|划算", part)):
                continue
            missing.append(part)
    return list(dict.fromkeys(redact(part) for part in missing))


def initialize(plan, bound, decision, record, *, fixed):
    """返回本轮只读计划。恢复主题和字段来自绑定时的快照。"""
    if not plan.read_guard and not plan.refund_part and plan.intent not in READ_INTENTS:
        return plan
    question, order_id = bound.question, decision.order_id
    if decision.degraded:
        # 降级时只执行快捷入口明确允许的主题，绝不从原句恢复其他动作。
        if plan.intent == "ticket_status":
            plan = replace(plan, read_topics=("工单进度",))
        if plan.read_topics:
            return replace(plan, strategy="fixed")
        return plan
    if plan.intent == "no_refund" and plan.read_topics == ():
        return plan
    semantic = decision.understanding.model_dump(mode="json") if decision.understanding else {}
    excluded = set(semantic.get("excluded", []))
    initial = list(plan.read_topics or [])
    if plan.intent == "ticket_status":
        initial.insert(0, "工单进度")
    elif plan.intent == "options":
        initial.append("方案比较")
    # 恢复时只继续上轮缺编号的目标，避免已回答的政策重复查询。
    resume = bound.resume
    if resume:
        initial = list(resume)
    fields = {key: label in semantic.get("fields", []) for label, key in FIELD_NAMES.items()}
    if semantic.get("segments"):
        parts = segments_for(question)
        ignored = {s["part"] for s in semantic["segments"] if s["role"] != "请求"}
        query = "，".join(p for i, p in enumerate(parts) if i not in ignored)
    else:
        query = plan.focus or question
    # 只问当前位置或泛查物流时，模型有时会把三个可选字段全部勾选。
    # 限定在明确的位置查询，保留“谁在送”等自然语言补充字段。
    if (all(fields.values()) and re.search("物流|快递|包裹", query)
            and not re.search("预计|时间|送达|收到|多久|几时|几点|何时|明天|今天|后天|"
                              "公司|承运|谁|哪家|单号|编号|几号|什么时候|啥时候|哪天", query)):
        fields = dict.fromkeys(fields, False)
    extra = [] if resume else requested(query, fields, bool(order_id))
    if plan.read_topics is None and not initial and not extra and plan.intent in DEFAULT_TOPICS:
        initial = [DEFAULT_TOPICS[plan.intent]]
    goals = list(dict.fromkeys(g for g in initial + extra if g not in excluded))
    if ("方案比较" in goals and "物流" in goals and fields["eta"]
            and not (fields["tracking"] or fields["carrier"])):
        goals.remove("物流")
    if "方案比较" in goals and "退款资格" in goals:
        goals.remove("退款资格")
    if "方案比较" in goals and not resume:
        for topic in ("配送时效", "退款到账", "退货运费"):
            if topic not in goals and len(goals) < 6:
                goals.append(topic)
    if not goals and not plan.refund_part and len(segments_for(question)) < 2:
        return plan
    if resume:
        intent = {"退款进度": "refund_status", "物流": "logistics", "方案比较": "options"}.get(goals[0], "order")
        plan = replace(plan, intent=intent)
    gaps = [] if resume else uncovered_parts(question, plan, semantic, order_id, goals)
    if not goals and not gaps:
        return plan
    if gaps and "其他" in goals:
        goals.remove("其他")
    if len(goals) + len(gaps) > 6:
        return replace(plan, intent="too_many")
    added = [g for g in extra if g not in initial and g in goals]
    if added:
        record(dict(stage="repair", source="question", added=added))
    if fixed and "订单" in goals and "实付" in goals and not fields.get("signed"):
        goals.remove("订单")  # 固定流程在实付项一并列出商品与状态
    if gaps:
        record(dict(stage="uncovered", topics=gaps))
    strategy = "fixed" if fixed or plan.refund_part else "autonomous"
    if resume:
        fields.update(bound.fields)
    record(dict(stage="goals", topics=list(goals), fields=sorted(k for k, v in fields.items() if v),
                gaps=list(gaps)))
    return replace(plan, strategy=strategy, gaps=tuple(gaps), read_topics=tuple(goals),
                   fields=tuple(key for key, enabled in fields.items() if enabled))
