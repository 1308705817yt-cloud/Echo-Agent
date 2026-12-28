"""只从已成功的本轮工具记录提取事实。规划器不能指定证据或将目标标记为完成。"""
from copy import deepcopy
import re
from dataclasses import dataclass, field

from .goals import ORDER_TOPICS
from .knowledge import CHARGE_LIMITS, OTHER_PRODUCT, PRODUCT
from .policy import RETURN_DAYS
from .state import Evidence, ExecutionPlan, VerifiedFact
from .planning import POLICIES, PRODUCT_TOPICS, policy_topics, requested_proof, segments_for, supports


@dataclass(frozen=True, slots=True)
class Action:
    tool: str
    topic: str = ""


LOGISTICS_FIELDS = (("carrier", "快递公司"), ("tracking", "快递单号"), ("eta", "预计送达时间"))
ORDER = Action(tool="get_order")
LOGISTICS = Action(tool="get_logistics")
QUOTE = Action(tool="calculate_refund")
DEPENDENCIES = {
    "订单": [ORDER], "实付": [ORDER], "物流": [ORDER, LOGISTICS],
    "退款进度": [ORDER, Action(tool="refund_status")],
    "工单进度": [Action(tool="ticket_status")],
    "退款资格": [ORDER, QUOTE], "方案比较": [ORDER, LOGISTICS, QUOTE],
}


@dataclass(frozen=True, slots=True)
class VerificationInput:
    """核验器只需要已绑定订单、查询、目标及工具证据。"""
    query: str
    order_id: str
    plan: ExecutionPlan
    evidence: Evidence

    def __post_init__(self):
        snapshot = Evidence(calls=deepcopy(self.evidence.calls), observations=deepcopy(self.evidence.observations))
        object.__setattr__(self, "evidence", snapshot)


@dataclass
class Finding:
    topic: str
    status: str = "pending"
    detail: str = ""
    values: dict = field(default_factory=dict)
    evidence: list[int] = field(default_factory=list)
    source: str = ""
    missing: list[Action] = field(default_factory=list)

    def fact(self):
        return VerifiedFact(self.topic, self.status, self.detail, self.values, self.source)

    def summary(self):
        return dict(topic=self.topic, status=self.status, evidence=self.evidence)


def supports_query(t, topic, row):
    text = row["text"]
    if not supports(topic, row["source"], text):
        return False
    if topic == "充电" and any(re.search(ask, t.query) and not re.search(proof, text)
                             for ask, proof in CHARGE_LIMITS):
        return False
    if topic in ("发票", "修改发票"):
        for scope in ("专票|专用发票", "普票|普通发票", "纸质", "红字|红冲"):
            if re.search(scope, t.query) and not re.search(scope, text):
                return False
    if topic in ("退款条件", "退货寄回") and "材料" in t.query and "材料" not in text:
        return False
    if topic == "退款条件" and "无理由" in t.query and "无理由" not in text:
        return False
    return all(requested_proof(part) <= requested_proof(text)
               for part in segments_for(t.query) if topic in policy_topics(part))


def evidence(t, action):
    """返回证据索引和取值。空的进度查询也是有效结果，空的政策检索不是。"""
    for obs in reversed(t.evidence.observations):
        if obs["tool"] != action.tool:
            continue
        if obs["topic"] != action.topic and (obs["status"] != "ok" or
                not {obs["topic"], action.topic} <= PRODUCT_TOPICS):
            continue
        if obs["status"] == "blocked":
            return None, "blocked"
        if obs["status"] != "ok":
            continue
        i = obs["index"]
        entry = t.evidence.calls[i]
        if entry.tool != action.tool or entry.error:
            continue
        if entry.arguments.get("order_id", t.order_id) != t.order_id:
            continue
        value = entry.value
        if action.tool == "search_policy":
            ranking = obs.get("ranking", range(len(value)))
            value = next((value[j] for j in ranking if supports_query(t, action.topic, value[j])), None)
            if value is None:
                continue
        return i, value
    tried = any(o["tool"] == action.tool and o["topic"] == action.topic for o in t.evidence.observations)
    return None, "unavailable" if tried else "pending"


def inspect_goal(t, topic):
    result = Finding(topic)
    if topic in ORDER_TOPICS and not t.order_id:
        result.status = "need_order"
        return result
    actions = DEPENDENCIES.get(topic)
    if actions is None:
        if topic not in POLICIES and topic not in PRODUCT_TOPICS:
            result.status = "unavailable"
            return result
        actions = [Action(tool="search_policy", topic=topic)]
        if topic == "换货" and t.order_id:
            actions = [ORDER, *actions]
        if topic in PRODUCT_TOPICS:
            if OTHER_PRODUCT.search(t.query) and not PRODUCT.search(t.query):
                result.status = "unavailable"
                return result
            if t.order_id:
                actions = [ORDER, *actions]
            elif not PRODUCT.search(t.query):
                result.status = "unavailable"
                return result
    values = {}
    for action in actions:
        index, value = evidence(t, action)
        if index is None:
            result.status = value
            if value == "pending":
                result.missing.append(action)
            return result
        result.evidence.append(index)
        values[action.tool] = value
        if topic in PRODUCT_TOPICS and action == ORDER and not PRODUCT.search(value["商品"]):
            result.status = "unavailable"
            return result
    result.status = "completed"
    result.values = values
    if "search_policy" in values:
        result.source = values["search_policy"]["source"]
    if ((topic == "订单" and "signed" in t.plan.fields)
            or (topic in ("退款资格", "方案比较") and "window" in t.plan.fields)):
        order = values["get_order"]
        days = order.get("签收天数")
        if order["状态"] != "已签收" or type(days) is not int or days < 0:
            result.status = "partial"
        else:
            values["signed"] = days
            values["window"] = max(0, RETURN_DAYS - days)
    if topic == "物流":
        data = values["get_logistics"]
        if "urge" in t.plan.fields or re.search("离我|多远|距离|公里", t.query) or any(
                flag in t.plan.fields and not data.get(key)
                for flag, key in LOGISTICS_FIELDS):
            result.status = "partial"
    if topic in ("工单进度", "退款进度"):
        record = values.get("refund_status", values.get("ticket_status"))
        if not record:
            result.status = "not_found"
    return result


def verify(t: VerificationInput) -> tuple[list[Finding], list[Action]]:
    findings = [inspect_goal(t, topic) for topic in t.plan.read_topics]
    # 未识别的原句也计入总数，不在规划器的可执行动作中出现。
    findings.extend(Finding("其他", "unavailable", part)
                    for part in t.plan.gaps)
    available = []
    for item in findings:
        for action in item.missing:
            if action not in available:
                available.append(action)
    return findings, available


def outcome(findings):
    statuses = {x.status for x in findings}
    if "blocked" in statuses:
        return "blocked"
    if statuses - {"completed", "not_found"}:
        return "clarify"
    return "not_found" if "not_found" in statuses else "resolved"


def coverage(evidence, findings):
    items = []
    for i, item in enumerate(findings):
        tool = evidence.calls[item.evidence[-1]].tool if item.evidence else None
        row = dict(part=i, **item.summary(), supported=item.status == "completed",
                   tool=tool, source=item.source)
        if item.topic == "物流" and item.values:
            data = item.values["get_logistics"]
            row["fields"] = {key: bool(data.get(key)) for _, key in LOGISTICS_FIELDS}
        elif "signed" in item.values:
            row["fields"] = {"签收天数": item.values["signed"], "剩余天数": item.values["window"]}
        if item.detail:
            row["question"] = item.detail
        items.append(row)
    return items
