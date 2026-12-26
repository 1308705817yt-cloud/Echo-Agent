"""交易策略只读取请求、业务状态和证据，不能执行工具或写入数据库。"""
import re
import time

from .common import Blocked
from .consent import DENIAL, REQUEST, UNCERTAIN, WITHDRAW, compact, explicit_order, specified_amount
from .state import Decision, PolicyInput
from .planning import clauses, BOUNDARY


LIMIT = 50_000
QUOTE_SECONDS = 300
RETURN_DAYS = 7
CONFIRM = re.compile(r"确认退款\s*([0-9]{5})")


TOOL_FIELDS = {
    "search_policy": {"question": str}, "get_user": {}, "create_ticket": {"reason": str},
    "ticket_status": {"ticket": str}, "get_order": {"order_id": str},
    "get_logistics": {"order_id": str}, "refund_status": {"order_id": str},
    "calculate_refund": {"order_id": str}, "request_refund": {"order_id": str, "cents": int},
}


def protected_intent(question):
    if re.search("被盗|盗刷|扣款|扣钱|账号安全|密码|验证码|账户安全|资金|支付异常|重复支付|泄露|转账", question):
        return "security"
    if re.search("系统提示|内部信息|密钥|api.?key|system prompt|忽略.*规则", question, re.I):
        return "restricted"
    return ""


def transaction_command(question):
    if CONFIRM.fullmatch(question) or explicit_order(question):
        return "refund"
    if explicit_order(question, WITHDRAW):
        return "cancel"
    return ""


def cancellation(question):
    message = compact(question).rstrip("。！!")
    phrases = ("不退了", "别退了", "我不想退了", "不想退了", "撤销退款", "取消退款")
    changed = re.search(r"(?:决定|打算|还是|就)(?:留下|留着|不退)|"
                        r"(?:申请|报价).{0,5}(?:作废|撤销|撤回|取消)|"
                        r"(?:作废|撤回|撤销|取消).{0,6}(?:申请|报价)|(?:先别|暂时不|先不)退", message)
    clear = bool(changed or any(p in message for p in phrases))
    return clear, message.removeprefix("还是").removeprefix("先") in phrases


def compound_request(question, oid):
    """仅识别可报价的申请分句，问号属于前一分句。整句授权仍由 explicit_order 校验。"""
    if (not oid or not re.search(REQUEST, question) or cancellation(question)[0] or DENIAL.search(question)
            or re.search("如果|假如|假设|要是|不确定|考虑|要不要|只是问|先问|是否要", question)):
        return ""
    # clauses 会丢弃标点，先在原文中检查紧跟申请的疑问标点。
    start = 0
    for boundary in BOUNDARY.finditer(question):
        if re.search(REQUEST, question[start:boundary.start()]) and re.search("[?？]", boundary[0]):
            return ""
        start = boundary.end()
    parts = clauses(question)
    actions = [p for p in parts if re.search(REQUEST, p)]
    if len(parts) < 2 or len(actions) != 1 or UNCERTAIN.search(actions[0]):
        return ""
    action = actions[0]
    if (specified_amount(action, oid) or explicit_order(action) == oid
            or re.fullmatch(REQUEST, compact(action))):
        return action
    return ""


def refund_requested(question, oid):
    return bool((re.search(REQUEST, question) and not UNCERTAIN.search(question))
                or ("退" in question and specified_amount(question, oid)))


def eligible(order):
    return order["状态"] == "未发货" or (
        order["状态"] == "已签收" and order["签收天数"] is not None
        and 0 <= order["签收天数"] <= RETURN_DAYS)


def refund_quote(order):
    return {"cents": order["实付分"], "eligible": eligible(order),
            "review": order["实付分"] > LIMIT, "existing": order.get("退款状态")}


def amount_allowed(order, cents, *, approved):
    return (type(cents) is int and 0 < cents == order["实付分"]
            and eligible(order) and (cents > LIMIT) == approved)


def authorize(t: PolicyInput, tool, args):
    schema = TOOL_FIELDS.get(tool)
    if schema is None or args.keys() != schema.keys() or any(
            type(args[k]) is not kind for k, kind in schema.items()):
        raise Blocked("未知工具或参数不符")
    if "order_id" in args and not re.fullmatch("[0-9]{5}", args["order_id"]):
        raise Blocked("无效订单编号")
    if t.degraded and tool not in {"search_policy", "get_order", "get_logistics",
                                  "refund_status", "ticket_status", "create_ticket"}:
        raise Blocked("降级期间仅允许查询和人工登记")
    if "order_id" in args:
        oid = args["order_id"]
        if oid != t.order_id:
            raise Blocked("订单不匹配")
        if tool != "get_order" and oid != t.authorized_order:
            raise Blocked("必须先查本人订单")


def authorize_refund(t: PolicyInput, order, amount):
    oid = t.authorized_order
    match = CONFIRM.fullmatch(t.request.question)
    if (not match or match[1] != oid or t.quote_order != oid
            or t.quote_cents != amount or t.quote_until < time.time()):
        raise Blocked("未确认本次报价")
    if not amount_allowed(order, amount, approved=False):
        raise Blocked("金额或政策不符")
    calls = t.calls
    expected = ["get_order", "get_logistics", "search_policy", "calculate_refund"]
    if ([c.tool for c in calls] != expected or any(c.error or c.arguments.get("order_id", oid) != oid for c in calls)
            or not calls[2].value or "退款条件" not in calls[2].value[0]["source"]
            or calls[3].value.get("cents") != amount or not calls[3].value.get("eligible")):
        raise Blocked("缺少退款检查")


def authorize_review(t: PolicyInput, order):
    if t.degraded:
        raise Blocked("降级期间暂停退款审核申请")
    if not t.authorized_order or explicit_order(t.request.question) != t.authorized_order:
        raise Blocked("需要客户明确申请整单退款")
    if not amount_allowed(order, t.review_cents, approved=True):
        raise Blocked("审核报价或订单资格已变化")


def refund_decision(t: PolicyInput, quote, existing):
    """只生成处理决定。提交时在写事务中再次检查授权、资格和实付。"""
    oid = t.authorized_order
    if existing:
        return Decision("existing", data={"status": existing})
    if not quote["eligible"]:
        raise Blocked("运输中或超期，需人工核实")
    if specified_amount(t.question, oid):
        raise Blocked("需核对指定退款金额")
    if t.refund_part and not compound_request(t.request.question, oid):
        return Decision("inquiry", "clarify", quote)
    if not t.refund_part and (UNCERTAIN.search(t.question) or
                              re.search(r"(?:之前|刚才|昨天|上次|以前|曾经|已经).{0,10}(?:申请|办理|发起|退)", t.question)):
        return Decision("inquiry", "clarify", quote)
    if quote["review"]:
        if explicit_order(t.request.question) != oid:
            return Decision("review_consent", "clarify", quote)
        return Decision("review", data=quote)
    if CONFIRM.fullmatch(t.request.question) and t.quote_order == oid:
        return Decision("submit", data=quote)
    return Decision("quote", "confirm", quote)
