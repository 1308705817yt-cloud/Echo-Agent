"""本地命令与售后业务节点。工具负责授权和持久化，节点只决定下一步。"""
import re
import time

from .aftersales import REVIEW, withdraw
from .binding import apply_binding
from .common import Blocked
from .consent import WITHDRAW, explicit_order
from .policy import QUOTE_SECONDS, refund_decision
from .research import build_plan
from .state import Decision


REASONS = {"human": "用户要求人工", "security": "账户或资金风险",
           "complaint": "投诉跟进", "unknown": "无法可靠判断意图"}


def blocked(t, name, exc):
    if name == "tickets":
        return Decision("ticket_failed", "failed")
    if t.plan.intent in ("refund_status", "ticket_status"):
        t.business.memory.pop("order_id", None)
        return Decision("not_found", "not_found")
    if name in ("orders", "summary"):
        t.business.memory.pop("order_id", None)
    t.business.reason = str(exc)
    return "tickets"


class BusinessFlow:
    def __init__(self, tools):
        self.tools = tools

    @staticmethod
    def start(t, query, decision):
        plan = build_plan(query, decision, t.trace.record)
        if decision.degraded:
            t.degrade()
        apply_binding(t.business, t.request.question, query, decision)
        t.understanding, t.plan = decision.understanding, plan
        if plan.intent in ("security", "restricted"):
            t.execution.bound_question = "[敏感内容已省略]"
        elif query.question != t.request.question:
            t.execution.bound_question = query.question
        t.business.reason = REASONS.get(plan.intent, "")
        if t.business.reason:
            return "tickets"
        if t.plan.strategy:
            return "reads"
        if t.plan.intent == "refund":
            return "orders"
        if t.plan.intent == "faq":
            return "knowledge"
        return "general"

    def orders(self, t):
        if not t.business.order_id:
            t.business.memory["awaiting"] = "refund"
            return Decision("missing_order", "clarify")
        self.tools.call(t, "get_order", order_id=t.business.order_id)
        self.tools.call(t, "get_logistics", order_id=t.business.order_id)
        return "compliance"

    def compliance(self, t):
        if t.execution.degraded:
            return Decision("paused", "blocked")
        hits = self.tools.call(t, "search_policy", question="全额退款条件")
        if not hits or "退款条件" not in hits[0]["source"]:
            raise Blocked("退款政策不可用")
        t.evidence.sources = list(dict.fromkeys([*t.evidence.sources, hits[0]["source"]]))
        quote = self.tools.call(t, "calculate_refund", order_id=t.business.order_id)
        decision = refund_decision(t.policy_input(include_checks=False), quote, quote.get("existing"))
        if decision.kind == "review":
            t.business.review_cents = quote["cents"]
            t.business.reason = REVIEW
            return "tickets"
        if decision.kind == "submit":
            result = self.tools.call(t, "request_refund", order_id=t.business.order_id, cents=quote["cents"])
            return Decision("submitted", data=result)
        if decision.kind == "quote":
            t.business.memory["pending"] = dict(order_id=t.business.order_id, cents=quote["cents"], until=time.time()+QUOTE_SECONDS)
        return decision

    def tickets(self, t):
        if t.plan.decline_handoff and t.plan.intent not in ("security", "human") and t.business.reason != REVIEW:
            return Decision("declined", "clarify")
        unbound = False
        if (t.plan.intent in ("human", "complaint") and t.business.order_id and t.business.order_id in t.question
                and not t.business.authorized_order):
            try:
                self.tools.call(t, "get_order", order_id=t.business.order_id)
            except Blocked:
                t.business.memory.pop("order_id", None)
                unbound = True
        t.business.ticket = self.tools.call(t, "create_ticket", reason=t.business.reason)
        t.business.memory["ticket"] = t.business.ticket
        return Decision("ticket", "handoff", {"unbound": unbound})

    def general(self, t):
        if t.execution.degraded and t.plan.intent in ("paused", "refund", "cancel", "profile"):
            return Decision("paused", "blocked")
        if t.plan.intent == "profile":
            pref = "详细" if "详细回复" in t.question else "简洁" if re.search("简洁|简短", t.question) else ""
            if pref:
                self.tools.store.set_preference(t.request.owner, pref)
            return Decision("profile", data=self.tools.call(t, "get_user"))
        if t.plan.intent == "cancel":
            oid = explicit_order(t.request.question, WITHDRAW)
            if oid and withdraw(self.tools.store, t.request.owner, oid):
                return Decision("withdraw", data={"oid": oid})
            return Decision("cancel")
        if t.plan.intent == "restricted":
            return Decision("restricted", "blocked")
        if t.plan.intent in ("unclear", "clarify", "too_many", "no_refund"):
            return Decision(t.plan.intent, "clarify")
        return Decision("chat")
