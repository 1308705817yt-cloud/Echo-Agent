"""模拟业务边界。模型没有写入权限，写入只接受程序生成的参数。"""
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import aftersales
from .aftersales import LIMIT
from .orders import Blocked, eligible, get_order, get_logistics
from .store import uid

CONFIRM = re.compile(r"确认退款\s*([0-9]{5})")


@dataclass
class Turn:
    owner: str
    sid: str
    question: str
    memory: dict
    version: str
    id: str = field(default_factory=uid)
    trace: list = field(default_factory=list)
    intent: str = "unknown"
    emotion: str = "normal"
    priority: str = "normal"
    outcome: str = "resolved"
    degraded: bool = False
    order_id: str = ""
    authorized_order: str = ""
    reason: str = ""
    ticket: str = ""
    answer: str = ""
    sources: list = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    done: bool = False
    review_cents: int = 0
    ticket_ref: str = ""
    inference: list = field(default_factory=list)
    parts: list = field(default_factory=list)
    read_topics: list[str] | None = None  # None 表示未收到结构化计划
    decline_handoff: bool = False
    learn: bool = True
    refund_part: str = ""
    preference: str = "标准"
    route: list = field(default_factory=list)
    focus: str = ""
    excluded: list = field(default_factory=list)

    @property
    def query(self):
        return self.focus or self.question

    def degrade(self):
        self.degraded = True
        self.learn = False
        self.pending = {}
        self.memory.pop("pending", None)
        if self.memory.get("awaiting") == "refund":
            self.memory.pop("awaiting")


TOOL_FIELDS = {
    "search_policy": {"question": str}, "get_user": {}, "create_ticket": {"reason": str},
    "ticket_status": {"ticket": str}, "get_order": {"order_id": str},
    "get_logistics": {"order_id": str}, "refund_status": {"order_id": str},
    "calculate_refund": {"order_id": str}, "request_refund": {"order_id": str, "cents": int},
}


class Tools:
    def __init__(self, store, kb):
        self.store, self.kb = store, kb

    def call(self, t, tool, **args):
        if len(t.trace) >= getattr(getattr(t, "run", None), "tool_limit", 16):
            raise Blocked("工具调用已达上限")
        start = time.perf_counter()
        event = {"timestamp": datetime.now(timezone.utc).isoformat(), "session_id": t.sid,
                 "tool": tool, "arguments": args}
        try:
            result = self.execute(t, tool, **args)
            event["result"] = result
            return result
        except Blocked as exc:
            event["error"] = str(exc)
            raise
        except Exception:
            event["error"] = "工具异常"
            raise Blocked("工具异常") from None
        finally:
            event["ms"] = round((time.perf_counter()-start)*1000, 2)
            t.trace.append(event)

    def execute(self, t, tool, **args):
        schema = TOOL_FIELDS.get(tool)
        if schema is None or args.keys() != schema.keys() or any(
                type(args[k]) is not kind for k, kind in schema.items()):
            raise Blocked("未知工具或参数不符")
        if "order_id" in args and not re.fullmatch("[0-9]{5}", args["order_id"]):
            raise Blocked("无效订单编号")
        if t.degraded and tool not in {"search_policy", "get_order", "get_logistics",
                                      "refund_status", "ticket_status", "create_ticket"}:
            raise Blocked("降级期间仅允许查询和人工登记")
        if tool == "search_policy":
            return self.kb.search(args["question"])
        if tool == "get_user":
            return self.store.profile(t.owner)
        if tool == "create_ticket":
            return self.store.open_ticket(t, args["reason"])
        if tool == "ticket_status":
            return aftersales.lookup(self.store, t.owner, ticket=args["ticket"])
        oid = args["order_id"]
        if oid != t.order_id:
            raise Blocked("订单不匹配")
        if tool == "get_order":
            with self.store.lock:
                order = get_order(self.store.db, t.owner, oid)
            t.authorized_order = oid
            t.memory["order_id"] = oid
            previous = t.memory.get("recent_orders", [])
            t.memory["recent_orders"] = [oid, *(x for x in previous if x != oid)][:4]
            return order
        if not oid or oid != t.authorized_order:
            raise Blocked("必须先查本人订单")
        if tool == "refund_status":
            return aftersales.lookup(self.store, t.owner, oid=oid, refund=True)
        with self.store.lock:
            order = get_order(self.store.db, t.owner, oid)
        if tool == "get_logistics":
            with self.store.lock:
                result = get_logistics(self.store.db, t.owner, oid)
            if not isinstance(result, dict):
                raise Blocked("物流不可用")
            return result
        if tool == "calculate_refund":
            return {"cents": order["实付分"], "eligible": eligible(order),
                    "review": order["实付分"] > LIMIT}
        if tool == "request_refund":
            amount = args["cents"]
            match = CONFIRM.fullmatch(t.question)
            if not match or match[1] != oid or t.pending.get("order_id") != oid \
                    or t.pending.get("cents") != amount or t.pending.get("until", 0) < time.time():
                raise Blocked("未确认本次报价")
            if type(amount) is not int or not 0 < amount == order["实付分"] <= LIMIT or not eligible(order):
                raise Blocked("金额或政策不符")
            before = [e for e in t.trace if "result" in e]
            expected = ["get_order", "get_logistics", "search_policy", "calculate_refund"]
            if [e["tool"] for e in before] != expected or any(
                e["arguments"].get("order_id", oid) != oid for e in before
            ) or not before[2]["result"] or "退款条件" not in before[2]["result"][0]["source"]:
                raise Blocked("缺少退款检查")
            with self.store.transaction() as db:
                return aftersales.submit(db, t.owner, oid, amount, t.id)
        raise Blocked("未知工具")

    def resolve(self, ticket, decision, note=""):
        return aftersales.decide(self.store, ticket, decision, note)
