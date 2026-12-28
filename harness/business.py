"""模拟业务边界。模型没有写入权限，写入只接受程序生成的参数。"""
import time
from copy import deepcopy
from datetime import datetime, timezone

from . import aftersales
from .common import Blocked, FieldMissing, ToolError, ToolStatus, uid
from .learning import rerank
from .orders import get_order, get_logistics
from .state import PolicyInput, Turn, ToolResult
from .policy import authorize, authorize_refund, refund_quote
from .tickets import TicketRequest, open_ticket
from .topics import classify_topic, ticket_product, ticket_topic


class Tools:
    def __init__(self, store, kb):
        self.store, self.kb = store, kb
        self.record_reader = None  # 仅独立实验可注入按客户隔离的只读数据源

    @property
    def record_reader(self):
        return self._reader

    @record_reader.setter
    def record_reader(self, reader):
        self._reader = reader
        # 外部只读数据源按绑定实例隔离，防止相同别名跨数据源复用。
        self.query_scope = "local" if reader is None else uid()

    def rank(self, t, hits):
        ranked, assisted = rerank(self.store, t.request.owner, classify_topic(t.intent, t.plan.read_topics, t.query), hits)
        if assisted:
            t.execution.assisted = True
            t.trace.record({"stage": "experience", "source": "feedback"})
        return ranked

    @staticmethod
    def _record(t, result, stamp, ms):
        t.evidence.calls.append(deepcopy(result))
        t.trace.tool(dict(timestamp=stamp, session_id=t.request.sid, tool=result.tool,
                          arguments=result.arguments, status=result.status.value, ms=round(ms, 2),
                          **({"error": result.error} if result.error else {"result": result.value})))

    def call(self, t: Turn, tool, **args):
        if self.store.retail and tool in ("request_refund","calculate_refund"):
            raise Blocked("零售变更请使用当前订单的办理工具")
        if len(t.evidence.calls) >= t.execution.tool_limit:
            raise Blocked("工具调用已达上限")
        start = time.perf_counter()
        timestamp = datetime.now(timezone.utc).isoformat()
        result, error, status = None, "", ToolStatus.SUCCESS
        try:
            policy = t.policy_input(include_checks=tool == "request_refund")
            authorize(policy, tool, args)
            if tool == "create_ticket":
                subject = ticket_topic(t.plan, t.query, t.evidence.coverage, t.understanding)
                product = ticket_product(t.business.authorized_order, t.query)
                learning_topic = classify_topic(t.intent, t.plan.read_topics, t.query) if t.execution.learn else ""
                request = TicketRequest(t.id, policy, t.intent, args["reason"], t.question, subject,
                                        product, t.business.emotion, t.business.priority, learning_topic)
                receipt = open_ticket(self.store, request)
                t.business.appended = receipt.appended
                if receipt.assisted:
                    t.execution.assisted = True
                    t.trace.record({"stage": "experience", "source": "staff"})
                result = receipt.key
            else:
                result = self._execute(policy, t.id, tool, args)
                if tool == "get_order":
                    t.business.bind_order(args["order_id"])
            return result
        except Blocked as exc:
            error, status = str(exc) or exc.public, exc.status
            raise
        except Exception:
            error, status = ToolError.public, ToolError.status
            raise ToolError(error) from None
        finally:
            self._record(t, ToolResult(tool, args, result, error, status=status),
                         timestamp, (time.perf_counter()-start)*1000)

    def _execute(self, policy: PolicyInput, turn_id, tool, args):
        owner = policy.request.owner
        if tool == "search_policy":
            return self.kb.search(args["question"])
        if tool == "get_user":
            return self.store.profile(owner)
        if tool == "ticket_status":
            return aftersales.lookup(self.store, owner, ticket=args["ticket"])
        oid = args["order_id"]
        if tool == "get_order":
            with self.store.lock:
                return get_order(self.store.db, owner, oid)
        if tool == "refund_status":
            return aftersales.lookup(self.store, owner, oid=oid, refund=True)
        if tool == "get_logistics":
            with self.store.lock:
                result = get_logistics(self.store.db, owner, oid)
            if not isinstance(result, dict):
                raise FieldMissing("物流不可用")
            return result
        with self.store.lock:
            order = get_order(self.store.db, owner, oid)
        if tool == "calculate_refund":
            return refund_quote(order)
        if tool == "request_refund":
            amount = args["cents"]
            authorize_refund(policy, order, amount)
            with self.store.transaction() as db:
                return aftersales.submit(db, owner, oid, amount, turn_id)
        raise Blocked("未知工具")

    def resolve(self, ticket, decision, note=""):
        return aftersales.decide(self.store, ticket, decision, note)
