"""模拟业务边界。模型没有写入权限，写入只接受程序生成的参数。"""
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone

from . import aftersales
from .common import Blocked
from .learning import rerank
from .orders import get_order, get_logistics
from .state import PolicyInput, Turn, ToolResult
from .policy import authorize, authorize_refund, refund_quote
from .tickets import TicketRequest, open_ticket
from .topics import classify_topic, ticket_product, ticket_topic


class Tools:
    def __init__(self, store, kb):
        self.store, self.kb = store, kb

    def rank(self, t, hits):
        ranked, assisted = rerank(self.store, t.request.owner, classify_topic(t.intent, t.plan.read_topics, t.query), hits)
        if assisted:
            t.execution.assisted = True
            t.trace.record({"stage": "experience", "source": "feedback"})
        return ranked

    def call(self, t: Turn, tool, **args):
        if len(t.evidence.calls) >= t.execution.tool_limit:
            raise Blocked("工具调用已达上限")
        start = time.perf_counter()
        timestamp = datetime.now(timezone.utc).isoformat()
        result, error = None, ""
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
            error = str(exc)
            raise
        except Exception:
            error = "工具异常"
            raise Blocked(error) from None
        finally:
            t.evidence.calls.append(ToolResult(tool, deepcopy(args), deepcopy(result), error))
            t.trace.tool(dict(timestamp=timestamp, session_id=t.request.sid, tool=tool, arguments=args,
                              ms=round((time.perf_counter()-start)*1000, 2),
                              **({"error": error} if error else {"result": result})))

    def search_many(self, t, questions):
        """只并发执行知识检索。主线程核对预算、授权并按请求顺序记录返回值。"""
        if len(t.evidence.calls) + len(questions) > t.execution.tool_limit:
            raise Blocked("工具调用已达上限")
        policy = t.policy_input(include_checks=False)
        for question in questions:
            authorize(policy, "search_policy", {"question": question})

        def search(question):
            start = time.perf_counter()
            stamp = datetime.now(timezone.utc).isoformat()
            args = {"question": question}
            try:
                if t.plan.strategy == "dialogue" and hasattr(self.kb, "candidates"):
                    value = self.kb.candidates(question)
                else:
                    value = self._execute(policy, t.id, "search_policy", args)
                result = ToolResult("search_policy", args, deepcopy(value))
            except Exception:
                result = ToolResult("search_policy", args, error="工具异常")
            return result, stamp, round((time.perf_counter()-start)*1000, 2)

        with ThreadPoolExecutor(max_workers=min(4, len(questions))) as pool:
            for result, stamp, ms in pool.map(search, questions):
                t.evidence.calls.append(result)
                t.trace.tool(dict(timestamp=stamp, session_id=t.request.sid, tool=result.tool,
                                  arguments=result.arguments, ms=ms,
                                  **({"error": result.error} if result.error else {"result": result.value})))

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
        with self.store.lock:
            order = get_order(self.store.db, owner, oid)
        if tool == "get_logistics":
            with self.store.lock:
                result = get_logistics(self.store.db, owner, oid)
            if not isinstance(result, dict):
                raise Blocked("物流不可用")
            return result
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
