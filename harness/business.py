"""模拟业务边界。模型没有写入权限，写入只接受程序生成的参数。"""
import time
from copy import deepcopy
from datetime import datetime, timezone

from . import aftersales
from .common import Blocked, ToolError, uid
from .dialogue import check_access
from .state import ToolResult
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

    def active_session(self, owner, sid):
        return self.store.retail and bool(self.store.rows(
            "SELECT 1 FROM retail_sessions WHERE owner=? AND sid=? AND expires>?", owner, sid, time.time()))

    def service_scope(self, t, route, no_writes):
        """只决定本轮可申请的服务。不能凭一个布尔值生成提案或提交工单。"""
        if not t.execution.retail or not self.store.retail or self.record_reader is not None:
            return None, "readonly_source"
        if no_writes is True:
            return None, "user_restriction"
        if route == "operation":
            return "propose", "transaction_request"
        if route == "support":
            return "handoff", "support_request"
        # 普通咨询沿用已有人工核实路径。缺省时不允许自动升级为工单。
        if route in ("knowledge", "order", "complex") and no_writes is False:
            return "handoff", "assisted_review"
        return None, "inquiry"

    def can_submit(self, t, action):
        """在写节点的事务内重新核验会话、数据源、请求范围以及当前记录归属。"""
        state = t.execution
        if not state.retail or self.record_reader is not None:
            return False
        if action == "propose":
            allowed = state.branch == "operation" and state.allow_proposal and bool(state.retail_request)
        elif action == "handoff":
            allowed = (state.branch in ("knowledge", "order", "complex", "support")
                       and not t.plan.decline_handoff and bool(t.business.reason)
                       and len(t.evidence.calls) < state.tool_limit)
        else:
            return False
        return allowed and self.active_session(t.request.owner, t.request.sid) and check_access(self, t)

    @staticmethod
    def _record(t, result, stamp, ms):
        t.evidence.calls.append(deepcopy(result))
        t.trace.tool(dict(timestamp=stamp, session_id=t.request.sid, tool=result.tool,
                          arguments=result.arguments, status=result.status.value, ms=round(ms, 2),
                          **({"error": result.error} if result.error else {"result": result.value})))

    def create_ticket(self, t):
        """客服图唯一的直接写工具。模型无权选择客户、工单归属或金额。"""
        if not self.can_submit(t, "handoff"):
            t.execution.partial = ""
            raise Blocked("当前无法创建工单")
        start = time.perf_counter()
        stamp = datetime.now(timezone.utc).isoformat()
        b = t.business
        args = {"reason": b.reason}
        try:
            request = TicketRequest(t.id, t.request, b.authorized_order, t.intent, b.reason, t.question,
                                    ticket_topic(t.plan, t.question), ticket_product(b.authorized_order, t.question),
                                    b.emotion, b.priority,
                                    classify_topic(t.intent, (), t.question) if t.execution.learn else "")
            receipt = open_ticket(self.store, request)
        except Exception as exc:
            failure = exc if isinstance(exc, Blocked) else ToolError("工单提交失败")
            result = ToolResult("create_ticket", args, error=failure.public, status=failure.status)
            self._record(t, result, stamp, (time.perf_counter()-start)*1000)
            if failure is exc:
                raise
            raise failure from exc
        b.ticket = b.memory["ticket"] = receipt.key
        if receipt.assisted:
            t.execution.assisted = True
            t.trace.record({"stage": "experience", "source": "staff"})
        self._record(t, ToolResult("create_ticket", args, receipt.key), stamp, (time.perf_counter()-start)*1000)

    def resolve(self, ticket, decision, note=""):
        return aftersales.decide(self.store, ticket, decision, note)
