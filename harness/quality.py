"""输出前核对访问范围、工具回执和计算结果，再给模型核实。"""

from . import order_query
from .retrieval import RETAIL_READS, NAMES, authorized_ids
from .state import Decision
from .repository import AfterSalesRepository


def consistent(t):
    state = t.execution
    ids = authorized_ids(t)
    if not set(state.targets) <= ids or len(set(state.targets)) != len(state.targets):
        return False
    for c in t.evidence.calls:
        if state.retail and c.tool in RETAIL_READS and c.queried_at:
            continue
        if c.tool not in NAMES or not c.queried_at:
            return False
        if c.tool != "search_policy" and c.arguments.get("order_id") not in ids:
            return False
    if not state.tasks:
        return False
    s = state.selection
    if not s:
        return state.scope["mode"] not in order_query.DIRECT and not (
            state.targets and order_query.required(state.scope))
    groups = [oid for key in ("matched", "excluded", "unavailable", "incomplete", "unread") for oid in s[key]]
    if sorted(groups) != sorted(state.targets):
        return False
    expected = [] if state.scope["mode"] == "totals" else s["matched"]
    if [row.get("单号") for row in s["rows"]] != expected:
        return False
    # 重放本轮只读快照，防止旧断点、混入其他任务的明细或过期汇总进入回答。
    return s == order_query.execute(t)


def validate(t):
    ok = consistent(t)
    t.trace.record(dict(stage="program_check", passed=ok))
    if not ok:
        return Decision("checked", "blocked", {"text": "查询结果与请求范围不一致，请重新查询。"})
    return "answer"


def check_receipts(db, t):
    """业务节点提交事务前对照同一连接上的回执，不让失败或错误的写入产生成功答复。"""
    repo = AfterSalesRepository(db)
    for c in t.evidence.calls:
        if c.error:
            continue
        if c.tool == "create_ticket":
            if (not c.value or c.value != t.business.ticket or
                    not repo.customer_case(t.request.owner, ticket=c.value)):
                raise RuntimeError("工单回执校验失败")
        elif c.tool == "request_refund":
            args = c.arguments
            row = repo.refund(args["order_id"], owner=t.request.owner)
            if (not row or c.value["cents"] != args["cents"] or row["cents"] != args["cents"]
                    or (c.value["created"] and row["source"] != t.id)):
                raise RuntimeError("退款回执校验失败")
    t.trace.record(dict(stage="program_check", passed=True))
    t.trace.record(dict(stage="response_path", method="business"))
