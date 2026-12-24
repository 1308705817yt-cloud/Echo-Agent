"""只读订单 MCP，传输使用 stdio。用户由启动方固定。"""
import asyncio
import sys
import os
from contextlib import closing
from functools import lru_cache

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP

from .orders import get_order, get_logistics, eligible, Blocked
from . import aftersales, operations
from .knowledge import Knowledge
from .privacy import redact
from .store import Store

server = FastMCP("demo-orders")


@server.tool()
def lookup_order(order_id: str) -> dict:
    """按订单编号查询演示客户 Alice 的订单，禁止跨用户查询。"""
    return read_order(order_id, lambda _,order: order)


def read_order(order_id, operation):
    store = Store(os.getenv("HARNESS_DB", ".harness/service.sqlite"))
    with closing(store.db):
        try:
            order = get_order(store.db, "alice", order_id)
            return operation(store, order)
        except Blocked:
            return {"错误":"订单不可访问"}


@server.tool()
def query_logistics(order_id: str) -> dict:
    """查询演示客户本人的物流状态。"""
    return read_order(order_id, lambda s,_: get_logistics(s.db,"alice",order_id))


@server.tool()
def calculate_refund(order_id: str) -> dict:
    """读取整单退款资格，不创建报价、审核或支付记录。"""
    def quote(store, order):
        return {"eligible":eligible(order) and not order.get("退款状态"),
                "paid_cents":order["实付分"], "review":order["实付分"]>aftersales.LIMIT,
                "status":order.get("退款状态","")}
    return read_order(order_id, quote)


@server.tool()
def query_refund_status(order_id: str) -> dict:
    """查看本人的退款及审批进度。"""
    return read_order(order_id, lambda s,_: aftersales.lookup(s,"alice",oid=order_id,refund=True))


@server.tool()
def query_ticket(ticket: str) -> dict:
    """按工单编号查看本人处理记录。"""
    if not ticket.strip():
        return {}
    store = Store(os.getenv("HARNESS_DB", ".harness/service.sqlite"))
    with closing(store.db):
        return aftersales.lookup(store, "alice", ticket=ticket)


@lru_cache(maxsize=1)
def index():
    return Knowledge()


@server.tool()
def search_policy(question: str) -> list[dict]:
    """检索售后政策及可核对的资料来源。"""
    return index().search(redact(question))


@server.tool()
def analyze_workload(agents: int = 3) -> dict:
    """本地模拟值班负荷，只提供汇总数，不返回工单、客户或订单明细。"""
    if not 1 <= agents <= 8:
        return {"错误":"坐席须为 1 至 8 人"}
    store = Store(os.getenv("HARNESS_DB", ".harness/service.sqlite"))
    with closing(store.db):
        data = operations.dashboard(store, agents=agents)
        return {k:data[k] for k in ("capacity","warning","overdue","claimed_open","resolution_overdue")}


@server.tool()
def forecast_sla_risk(agents: int = 3) -> dict:
    """按模拟队列和历史耗时测算新增超时风险及增派方案。"""
    result = analyze_workload(agents)
    return result.get("capacity", result)


async def lookup(order_id):
    params = StdioServerParameters(
        command=sys.executable, args=["-B", "-X", "utf8", "-m", "harness.mcp_orders"],
        env={"HARNESS_DB": os.getenv("HARNESS_DB", ".harness/service.sqlite")})
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as client:
            await client.initialize()
            result = await client.call_tool("lookup_order", {"order_id": order_id})
            return result.content[0].text


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(asyncio.run(lookup(sys.argv[1])))
    else:
        server.run(transport="stdio")
