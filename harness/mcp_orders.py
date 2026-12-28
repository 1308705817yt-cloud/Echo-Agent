"""只读订单 MCP，传输使用 stdio。用户由启动方固定。"""
import asyncio
import sys
import os
from contextlib import closing
from functools import lru_cache

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp import FastMCP

from .common import Blocked
from . import retail_data
from .orders import get_order, get_logistics
from .policy import refund_quote
from . import aftersales, operations
from .knowledge import Knowledge
from .privacy import redact
from .store import Store

server = FastMCP("retail-orders")


@server.tool()
def lookup_order(order_id: str) -> dict:
    """按订单编号查询已核验的模拟客户 的订单，禁止跨用户查询。"""
    return read_order(order_id, lambda store, owner, oid: retail_data.details(store.db,owner,oid) if store.retail else get_order(store.db, owner, oid))


def principal(store):
    if not store.retail:
        return "alice"
    return retail_data.identify(store.db,email=os.getenv("HARNESS_RETAIL_EMAIL",""))


def read_order(order_id, operation):
    # 每个读取函数在自己的查询中检查客户归属，进度查询不能回退到最近一单。
    if not order_id:
        return {"错误": "订单不可访问"}
    store = Store(os.getenv("HARNESS_DB", ".harness/retail.sqlite"))
    with closing(store.db):
        try:
            return operation(store, principal(store), order_id)
        except Blocked:
            return {"错误":"订单不可访问"}


@server.tool()
def query_logistics(order_id: str) -> dict:
    """查询当前客户本人的物流状态。"""
    return read_order(order_id, lambda store, owner, oid: retail_data.read(store.db,owner,"get_logistics",oid) if store.retail else get_logistics(store.db, owner, oid))


@server.tool()
def calculate_refund(order_id: str) -> dict:
    """读取整单退款资格，不创建报价、审核或支付记录。"""
    def quote(store, owner, oid):
        if store.retail:
            row = retail_data.details(store.db,owner,oid)
            return dict(status=row["状态"],can_cancel=row["原始状态"]=="pending",
                        can_return=row["原始状态"]=="delivered",paid=row["实付元"])
        data = refund_quote(get_order(store.db, owner, oid))
        return {"eligible": data["eligible"] and not data["existing"],
                "paid_cents": data["cents"], "review": data["review"],
                "status": data["existing"] or ""}
    return read_order(order_id, quote)


@server.tool()
def query_refund_status(order_id: str) -> dict:
    """查看本人的退款及审批进度。"""
    return read_order(order_id, lambda store, owner, oid: retail_data.read(store.db,owner,"get_status",oid) if store.retail else aftersales.lookup(store, owner, oid=oid, refund=True))


@server.tool()
def query_ticket(ticket: str) -> dict:
    """按工单编号查看本人处理记录。"""
    if not ticket.strip():
        return {}
    store = Store(os.getenv("HARNESS_DB", ".harness/retail.sqlite"))
    with closing(store.db):
        try:
            return aftersales.lookup(store, principal(store), ticket=ticket)
        except Blocked:
            return {}


@lru_cache(maxsize=1)
def index():
    return Knowledge()


@server.tool()
def search_policy(question: str) -> list[dict]:
    """检索售后政策及可核对的资料来源。"""
    return index().search(redact(question))


@server.tool()
def inspect_after_sales() -> dict:
    """仅汇总售后异常，不返回客户、订单或工单明细。"""
    store = Store(os.getenv("HARNESS_DB", ".harness/retail.sqlite"))
    with closing(store.db):
        data = operations.dashboard(store)
        return {k: data[k] for k in ("warning", "overdue", "claimed_open", "resolution_overdue")}


async def lookup(order_id):
    params = StdioServerParameters(
        command=sys.executable, args=["-B", "-X", "utf8", "-m", "harness.mcp_orders"],
        env={"HARNESS_RETAIL_EMAIL":os.getenv("HARNESS_RETAIL_EMAIL",""),"HARNESS_DB": os.getenv("HARNESS_DB", ".harness/retail.sqlite")})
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
