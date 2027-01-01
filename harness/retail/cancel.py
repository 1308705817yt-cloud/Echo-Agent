"""整单取消。"""
from typing import Annotated, Literal

from ..retail_data import REASONS, methods
from .base import Change, Control, Operation, OrderForm, Trial
from .trial import payment_origin, transfer


class CancelOrder(OrderForm):
    action: Literal["cancel"]
    expected_status = "pending"
    next_status = "cancelled"
    reason: Annotated[Literal[*REASONS], Control("choice", "取消原因", tuple(REASONS.items()))]


def prepare(ctx: Trial, req: CancelOrder):
    source, total, timing = payment_origin(ctx)
    ctx.order["cancel_reason"] = req.reason
    transfer(source, -total, ctx.order["payment_history"])
    origin = next(k for k, v in methods(ctx.user).items() if v["id"] == source["id"])
    return Change(f"{REASONS[req.reason]} · 原路退回至 {origin} ¥{total/100:.2f}，{timing}",
                  f"订单已取消，模拟退款 ¥{total/100:.2f}，{timing}。",
                  refund=total, immediate=source["source"] == "gift_card")


operation = Operation(CancelOrder, "取消订单", ("Cancel pending order",), prepare, chat=True, original_refund=True)
