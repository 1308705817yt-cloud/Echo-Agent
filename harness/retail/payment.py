"""更换订单支付方式。"""
from typing import Literal

from .base import Change, Operation, OrderForm, Payment, Trial
from .trial import payment_origin, transfer


class ChangePayment(OrderForm):
    action: Literal["payment"]
    expected_status = "pending"
    payment: Payment


def payment_error(candidate, original, channel):
    return "新支付方式必须不同于当前方式" if candidate == original else ""


def prepare(ctx: Trial, req: ChangePayment):
    source, total, timing = payment_origin(ctx)
    history = ctx.order["payment_history"]
    transfer(ctx.method, total, history)
    transfer(source, -total, history)
    ctx.order["active_payment"] = ctx.method["id"]
    return Change(f"改用 {req.payment} 支付 ¥{total/100:.2f}，原款{timing}", f"支付方式已更新，原款{timing}。")


operation = Operation(ChangePayment, "更换支付方式", ("Modify payment", "Modify pending order"), prepare,
                      chat=True, button_order=1, original_refund=True, payment_error=payment_error)
