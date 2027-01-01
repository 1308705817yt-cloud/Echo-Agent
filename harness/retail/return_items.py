"""已送达商品退货申请。"""
from typing import Literal

from ..retail_data import cents
from .base import Change, Lines, Operation, OrderForm, Payment, Trial
from .trial import selected_items


class ReturnItems(OrderForm):
    action: Literal["return"]
    expected_status = "delivered"
    next_status = "return requested"
    lines: Lines
    payment: Payment


def payment_error(candidate, original, channel):
    if candidate != original and channel != "gift_card":
        return "退货只支持原支付方式或已有礼品卡"
    return ""


def prepare(ctx: Trial, req: ReturnItems):
    chosen = selected_items(ctx.order, req.lines)
    amount = sum(cents(item["price"]) for item in chosen)
    ctx.order.update(return_items=[item["item_id"] for item in chosen], return_payment_method_id=ctx.method["id"])
    lines = "、".join(f"第{n}项 {item['name']} {ctx.sku(item['item_id'])[0]['code']}"
                     for n, item in zip(req.lines, chosen))
    return Change(f"{lines}\n申请退回 ¥{amount/100:.2f} 至 {req.payment}，本次仅提交申请",
                  "已申请退货，尚未退款。", notify_return=True)


operation = Operation(ReturnItems, "申请退货", ("Return delivered order",), prepare,
                      chat=True, button="退货", payment_error=payment_error)
