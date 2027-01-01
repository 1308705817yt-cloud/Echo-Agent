"""已送达商品换货申请。"""
from typing import Literal

from .base import Change, Operation, ReplacementForm, Trial
from .trial import replacements


class ExchangeItems(ReplacementForm):
    action: Literal["exchange"]
    expected_status = "delivered"
    next_status = "exchange requested"


def prepare(ctx: Trial, req: ExchangeItems):
    chosen, variants, delta, diff, detail = replacements(ctx, req)
    ctx.order.update(exchange_items=[item["item_id"] for item in chosen],
                     exchange_new_items=[v["item_id"] for v in variants],
                     exchange_payment_method_id=ctx.method["id"], exchange_price_difference=delta / 100)
    return Change(detail, "换货申请已提交，" + diff + "，无需重新下单。", notify_return=True)


operation = Operation(ExchangeItems, "申请换货", ("Exchange delivered order",), prepare, chat=True, button="换货")
