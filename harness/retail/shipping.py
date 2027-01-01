"""订单收货地址，仅本地表单。"""
from typing import Literal

from .base import AddressField, Change, Operation, OrderForm, Trial
from .trial import set_address


class ChangeShipping(OrderForm):
    action: Literal["shipping"]
    expected_status = "pending"
    address: AddressField


def prepare(ctx: Trial, req: ChangeShipping):
    return Change(set_address(ctx.order, req.address), "订单收货地址已更新。")


operation = Operation(ChangeShipping, "修改收货地址", ("Modify pending order", "Order"), prepare)
