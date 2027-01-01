"""账户默认地址，仅本地表单。"""
from typing import Literal

from .base import AddressField, Change, Form, Operation, Trial
from .trial import set_address


class ChangeAddress(Form):
    action: Literal["address"]
    address: AddressField


def prepare(ctx: Trial, req: ChangeAddress):
    return Change(set_address(ctx.user, req.address), "默认地址已更新，不影响已有订单。")


operation = Operation(ChangeAddress, "修改默认地址", ("User",), prepare)
