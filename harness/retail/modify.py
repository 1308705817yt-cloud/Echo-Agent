"""待处理订单的商品规格变更。"""
from typing import Literal

from .base import Change, Operation, ReplacementForm, Trial
from .trial import replacements


class ModifyItems(ReplacementForm):
    action: Literal["modify"]
    expected_status = "pending"
    next_status = "pending (items modifed)"


def prepare(ctx: Trial, req: ModifyItems):
    chosen, variants, _, diff, detail = replacements(ctx, req)
    for item, variant in zip(chosen, variants, strict=True):
        item.update(item_id=variant["item_id"], options=variant["options"], price=variant["price"])
    return Change(detail + "修改后不可再次修改或取消。", "商品规格已更新，" + diff + "。")


operation = Operation(ModifyItems, "修改商品规格", ("Modify items", "Modify pending order"), prepare,
                      chat=True, button_order=2)
