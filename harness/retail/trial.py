"""供多个处理器复用的金额、商品与地址试算。所有修改仅作用于当前副本。"""
from ..common import Blocked
from ..retail_data import PAY, cents, refund_time


def original_id(order):
    return order.get("active_payment", order["payment_history"][0]["payment_method_id"])


def payment_origin(ctx):
    source = ctx.user["payment_methods"][original_id(ctx.order)]
    total = sum(cents(item["price"]) for item in ctx.order["items"])
    return source, total, refund_time(PAY[source["source"]])


def transfer(method, delta, history):
    """正值为扣款，负值为退款。所有比较使用分。"""
    if method["source"] == "gift_card":
        left = cents(method["balance"]) - delta
        if left < 0:
            raise Blocked("礼品卡余额不足")
        method["balance"] = left / 100
    if delta:
        history.append(dict(transaction_type="payment" if delta > 0 else "refund",
                            amount=abs(delta) / 100, payment_method_id=method["id"]))


def set_address(target, address):
    fields = target["address"] = address.model_dump()
    return "新地址 " + " ".join(fields[k] for k in ("country", "state", "city", "address1", "address2", "zip"))


def selected_items(order, lines):
    items = order["items"]
    if any(n > len(items) for n in lines):
        raise Blocked("请选择该订单中存在的商品行号")
    return [items[n - 1] for n in lines]


def replacement_allowed(item, row, variant):
    """候选列表与交易试算共用同一条规格准入规则。"""
    return (row["product"] == item["product_id"] and variant["available"]
            and variant["item_id"] != item["item_id"] and variant["options"] != item["options"])


def replacements(ctx, req):
    """先验证整组选项再计算差额，按用户给定的行号顺序配对，不替换原订单中的商品。"""
    chosen = selected_items(ctx.order, req.lines)
    variants, details = [], []
    delta = 0
    for n, item, code in zip(req.lines, chosen, req.replacements, strict=True):
        row, variant = ctx.sku(code)
        if not replacement_allowed(item, row, variant):
            raise Blocked("只能选择同一商品的其他在售规格")
        delta += cents(variant["price"]) - cents(item["price"])
        variants.append(variant)
        details.append(f"第{n}项 {item['name']} {ctx.sku(item['item_id'])[0]['code']} → "
                       f"{row['code']} {' / '.join(variant['options'].values())}")
    transfer(ctx.method, delta, ctx.order["payment_history"])
    diff = ("补付" if delta > 0 else "退回" if delta < 0 else "差价") + f" ¥{abs(delta)/100:.2f}"
    details.append(f"{req.payment} · {diff}。只能办理一次，请确认已包含所有要变更的商品。")
    return chosen, variants, delta, diff, "\n".join(details)
