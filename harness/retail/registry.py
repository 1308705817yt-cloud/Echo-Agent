"""唯一显式注册入口。只接受随项目发布的模块，启动时检查契约。"""
from types import MappingProxyType
from typing import Literal, get_args, get_origin

from ..retail_data import STATUS
from . import address, cancel, exchange, modify, payment, return_items, shipping
from .base import Address, Lines, ReplacementForm


def check_controls(op):
    fields = op.controls
    if op.payment_error is not None and ("payment" not in fields or not callable(op.payment_error)):
        raise ValueError(f"支付规则与字段不匹配 {op.key}")
    for name, control in fields.items():
        field = op.form.model_fields[name]
        if not control.label or not field.is_required():
            raise ValueError(f"缺少字段说明或要求 {op.key}.{name}")
        if control.kind == "choice":
            values = tuple(key for key, _ in control.options)
            if (not values or get_origin(field.annotation) is not Literal
                    or values != get_args(field.annotation) or any(not label for _, label in control.options)):
                raise ValueError(f"枚举选项不匹配 {op.key}.{name}")
        elif control.kind == "address":
            if op.chat or field.annotation is not Address:
                raise ValueError(f"地址仅允许使用本地地址表单 {op.key}.{name}")
        elif not op.order_bound or name != control.kind or control.kind not in ("lines", "replacements", "payment"):
            raise ValueError(f"不支持的订单控件 {op.key}.{name}")
        elif control.kind == "lines" and field.annotation != get_args(Lines)[0]:
            raise ValueError(f"商品行必须使用行号列表 {op.key}")
        elif control.kind == "payment" and field.annotation is not str:
            raise ValueError(f"支付编号必须为字符串 {op.key}")
        elif control.kind == "replacements" and not issubclass(op.form, ReplacementForm):
            raise ValueError(f"替换规格必须与商品行配对 {op.key}")


def register(*operations):
    result = {}
    for op in operations:
        key = op.key
        if not isinstance(key, str) or not key or key in result or not op.label or not op.sections or not callable(op.prepare):
            raise ValueError(f"重复或不完整的业务声明 {key}")
        if op.chat and not op.order_bound:
            raise ValueError(f"聊天仅可声明订单业务 {key}")
        if op.order_bound and (op.form.expected_status not in STATUS or
                               op.form.next_status is not None and op.form.next_status not in STATUS):
            raise ValueError(f"未注册的订单状态 {key}")
        check_controls(op)
        result[key] = op
    return MappingProxyType(result)


OPERATIONS = register(cancel.operation, payment.operation, modify.operation, return_items.operation,
                      exchange.operation, shipping.operation, address.operation)
FORMS = MappingProxyType({key: op.form for key, op in OPERATIONS.items()})
CHAT_FORMS = MappingProxyType({key: op.form for key, op in OPERATIONS.items() if op.chat})
