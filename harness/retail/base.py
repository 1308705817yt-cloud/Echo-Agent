"""业务共用的严格表单、字段展示信息和试算接口。"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, ClassVar, Literal, get_args, get_origin

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from ..common import Blocked
from ..retail_data import STATUS


@dataclass(frozen=True, slots=True)
class Control:
    """用于生成本地表单和模型字段说明，不改变 HTTP 参数契约。"""
    kind: Literal["address", "choice", "lines", "replacements", "payment"]
    label: str
    options: tuple[tuple[str, str], ...] = ()


class Form(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True,
                              revalidate_instances="always")


class Address(Form):
    address1: str = Field(min_length=1, max_length=120)
    address2: str = Field(default="", max_length=120)
    city: str = Field(min_length=1, max_length=50)
    state: str = Field(min_length=1, max_length=50)
    country: str = Field(min_length=1, max_length=50)
    zip: str = Field(min_length=1, max_length=16)


def unique_lines(lines):
    if len(lines) != len(set(lines)):
        raise ValueError("商品行号不能重复")
    return lines


AddressField = Annotated[Address, Control("address", "地址")]
Line = Annotated[int, Field(ge=1)]
Lines = Annotated[list[Line], Field(min_length=1, max_length=20, json_schema_extra={"uniqueItems": True}),
                  AfterValidator(unique_lines), Control("lines", "商品行号")]
Payment = Annotated[str, Field(pattern=r"^P[1-9][0-9]*$", max_length=64), Control("payment", "支付或退款方式")]
Variant = Annotated[str, Field(pattern=r"^(S[0-9]{4}|[0-9]{10})$")]


class OrderForm(Form):
    expected_status: ClassVar[str]
    next_status: ClassVar[str | None] = None
    order_id: str = Field(pattern=r"^([0-9]{5}|#W[0-9]{7})$")

    def check_status(self, actual):
        if actual != self.expected_status:
            raise Blocked(f"仅限{STATUS[self.expected_status]}订单，当前为{STATUS[actual]}")


class ReplacementForm(OrderForm):
    lines: Lines
    replacements: Annotated[list[Variant], Control("replacements", "每行对应的同一商品其他在售规格")] = Field(
        min_length=1, max_length=20)
    payment: Payment

    @field_validator("replacements")
    @classmethod
    def match_lines(cls, codes, info):
        if "lines" in info.data and len(codes) != len(info.data["lines"]):
            raise ValueError("每件商品都需要选择一个替换规格")
        return codes


@dataclass(slots=True)
class Trial:
    """当前身份下的独立副本。业务处理器只得到查规格的函数，不持有连接或提交权限。"""
    user: dict
    order: dict | None
    sku: Callable[[str], tuple]
    method: dict | None = None


@dataclass(frozen=True, slots=True)
class Change:
    detail: str
    message: str
    refund: int | None = None
    immediate: bool = False
    notify_return: bool = False


@dataclass(frozen=True, slots=True)
class Operation:
    form: type[Form]
    label: str
    sections: tuple[str, ...]
    prepare: Callable[[Trial, Form], Change]
    chat: bool = False
    button: str = ""
    button_order: int = 0
    original_refund: bool = False
    # 参数依次为候选方式、原方式、候选渠道。空串表示可以选择，金额等条件仍在试算时检查。
    payment_error: Callable[[str, str, str], str] | None = None

    @property
    def key(self):
        field = self.form.model_fields.get("action")
        if not field or get_origin(field.annotation) is not Literal or not field.is_required():
            raise ValueError(f"业务缺少固定的 action 字段 {self.form.__name__}")
        name, = get_args(field.annotation)
        return name

    @property
    def order_bound(self):
        return issubclass(self.form, OrderForm)

    @property
    def controls(self):
        fields = {}
        for key, field in self.form.model_fields.items():
            if key in ("action", "order_id"):
                continue
            control, = (x for x in field.metadata if isinstance(x, Control))
            fields[key] = control
        return fields

    @property
    def choices(self):
        return {k: dict(c.options) for k, c in self.controls.items() if c.kind == "choice"}
