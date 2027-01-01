"""零售办理契约。按业务区分输入，模型仅可见订单操作，不包含地址表单。"""
from typing import Annotated, Union

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from .common import Blocked
from .retail.base import Address, Form, Line, Lines, OrderForm, Payment, ReplacementForm, Variant
from .retail.registry import CHAT_FORMS, FORMS, OPERATIONS
from .retail.address import ChangeAddress
from .retail.cancel import CancelOrder
from .retail.exchange import ExchangeItems
from .retail.modify import ModifyItems
from .retail.payment import ChangePayment
from .retail.return_items import ReturnItems
from .retail.shipping import ChangeShipping

# HTTP 和本地持久化请求共用同一判别联合，注册表是唯一的类型清单。
RetailRequest = Annotated[Union[tuple(FORMS.values())], Field(discriminator="action")]
REQUEST = TypeAdapter(RetailRequest)
CHAT_FIELDS = set().union(*(form.model_fields for form in CHAT_FORMS.values()))
LINE_SELECTION = TypeAdapter(Lines, config=ConfigDict(strict=True))


def validate_request(data):
    """Python 调用和持久化的请求也必须通过与 HTTP 表单相同的校验。"""
    try:
        return REQUEST.validate_python(data)
    except ValidationError as exc:
        raise Blocked("办理参数不完整或不符合当前业务要求，请重新核对") from exc


def discover(t, *, only=None):
    """只依据当轮成功的工具调用发现业务。查询政策永远不能授予办理权限。"""
    state = t.execution
    if not (state.retail and state.allow_proposal and state.branch == "operation"):
        return ()
    records = [c for c in t.evidence.calls if not c.error and c.value]
    statuses = {c.value.get("原始状态") for c in records if c.tool == "get_order"
                and c.value.get("单号") and c.value["单号"] == c.arguments.get("order_id")}
    requested = {c.arguments["business"] for c in records
                 if c.tool == "search_policy" and c.arguments.get("business")}
    return tuple(key for key, form in CHAT_FORMS.items()
                 if (only is None or key == only) and (not requested or key in requested)
                 and form.expected_status in statuses)


def chat_schema(only=None, *, actions=None):
    """每次仅生成选中的表单，不将完整 HTTP 契约或地址字段发送给模型。"""
    branches = []
    for action, form in CHAT_FORMS.items():
        if (only is not None and action != only) or (actions is not None and action not in actions):
            continue
        op = OPERATIONS[action]
        schema = form.model_json_schema()
        schema.pop("title", None)
        fields = schema.pop("properties")
        fields.pop("action")
        for field in fields.values():
            field.pop("title", None)
        fields["order_id"].update(pattern="^[0-9]{5}$", description="本轮已查明的五位订单号")
        for name, control in op.controls.items():
            description = control.label
            if control.kind == "choice":
                description += "，" + "、".join(f"{k} 对应{v}" for k, v in control.options)
            elif control.kind == "payment":
                description += "，使用客户选定的本人 P 编号"
            elif control.kind == "replacements":
                fields[name]["items"]["pattern"] = "^S[0-9]{4}$"
                description += "，与所选行号顺序一致的 S 编号"
            fields[name]["description"] = description
        schema["description"] = op.label
        schema["properties"] = {"action": {"type": "string", "enum": [action]}, **fields}
        branches.append(schema)
    if not branches:
        raise ValueError("未选中可用的聊天业务")
    return {"type": "object", "oneOf": branches}


class DraftError(ValueError):
    """诊断仅含协议字段名。仅在已查明订单且其余字段有效时允许补齐缺项。"""

    def __init__(self, code, fields=(), fixed=None):
        super().__init__(code)
        self.code = code
        self.fields = sorted(set(fields))
        self.fixed = fixed

    def clarification(self):
        if self.code == "whole_order":
            return "这项操作会影响整笔订单，不能只办理部分商品。您要办理整单吗？"
        labels = {"order_id": "订单号"}
        for op in OPERATIONS.values():
            for key, control in op.controls.items():
                suffix = "（" + "或".join(dict(control.options).values()) + "）" if control.options else ""
                labels[key] = control.label + suffix
        details = "、".join(labels[k] for k in self.fields if k in labels)
        return "未生成确认单，请核对" + (details or "办理类型和所需信息") + "。"


def checked_draft(raw, t, *, only=None):
    """按指定业务校验聊天草稿。任何额外指令都不能随草稿进入写节点。"""
    if not isinstance(raw, dict) or not isinstance(raw.get("action"), str):
        raise DraftError("invalid_action")
    form = CHAT_FORMS.get(raw["action"])
    if form is None or raw.keys() - CHAT_FIELDS:
        raise DraftError("unexpected_fields")
    order = next((c.value for c in t.evidence.calls if c.tool == "get_order" and not c.error
                  and c.arguments.get("order_id") == raw.get("order_id")), None)
    if not order or order.get("单号") != raw.get("order_id"):
        raise DraftError("unverified_order", ["order_id"])
    if raw["action"] not in discover(t, only=only):
        raise DraftError("changed_selection")
    if order.get("原始状态") != form.expected_status:
        raise DraftError("invalid_status")
    unused = raw.keys() - form.model_fields.keys()
    # 非严格客户端可能为整单操作附带行号。不能静默丢掉用户限定的范围。
    if "lines" in unused and raw["lines"] != []:
        try:
            lines = LINE_SELECTION.validate_python(raw["lines"])
        except ValidationError as exc:
            raise DraftError("invalid", ["lines"]) from exc
        if sorted(lines) != [item["行号"] for item in order.get("明细", [])]:
            raise DraftError("whole_order")
    draft = {key: value for key, value in raw.items() if key not in unused}
    try:
        request = form.model_validate(draft)
    except ValidationError as exc:
        issues = exc.errors(include_input=False, include_context=False, include_url=False)
        fields = [e["loc"][0] for e in issues if e["loc"] and e["loc"][0] in form.model_fields]
        missing = all(e["type"] == "missing" for e in issues)
        fixed = draft if missing and order.get("原始状态") == form.expected_status else None
        raise DraftError("missing" if missing else "invalid", fields, fixed) from exc
    if any(not code.startswith("S") for code in getattr(request, "replacements", ())):
        raise DraftError("invalid", ["replacements"])
    if unused:
        t.trace.record(dict(stage="transaction_fields_ignored", fields=sorted(unused)))
    return request
