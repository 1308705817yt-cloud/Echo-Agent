"""仅向已登录的本地工作台返回当前对象可展示的操作和表单。"""
from ..retail_data import PAY, methods
from .base import Address
from .registry import OPERATIONS
from .trial import original_id, replacement_allowed

ADDRESS_LABELS = {"country": "国家", "state": "省份", "city": "城市", "address1": "详细地址",
                  "address2": "地址补充", "zip": "邮编"}


def address_inputs():
    schema = Address.model_json_schema()
    return [dict(name=key, label=label, required=key in schema["required"],
                 maxLength=schema["properties"][key]["maxLength"])
            for key, label in ADDRESS_LABELS.items()]


def payment_choices(op, order, user):
    original = original_id(order)
    return {key: key + " " + PAY[m["source"]] for key, m in methods(user).items()
            if not op.payment_error or not op.payment_error(m["id"], original, m["source"])}


def replacement_choices(order, load_skus):
    catalog, choices = {}, {}
    for number, item in enumerate(order["items"], 1):
        product = item["product_id"]
        if product not in catalog:
            catalog[product] = load_skus(product)
        choices[str(number)] = [
            dict(规格号=row["code"], 选项=v["options"], 单价元=v["price"])
            for row, v in catalog[product] if replacement_allowed(item, row, v)]
    return choices


def describe(op, order, user, load_skus):
    """字段的校验仍以提交时的强类型请求和试算为准。"""
    fields = []
    controls = op.controls
    for name, control in controls.items():
        field = dict(name=name, label=control.label, kind=control.kind)
        if control.kind == "choice":
            field.update(kind="select", options=dict(control.options))
        elif control.kind == "payment":
            field.update(kind="select", options=payment_choices(op, order, user))
        elif control.kind == "address":
            field["inputs"] = address_inputs()
        elif control.kind == "lines" and "replacements" in controls:
            field["paired"] = "replacements"
            if load_skus:
                field["options"] = replacement_choices(order, load_skus)
        elif control.kind == "replacements":
            continue  # 与行选择器共同提交，确保两组值逐行对应。
        fields.append(field)
    return dict(action=op.key, label=op.button or op.label, fields=fields)


def available_forms(user, order=None, *, action=None, load_skus=None):
    return [describe(op, order, user, load_skus if action else None)
            for op in sorted(OPERATIONS.values(), key=lambda op: op.button_order)
            if (action is None or op.key == action) and op.order_bound == (order is not None)
            and (order is None or op.form.expected_status == order["status"])]
