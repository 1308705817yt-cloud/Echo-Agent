"""从本轮获准字段执行订单投影、筛选和统计。没有自由表达式或模型生成的 SQL。"""
from datetime import date
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import operator

ORDER = {"下单时间": "下单时间", "商品": "商品", "状态": "状态", "实付": "实付元", "币种": "币种",
         "件数": "件数", "签收天数": "签收天数", "支付方式": "支付方式", "支付渠道": "支付渠道",
         "原支付": "原支付元"}
SHIPPING = {"物流状态": "物流状态", "承运商": "快递公司", "运单号": "快递单号", "物流动态": "最新物流",
            "包裹数": "包裹数", "运单号尾号": "运单号尾号",
            "预计送达": "预计送达时间", "交接时间": "交接承运商时间", "送达时间": "实际送达时间"}
SERVICE = {"审核进度": "审核进度", "退款进度": "退款进度", "退款金额": "退款金额元", "工单进度": "工单进度"}
DATES = {"下单时间", "交接时间", "送达时间", "预计送达"}
DURATIONS = ("运输天数", "提前天数")
FIELDS = ("单号", *ORDER, *SHIPPING, *DURATIONS, *SERVICE)
TOTALS = {"订单数": "单号", "总件数": "件数", "实付合计": "实付", "平均每单实付": "实付",
          "平均每件实付": "实付", "退款合计": "退款金额"}
SORTS = {"无": None, **{field + mode: field for field in ("实付", *DURATIONS)
                       for mode in ("升序", "降序", "最大值含并列", "最小值含并列")}}
COMPARE = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "lte": operator.le,
           "gt": operator.gt, "gte": operator.ge}
MONEY = {"实付", "原支付", "退款金额"}
NUMBERS = MONEY | {"件数", "包裹数", *DURATIONS, "签收天数"}
DIRECT = ("rows", "ids", "totals")


def required(scope):
    fields = set(scope["fields"])
    fields.update(f["field"] for f in scope["filters"])
    fields.update(TOTALS[k] for k in scope["aggregates"])
    if "平均每件实付" in scope["aggregates"]:
        fields.add("件数")
    if SORTS[scope["sort"]]:
        fields.add(SORTS[scope["sort"]])
    return fields


def tools_for(scope):
    fields = required(scope)
    tools = []
    if fields & set(ORDER):
        tools.append("get_order")
    if fields & (set(SHIPPING) | set(DURATIONS)):
        tools.append("get_logistics")
    if fields & set(SERVICE):
        tools.append("get_status")
    return tools or ["get_order"]


def number(value):
    try:
        n = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("无效数值") from None
    if not n.is_finite() or n.copy_abs() >= 10**15 or not -6 <= n.as_tuple().exponent <= 15:
        raise ValueError("数值越界")
    return n


def calendar_day(value):
    """在来源标明的本地日历上比较日期。不能识别的时间保留为未知。"""
    text = str(value)
    if len(text) < 10 or (len(text) > 10 and text[10] not in ("T", " ")):
        raise ValueError("需要日历日期")
    return date.fromisoformat(text[:10])


def predicate(f):
    name, op, value = f["field"], f["op"], f["value"].strip()
    if not value or len(value) > 100:
        raise ValueError("无效筛选值")
    if name in NUMBERS:
        value = number(value)
    elif name in DATES:
        if len(value) != 10:
            raise ValueError("日期筛选只支持 YYYY-MM-DD")
        value = calendar_day(value)
    elif op == "contains" and name == "商品":
        return lambda row: any(value in str(item) for item in (
            row[name] if isinstance(row[name], list) else [row[name]]))
    elif op not in ("eq","ne"):
        raise ValueError("无效字段比较")
    if op not in COMPARE:
        raise ValueError("无效运算")
    def compare(row):
        item = row[name]
        if name in DATES:
            item = calendar_day(item)
        if isinstance(item, list):
            return (value in item) == (op == "eq")
        return COMPARE[op](item, value)
    return compare


def valid(scope):
    try:
        for item in scope["filters"]:
            predicate(item)
    except ValueError:
        return False
    if scope["mode"] == "rows":
        return bool(scope["fields"])
    return scope["mode"] != "totals" or bool(scope["aggregates"])


def collect_rows(t):
    rows = {}
    for call in t.evidence.calls:
        if call.error or call.tool not in ("get_order", "get_logistics", "get_status"):
            continue
        oid = call.arguments["order_id"]
        row = rows.setdefault(oid, {"单号": oid})
        data = call.value
        keys = {"get_order": ORDER, "get_logistics": SHIPPING, "get_status": SERVICE}[call.tool]
        for field, key in keys.items():
            if data.get(key) not in (None, "", []):
                row[field] = data[key]
        if call.tool == "get_order":
            if "实付元" in data:
                row["币种"] = "CNY"
            elif "支付总额" in data:
                row["实付"] = data["支付总额"]
            if "商品" not in row and data.get("商品类别"):
                row["商品"] = data["商品类别"]
        elif call.tool == "get_status" and "退款金额元" in data:
            row["币种"] = "CNY"
        elif call.tool == "get_logistics":
            if not row.get("物流状态") and data.get("最新物流"):
                row["物流状态"] = data["最新物流"]
            for name, start, end in (("运输天数", "交接时间", "送达时间"), ("提前天数", "送达时间", "预计送达")):
                if start in row and end in row:
                    try:
                        days = (calendar_day(row[end]) - calendar_day(row[start])).days
                    except ValueError:
                        continue
                    if name != "运输天数" or days >= 0:
                        row[name] = days
    for row in rows.values():
        for name in NUMBERS.intersection(row):
            try:
                value = number(row[name])
                if name in MONEY and not row.get("币种"):
                    raise ValueError("缺币种")
                row[name] = value
            except ValueError:
                del row[name]
    return rows


def money(n, currency):
    unit = "元" if currency == "CNY" else " " + currency
    return format(n.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "f") + unit


def present(row, field):
    v = row[field]
    if field in MONEY:
        return money(v, row["币种"])
    if isinstance(v, list):
        return "、".join(map(str, v))
    return str(v)


def total(name, rows):
    if name == "订单数":
        return f"{len(rows)} 笔"
    field = TOTALS[name]
    if not rows or any(field not in row for row in rows):
        return None
    value = sum(row[field] for row in rows)
    if name == "总件数":
        return f"{value} 件"
    currencies = {row["币种"] for row in rows}
    if len(currencies) != 1:
        return None
    if name == "平均每单实付":
        value /= len(rows)
    if name == "平均每件实付":
        if any(row.get("件数", 0) <= 0 for row in rows):
            return None
        value /= sum(row["件数"] for row in rows)
    return money(value, currencies.pop())


def conditions(filters):
    """等值集合取并集，范围和排除条件取交集。缺少判断字段时保留未知。"""
    groups = {}
    for index, f in enumerate(filters):
        key = (f["field"], None if f["op"] == "eq" else index)
        groups.setdefault(key, []).append(predicate(f))
    return [(field, group) for (field, _), group in groups.items()]


def matches(row, field, tests):
    if field not in row:
        return None
    try:
        return any(test(row) for test in tests)
    except ValueError:
        return None


def execute(t):
    scope = t.execution.scope
    tests = conditions(scope["filters"])
    rows = collect_rows(t)
    selected, unavailable, skipped, incomplete = [], [], [], []
    tasks = getattr(t.execution, "lookup_tasks", t.execution.tasks)
    unread = {i for task in tasks for i in task["unread"]}
    sort = SORTS[scope["sort"]]
    # 只有先明确币种时，才能将同一个金额阈值应用到跨币种结果集。
    selected_currencies = {f["value"] for f in scope["filters"] if f["field"] == "币种" and f["op"] == "eq"}
    mixed = (any(f["field"] in MONEY for f in scope["filters"])
             and len(selected_currencies) != 1
             and len({r["币种"] for r in rows.values() if "币种" in r}) > 1)
    for oid in t.execution.targets:
        row = rows.get(oid)
        if row is None:
            if oid not in unread:
                unavailable.append(oid)
            continue
        if mixed:
            incomplete.append(oid)
            continue
        results = [matches(row, field, group) for field, group in tests]
        if False in results:
            skipped.append(oid)
        elif None in results:
            incomplete.append(oid)
        else:
            selected.append(row)
    issues = ["金额筛选需要指定币种。"] if mixed else []
    if sort and selected:
        extrema = scope["sort"].endswith("含并列")
        missing = any(sort not in r for r in selected)
        currencies = {r.get("币种") for r in selected if sort in r} if sort in MONEY else set()
        if missing or len(currencies) > 1:
            issues.append("缺少排序字段" if missing else "不同币种不能直接排序")
            if extrema:
                # 无法判定极值，不能把所有候选当成并列第一。
                incomplete.extend(r["单号"] for r in selected)
                selected = []
        elif extrema:
            choose = max if scope["sort"].endswith("最大值含并列") else min
            value = choose(r[sort] for r in selected)
            skipped.extend(r["单号"] for r in selected if r[sort] != value)
            selected = [r for r in selected if r[sort] == value]
        else:
            selected.sort(key=lambda r: r[sort], reverse=scope["sort"].endswith("降序"))
    partial = bool(unread or unavailable or incomplete)
    if partial:
        issues.append("筛选、排序及汇总仅覆盖已核实的部分，无法代表全部目标订单。")
    fields = [x for x in scope["fields"] if x != "单号"]
    projected = []
    if scope["mode"] != "totals":
        for row in selected:
            projected.append({"单号": row["单号"], **{
                f: present(row,f) if f in row else "未核实" for f in fields}})
    if any("未核实" in row.values() for row in projected):
        issues.append("部分字段未核实。")
    totals = {}
    if not selected and skipped and not partial and "订单数" in scope["aggregates"]:
        totals["订单数"] = total("订单数", [])
    if selected:
        for name in scope["aggregates"]:
            value = total(name, selected)
            if value is None:
                issues.append(name + "无法计算，请核实所需字段和币种")
            else:
                totals[name] = value
    return dict(rows=projected, totals=totals, matched=[r["单号"] for r in selected],
                excluded=skipped, unread=sorted(unread), unavailable=unavailable, incomplete=incomplete, issues=issues)


def render_selection(scope, result):
    """只把已核对的结构化结果转换为客户文案，不接收模型生成的文本。"""
    partial = any(result[key] for key in ("unread", "unavailable", "incomplete"))
    issues = result["issues"]
    lines = []
    if scope["mode"] == "ids" or scope["mode"] == "rows" and scope["fields"] == ["单号"]:
        if result["matched"]:
            lines.append("、".join(result["matched"]))
    elif scope["mode"] == "rows":
        fields = [field for field in scope["fields"] if field != "单号"]
        for row in result["rows"]:
            values = [f"{field}：{row[field]}" for field in fields]
            # 多行需要标记归属；单行如果不要求单号，不额外输出。
            if len(result["rows"]) > 1 or "单号" in scope["fields"]:
                values.insert(0, "单号：" + row["单号"])
            lines.append("；".join(values))
    # 统计只显示用户要求的指标；缺值不能补成 0。
    for key in scope["aggregates"]:
        if key in result["totals"]:
            lines.append(f"{key}：{result['totals'][key]}")
        elif result["matched"]:
            lines.append(f"{key}：未核实")
    if not result["matched"]:
        if partial:
            lines.append("暂时无法确认是否有符合条件的订单。")
        elif not lines:
            lines.append("未找到符合条件的订单。")
    if partial and result["matched"]:
        lines.append("以上仅为已核实的结果，部分订单未核实。")
    lines.extend(issue for issue in issues if not issue.startswith("筛选、排序及汇总仅覆盖"))
    return "\n".join(line for line in lines if line), bool(partial or issues)
