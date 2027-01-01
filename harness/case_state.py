"""第一版 Case State。仅重排已经获准的作答输入，不引入检索、推理或新的授权。"""
from .retrieval import order_ids

ASSUME = "用户给定条件（仅用于推演）"
SUPPORT = "内部核对材料（展示范围以用户原话为准）"
GAPS = ("本轮未取得结果", "未能核实的单号（不推断原因）", "尚未查询的单号",
        "业务状态来源", "数据范围", "查询范围")


def group_evidence(data, state):
    orders, policies = {}, []

    def add_order(item, period):
        orders.setdefault(item["订单号"], {}).setdefault(period, []).append(item)

    def add_policy(item, period):
        # 只合并同源、同文版本。保留每次出现的时期、时间和原句编号。
        source, text = item["来源"], item["正文"]
        occurrence = {"时期": period, **{k: v for k, v in item.items() if k not in ("来源", "正文")}}
        for doc in policies:
            if doc["来源"] == source and doc["正文"] == text:
                doc["记录"].append(occurrence)
                return
        policies.append({"来源": source, "正文": text, "记录": [occurrence]})

    for item in data.pop("业务记录"):
        if "订单号" in item:
            add_order(item, "本轮")
        else:
            state.setdefault("客户与商品查询", []).append(item)
    for item in data.pop("店铺资料"):
        add_policy(item, "本轮")
    for item in data.pop("历史查询结果", []):
        if item.get("tool") == "search_policy" and "正文" in item:
            add_policy(item, "历史")
        elif "订单号" in item:
            add_order(item, "历史")
        else:
            state.setdefault("其他历史查询", []).append(item)
    return orders, policies


def reorganize(packet):
    """在原句编号完成后生成视图。补查后从累积证据重建，原包仍可独立核对。"""
    data = dict(packet)
    state = {"问题": data.pop("问题")}
    for key in ("历史用户消息", "历史用户摘要"):
        if key in data:
            state[key] = data.pop(key)
    scope = dict(data.pop("回答范围"))
    limits = scope.pop("limits")
    orders, policies = group_evidence(data, state)
    drafts, tracking = [], []
    for item in data.pop("任务"):
        task = dict(item)
        core = {k: task.pop(k) for k in ("id", "required_answer", "answer_kind", ASSUME)}
        if "customer_choices" in task:
            core["客户办理选择原话（结合本轮问题复核）"] = task.pop("customer_choices")
        ids = order_ids(core["required_answer"] + "\n" + task.get("goal", ""))
        refs = [oid for oid in orders if oid in ids]
        if refs:
            core["任务文字提到的单号"] = refs
        drafts.append(core)
        tracking.append({"id": core["id"], **task})
    state["本轮所求"] = {"用户限定原话": limits, "任务草案": drafts}
    if orders:
        state["分单事实与历史快照"] = orders
    result = data.pop("程序核验结果", None)
    support = {"任务取证记录": tracking}
    if result:
        support["计算明细字段"] = scope.pop("fields")
        support["计算明细"] = result["rows"]
        state["已计算的部分"] = {"计算口径": scope, "汇总": result["totals"],
                                "符合本次计算条件的单号": result["matched"]}
    else:
        support["计划中的计算口径"] = scope
    if policies:
        state["可引用的店铺资料"] = policies
    gaps = {key: data.pop(key) for key in GAPS if key in data}
    if result:
        gaps["计算时未核实的部分"] = {k: v for k, v in result.items() if k not in ("rows", "matched", "totals")}
    if gaps:
        state["证据范围与缺口"] = gaps
    state[SUPPORT] = support
    state.update(data)
    return state
