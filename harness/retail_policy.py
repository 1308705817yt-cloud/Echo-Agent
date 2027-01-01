"""按模型声明的业务限定零售政策来源。工作台能力与店铺原文分开呈现。"""
from .retail_data import PAY, STATUS, refund_time
from .retail.base import OrderForm
from .retail.registry import CHAT_FORMS, FORMS, OPERATIONS

# 章节归属只引用注册的快照标题，不从问题或正文推断。
LABELS = {key: op.label for key, op in OPERATIONS.items()}
SECTIONS = {key: op.sections for key, op in OPERATIONS.items()}
BACKGROUND = {"User", "Order", "Product", "Domain basic", "Generic action rules", "Retail agent policy"}


def available(tools):
    return (tools.store.retail and tools.record_reader is None
            and getattr(tools.kb, "retail_policy", False) is True
            and getattr(tools.kb, "available", True) is not False)


def changes_status(form):
    return (issubclass(form, OrderForm) and form.next_status is not None
            and form.next_status != form.expected_status)


def workbench(action):
    """仅说明已查业务的准入状态和仍需试算的条件，不传客户字段值。"""
    op = OPERATIONS[action]
    form = op.form
    facts = {"业务": LABELS[action], "入口": "我的订单与办理",
             "提交方式": "聊天或表单预览" if action in CHAT_FORMS else "仅表单预览",
             "试算时还需核验": [control.label for control in op.controls.values()]}
    if op.original_refund:
        facts["原路退款时效依据"] = "操作前实际扣款的渠道"
        facts["原支付渠道对应时效"] = {channel: refund_time(channel) for channel in PAY.values()}
    if issubclass(form, OrderForm):
        target = form.next_status or form.expected_status
        facts.update(作用对象="选定订单", 所需状态=STATUS[form.expected_status], 成功后状态=STATUS[target])
        if changes_status(form):
            facts["再次办理"] = "成功后状态不再符合该业务前提"
        else:
            facts["再次办理"] = "按当前状态和条件重新校验，工作台无独立次数上限"
    else:
        facts.update(作用对象="当前客户资料", 再次办理="按当前条件重新校验，工作台无独立次数上限")
    return facts


def passages(kb, action):
    """一次只取指定业务的完整相关小节，保持每个工具最多三段的上限。"""
    titles = SECTIONS[action]
    selected = [doc for doc in kb.docs if doc.metadata["title"] in titles]
    selected.sort(key=lambda doc: titles.index(doc.metadata["title"]))
    return [dict(source=d.metadata["source"], text=d.page_content, position=d.metadata["position"])
            for d in selected[:3]]


def annotate(data, calls):
    """依据编号只在当前回答内有效，历史快照和通用说明不能证明本轮业务的限制。"""
    hits = {}
    for call in calls:
        action = call.arguments.get("business")
        if call.tool == "search_policy" and not call.error and action in SECTIONS and call.value:
            hits.setdefault(action, set()).update((x["source"], x["text"]) for x in call.value)
    scopes = {}
    for i, action in enumerate(hits, 1):
        scopes[action] = {"工作台": workbench(action), "工作台编号": f"W{i}", "适用条款": [],
                          "次数标记": "once" if changes_status(FORMS[action]) else "recheck"}
    for i, item in enumerate(data["店铺资料"], 1):
        title = item["来源"].partition(" · ")[2]
        item["条款编号"] = ref = f"R{i}"
        applies = [key for key, titles in SECTIONS.items() if title in titles]
        if title in BACKGROUND or not applies:
            item["适用业务"] = "背景资料，不能单独确定具体业务限制"
            continue
        item["适用业务"] = applies
        for key in applies:
            if (item["来源"], item["正文"]) in hits.get(key, ()):
                scopes[key]["适用条款"].append(ref)
    if scopes:
        data["本轮业务核对"] = scopes
        if any(OPERATIONS[key].original_refund for key in scopes):
            # 只投影本轮已获准的订单，不从客户可选支付方式或历史快照猜测原渠道。
            for row in data["业务记录"]:
                if row["tool"] != "get_order":
                    continue
                info = row["记录"]
                channel = info.get("支付渠道")
                if channel in PAY.values() and info.get("支付方式"):
                    row["如取消或改付成功，原款退回"] = {
                        "原支付方式": info["支付方式"], "原渠道": channel, "时效": refund_time(channel)}


def check_basis(scopes, reviews, quoted=(), documents=()):
    """只校验可核实的结构和状态边界。自然语言是否忠实仍需模型核对。"""
    if not reviews:
        return "missing_review"
    used = set()
    for review in reviews:
        action = review["business"]
        if action not in scopes or action in used:
            return "wrong_business"
        used.add(action)
        allowed = scopes[action]
        work = allowed["工作台编号"]
        sources = review["basis"]
        if not sources or set(sources) - {work, *allowed["适用条款"]}:
            return "wrong_source"
        frequency = review["frequency"]
        if frequency != "omit" and frequency != allowed["次数标记"]:
            return "wrong_frequency"
    # 逐字引用也必须来自所核对业务的本轮条款。旧 S 编号和无关业务不能绕过范围检查。
    if quoted:
        refs = {ref for key in used for ref in scopes[key]["适用条款"]}
        supported = {sentence for doc in documents if isinstance(doc["正文"], dict)
                     and any(hit.get("条款编号") in refs for hit in doc["记录"]) for sentence in doc["正文"]}
        if set(quoted) - supported:
            return "wrong_quote"
    return None
