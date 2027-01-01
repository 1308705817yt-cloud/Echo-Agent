"""从本轮获准工具记录建立上下文。内部任务状态不作为用户事实送入答复。"""
import re

from . import retail_policy
from .case_state import ASSUME
from .dialogue import context
from .evidence_plan import candidates
from .privacy import redact
from .retrieval import QueryIndex, remaining_reads


def lookup_context(tools, t):
    raw = redact(t.request.question)
    data = {"问题": raw, **context(t.business.memory)}
    if t.question != t.request.question:
        data["当前会话补充的关联"] = redact(t.question)
    offered = candidates(t, raw)
    if offered:
        data["本轮可用 get_order 尝试核验的候选编号（含义待判断，不代表存在或归属）"] = offered
    data["剩余查询次数"] = remaining_reads(t)
    data["资料语言"] = getattr(tools.kb, "language", "无政策库")
    if t.execution.retail:
        data["数据范围"] = "τ² 中文零售，已核验当前客户。仅使用本库政策，时间为上海时区。支付方式 P 编号，规格 S 编号，单号五位。"
    if tools.record_reader is not None:
        data["数据范围"] = "外部只读订单，无本店审批和退款状态工具，不适用本店资格试算。"
    return data


def premises(raw, spans):
    """保留脱敏后本轮提问内的连续原文，不接纳模型补写、历史推断或指令。"""
    return list(dict.fromkeys(s.strip() for s in spans
                              if 0 < len(s.strip()) <= 200 and s.strip() in raw
                              and "[已隐藏]" not in s))


def packet(tools, t, *, record_sources=True):
    data = lookup_context(tools, t)
    data.update(QueryIndex(t.evidence.calls).evidence())
    if t.execution.scoped_policy and retail_policy.available(tools):
        retail_policy.annotate(data, t.evidence.calls)
        scopes = data.get("本轮业务核对")
        if scopes and record_sources:
            sources = {d["条款编号"]: d["来源"] for d in data["店铺资料"]}
            t.trace.record(dict(stage="policy_sources", sources=sources, scopes=scopes))
    scope = t.execution.scope
    if scope:
        data["回答范围"] = scope
    result = t.execution.selection
    if result:
        data["程序核验结果"] = {key:val for key,val in result.items() if key!="excluded"}
    if data["业务记录"]:
        data["查询范围"] = "仅返回当前客户有权访问的订单。"
    records = [*data["业务记录"], *data.get("历史查询结果", [])]
    if any(x["tool"] == "get_status" or "退款状态" in x.get("记录", {}) for x in records):
        data["业务状态来源"] = "店内售后系统，仅能核实店内处理进度。没有接入第三方账户、流水或外部机构的系统。"
    unread = list(dict.fromkeys(oid for task in t.execution.lookup_tasks for oid in task["unread"]))
    if unread:
        data["尚未查询的单号"] = unread
    extra = t.execution.supplement
    if extra:
        data["补查执行情况（返回不等于充分）"] = extra.get("results", {})
        if extra.get("feedback"):
            data["补查处理说明"] = extra["feedback"]
    data["任务"] = []
    for task in t.execution.tasks:
        item = {k: task[k] for k in ("id", "goal", "required_answer", "unread")}
        if task.get("customer_choices"):
            item["customer_choices"] = task["customer_choices"]
        item["answer_kind"] = task.get("answer_kind", "待复核")
        if task.get("feedback"):
            item["查询处理说明"] = task["feedback"]
        if task.get("results"):
            item["查询执行情况（返回不等于充分）"] = task["results"]
        if task["deferred"]:
            item["未执行的附加查询（不代表整单未查）"] = [
                {"工具": q["tool"], "单号": q["argument"]} for q in task["deferred"]]
        item[ASSUME] = task["assumptions"]
        data["任务"].append(item)
    return data


def index_sentences(data):
    """只给本次请求内的公开资料编号。不改会话快照、订单、用户原话或业务回执。"""
    index, seen = {}, {}
    for key in ("店铺资料", "历史查询结果"):
        if key not in data:
            continue
        rows = []
        for row in data[key]:
            if key == "历史查询结果" and row.get("tool") != "search_policy":
                rows.append(row)
                continue
            if not row.get("正文") or not row.get("来源"):
                rows.append(row)
                continue
            # 保留整句内的条件、否定、数值及单位。仅区分句界，绝不按关键词过滤。
            lines = {}
            for part in re.split(r"(?<=[。！？])|(?<=[.!?])(?=\s)|\n+", row["正文"]):
                sentence = part.strip()
                if not sentence:
                    continue
                identity = row["来源"], sentence
                ref = seen.setdefault(identity, "S" + str(len(seen) + 1))
                index[ref] = identity
                lines[ref] = sentence
            rows.append({**row, "正文": lines})
        data[key] = rows
    return index
