"""履约巡检。调查器只能看到已发生的结果和匿名分组，不能读取生成器参数或未来批次。"""
import math
import json
from collections import defaultdict
from .state import ExecutionState, ModelContext, Trace
from .runtime import token_limit

from .common import Blocked


def detect(now, past):
    if now["n"] < 50 or past["n"] < 400:
        return None
    p = (past["events"]+1)/(past["n"]+2)
    threshold = max(.045, 3*math.sqrt(p*(1-p)*(1/now["n"]+1/past["n"])))
    if now["rate"]-past["rate"] < threshold:
        return None
    return dict(current=now, baseline=past, threshold=round(threshold,4))


def breakdown(current, base, dimension, within, summarize):
    def grouped(rows):
        result = defaultdict(list)
        for row in rows:
            if not within or all(row[k]==v for k,v in within.items()):
                result[row[dimension]].append(row)
        return result
    before, after = grouped(base), grouped(current)
    rows = []
    for name, group in after.items():
        x, y = summarize(group), summarize(before[name])
        if x["n"] < 10 or y["n"] < 25:
            continue
        excess = x["events"]-x["n"]*y["rate"]
        rows.append(dict(target={**(within or {}), dimension:name}, current=x, baseline=y,
                         excess=round(excess,2), lift=round(x["rate"]-y["rate"],4),
                         delay_lift=round(x["delays"]/x["n"]-y["delays"]/y["n"],4)))
    return sorted(rows, key=lambda row: -row["excess"])


def next_probe(model, signal, trace, choices, constraints, context, dimensions, task):
    """每轮只允许从可执行的查询和已验证过的证据编号中选一个。"""
    schema = {"type":"function","function":{"name":"investigate",
              "description":"下一步调查或选择已有证据作为重点关注对象",
              "parameters":{"type":"object","properties":{"choice":{"type":"string","enum":choices}},
                            "required":["choice"],"additionalProperties":False}}}
    msg = model.ask("你是履约值班负责人。每轮只调用一次 investigate，等待结果再决定下一步。"
                    + task + "选择调查维度，"
                    "检查各组较历史多出的事件数、延误增幅和分母，排查其他解释。"
                    "cross 是在已有分组内继续细分。至少比较两个维度，优先覆盖超额事件多且延误同步上升的分组。"
                    "证据足够时选择 select 编号，若无可靠目标选择 observe。不可假定因果，不生成客户操作。",
                    dict(signal=signal, dimensions=dimensions, investigations=trace, resources=constraints),
                    turn=context, stage="investigate", tools=[schema],
                    tool_choice={"type":"function","function":{"name":"investigate"}})
    probes = []
    for call in msg.tool_calls or []:
        args = json.loads(call.function.arguments)
        if call.function.name != "investigate" or set(args)!={"choice"} or args["choice"] not in choices:
            raise ValueError("调查选择无效")
        probes.append(args["choice"])
    if not probes or (len(probes)>1 and not all(p in dimensions for p in probes)):
        raise ValueError("决策冲突")
    # 部分模型并行提出多个维度，先执行首项，其余在看到结果后重新选择。
    return probes[0]


def investigate_groups(current, base, signal, model, allowance, *, dimensions, summarize, task,
                       preview=None, resources=None, still_running=None, limit=None):
    """对历史分组进行只读调查。"""
    trace, candidates, used = [], {}, set()
    audit = Trace()
    context = ModelContext.bind(ExecutionState(token_limit=token_limit()), audit)
    calls, failed, explicit, target = 0, False, False, None
    while len(trace) < 5:
        available = [d for d in dimensions if d not in used]
        best = max(candidates.values(), key=lambda r:r["excess"], default=None)
        options = list(available)
        if len(trace) >= 2:
            options.extend(["select/"+key for key in candidates])
            options.append("observe")
            for key, row in candidates.items():
                if len(row["target"])==1:
                    options.extend("cross/"+key+"/"+d for d in dimensions if d not in row["target"]
                                   and "cross/"+key+"/"+d not in used)
        decision = None
        via = "local"
        if model and not failed and calls < min(allowance,4):
            if still_running and not still_running():
                raise Blocked("已暂停，停止后续调查")
            if len(trace)>=2 and calls+1==min(allowance,4):
                options = [x for x in options if x.startswith("select/") or x=="observe"]
            calls += 1
            try:
                decision = next_probe(model, signal, trace, options, resources, context, dimensions, task)
                via = "model"
            except Exception as exc:
                context.record(dict(stage="fallback", error=type(exc).__name__))
                failed = True
        if decision == "observe" or (decision and decision.startswith("select/")):
            target = None if decision=="observe" else candidates[decision.split("/")[1]]
            explicit = True
            break
        if not decision:
            # 证据高度集中时提前停止。分散时遍历其余维度，以超额量而非最高比率排序。
            excess = signal["current"]["events"]-signal["baseline"]["rate"]*len(current)
            if len(trace)>=2 and best and best["excess"] >= .78*excess:
                break
            if not available:
                break
            decision = available[0]
        within = {}
        if decision.startswith("cross/"):
            _, key, axis = decision.split("/")
            within = candidates[key]["target"]
        else:
            axis = decision
        used.add(decision)
        rows = breakdown(current, base, axis, within, summarize)[:limit]
        for row in rows:
            if row["excess"]>=3 and row["lift"]>=.05 and row["delay_lift"]>=.05:
                key = str(len(candidates)+1)
                row["id"] = key
                candidates[key] = row
                if preview and model and not failed and calls<min(allowance,4):
                    row["preview"] = preview(row)
        trace.append(dict(axis=axis, label=dimensions[axis], within=within, via=via, groups=rows))
    if not explicit:
        target = max(candidates.values(), key=lambda r:r["excess"], default=None)
    return dict(signal=signal, trace=trace, target=target, calls=calls, fallback=failed, inference=audit.events,
                selected_by="model" if explicit else "local")
