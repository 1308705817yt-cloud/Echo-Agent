"""履约巡检。调查器只能看到已发生的结果和匿名分组，不能读取生成器参数或未来批次。"""
import math
import json
from collections import defaultdict
from .state import ExecutionState, ModelContext, Trace
from .runtime import token_limit

from .orders import Blocked
from .value import calibrate, candidate, rank, score

DIMENSIONS = {"carrier":"承运商", "hub":"仓库", "region":"地区", "product":"商品", "channel":"渠道"}
HORIZON = 3
# 费用为整个窗口一次性预留费用。capacity 是每批最多能处理的订单数。
ACTIONS = {
    "notify": dict(label="主动告知配送进度", prior=.22, cost=60, slots=1, capacity=80),
    "expedite": dict(label="专席催运", prior=.40, cost=140, slots=1, capacity=36),
    "reroute": dict(label="改派备用承运商", prior=.55, cost=240, slots=2, capacity=30),
}


def metrics(rows):
    n = len(rows)
    bad = sum(r["issue"] for r in rows)
    return dict(n=n, events=bad, rate=round(bad/max(1,n),5),
                delays=sum(r["delay"] for r in rows), refunds=sum(r["refund"] for r in rows),
                complaints=sum(r["complaint"] for r in rows))


def alert(current, base):
    return detect(metrics(current), metrics(base))


def detect(now, past):
    if now["n"] < 50 or past["n"] < 400:
        return None
    p = (past["events"]+1)/(past["n"]+2)
    threshold = max(.045, 3*math.sqrt(p*(1-p)*(1/now["n"]+1/past["n"])))
    if now["rate"]-past["rate"] < threshold:
        return None
    return dict(current=now, baseline=past, threshold=round(threshold,4))


def breakdown(current, base, dimension, within=None, summarize=metrics):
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


def learned(history, tick):
    result = {}
    for name, action in ACTIONS.items():
        samples = [h for h in history if h["action"]==name and h["end"]<=tick]
        fresh = [h for h in samples if tick-h["end"] <= 180]
        est = calibrate(action["prior"], fresh, stale=bool(samples and not fresh))
        est["cooldown"] = bool(fresh and "连续" in est["state"] and tick-fresh[-1]["end"] < 24)
        result[name] = est
    return result


def plans(signal, target, estimates, budget, slots):
    # 只用发现当批估计未来三个批次，同一订单至多计一项投诉或退款损失。
    gross = signal["current"]["events"]*HORIZON
    options = [candidate(gross, [], budget, slots)]
    if target:
        x = target["current"]
        for key, spec in ACTIONS.items():
            profile = estimates[key]
            reach = min(spec["capacity"],x["n"])*HORIZON
            prevented = reach*x["rate"]*profile["effect"]
            action = dict(metric=key, **spec, prevented=round(prevented,4), effect=profile["effect"],
                          blocked="近期连续未获益，冷却中" if profile["cooldown"] else "")
            options.append(candidate(gross, [action], budget, slots))
    return rank(options)


SIMULATION_TASK = ("异常为每单去重的投诉或退款。preview 为该分组在预算、人手和历史效果约束下的预计最优方案。"
                   "对照不同目标的预计净收益，警惕小样本与自然回落。")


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


def investigate(current, base, signal, estimates, budget, slots, model=None, allowance=0,
                estimate_target=None, still_running=None):
    profiles = {}
    baseline = score(signal["current"]["events"]*HORIZON)["total"]

    def profile(row):
        if not row or not estimate_target:
            return estimates
        axes = tuple(sorted(row["target"]))
        if axes not in profiles:
            profiles[axes] = estimate_target(row["target"])
        return profiles[axes]

    def forecast(row):
        ranked = plans(signal, row, profile(row), budget, slots)
        return ranked, round(baseline-ranked[0]["total"],2)

    def preview(row):
        ranked, net = forecast(row)
        chosen = ranked[0]["actions"]
        action = chosen[0] if chosen else {}
        return dict(action=action.get("label","观察"), cost=ranked[0]["cost"],
                    expected_net=net, effect=action.get("effect"),
                    windows=profile(row).get(action.get("metric"),{}).get("windows",0))

    evidence = investigate_groups(current,base,signal,model,allowance,dimensions=DIMENSIONS,
                                  summarize=metrics,task=SIMULATION_TASK,preview=preview,
                                  resources=dict(budget=budget,slots=slots),still_running=still_running)
    target = evidence["target"]
    ranked, expected_net = forecast(target)
    winner = ranked[0]
    # 同时展示效果减半时的损失，便于区分稳健方案与依赖乐观估计的方案。
    for option in ranked:
        avoided = sum(a["prevented"] for a in option["actions"])
        downside = score(max(0, signal["current"]["events"]*HORIZON - avoided/2), option["cost"])
        option["stress_net"] = round(baseline - downside["total"], 2)
    risk = "观察" if not winner["actions"] else "敏感" if winner["stress_net"] <= 0 else "稳健"
    return dict(**evidence, budget=budget, slots=slots, risk=risk,
                estimates=profile(target), plans=ranked, expected_net=expected_net)


def investigate_groups(current, base, signal, model, allowance, *, dimensions, summarize, task,
                       preview=None, resources=None, still_running=None, limit=None):
    """历史数据和模拟共用只读调查流程。只有模拟器可提供动作预估。"""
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
