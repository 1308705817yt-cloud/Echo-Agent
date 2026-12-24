"""决策前、执行后与回放共用的损失函数和保守效果估计。金额为模拟元。"""
import math

EVENT_LOSS = 100
SHIFT_COST = 240
CHECK_COST = 60
MIN_WINDOWS = 3
MIN_EVENTS = 30
HISTORY = 12
MAX_STEP = .08
MIN_EFFECT, MAX_EFFECT = .05, .75


def score(events, cost=0):
    if not all(math.isfinite(x) and x >= 0 for x in (events, cost)):
        raise ValueError("无效事件数或成本")
    risk = round(events*EVENT_LOSS, 2)
    return dict(events=round(events, 4), cost=round(cost, 2), risk=risk,
                total=round(cost+risk, 2))


def candidate(events, actions, budget, slots):
    expense = sum(a["cost"] for a in actions)
    people = sum(a["slots"] for a in actions)
    remaining = max(0, events-sum(a["prevented"] for a in actions))
    reasons = []
    if expense > budget:
        reasons.append("预算不足")
    if people > slots:
        reasons.append("人手不足")
    reasons.extend(a["blocked"] for a in actions if a.get("blocked"))
    return dict(**score(remaining, expense), actions=actions, slots=people,
                feasible=not reasons, constraints=reasons)


def rank(plans):
    return sorted(plans, key=lambda p: (not p["feasible"], p["total"], p["cost"]))


def calibrate(prior, samples, *, stale=False):
    """samples 按时间升序。每项含对照事件、减少事件和净收益，每个完成窗口只更新一次。"""
    valid = [s for s in samples if all(isinstance(s.get(k), (float,int)) and math.isfinite(s[k])
                                     for k in ("control","saved","net"))
             and 0 < s["control"] and s["saved"] <= s["control"]]
    effect, state = prior, "样本不足"
    history = []
    for item in valid:
        history = [*history, item][-HISTORY:]
        events = sum(s["control"] for s in history)
        if len(history)>=2 and all(s["net"] <= 0 for s in history[-2:]):
            effect, state = prior, "连续未获益，回退"
            continue
        if len(history) < MIN_WINDOWS or events < MIN_EVENTS:
            effect, state = prior, "样本不足"
            continue
        # 用 30 个事件的先验收缩小样本偏差，限制单次调整幅度与最终范围。
        target = (MIN_EVENTS*prior+sum(s["saved"] for s in history))/(MIN_EVENTS+events)
        effect += min(MAX_STEP, max(-MAX_STEP, target-effect))
        effect, state = min(MAX_EFFECT, max(MIN_EFFECT, effect)), "已校准"
    if stale:
        effect, state = prior, "历史过期，回退"
    return dict(prior=prior, effect=round(effect, 4), windows=len(history),
                events=round(sum(x["control"] for x in history), 2), state=state)
