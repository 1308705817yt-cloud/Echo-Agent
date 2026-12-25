from harness.value import score


def replay_decision(decision):
    """只复盘已执行且有可比样本的业务事件。前后观测无法排除自然回落。"""
    items = [r for r in decision["review"] if "observation" in r]
    selected = {a["metric"]: a for a in decision["plans"][0]["actions"]}
    gross = sum(r["observation"]["control"] for r in items)
    cost = sum(r["actual"]["cost"] for r in items)
    return dict(metrics=[r["metric"] for r in items], baseline=score(gross),
                predicted=score(gross-sum(selected[r["metric"]]["prevented"] for r in items), cost),
                guided=score(sum(r["actual"]["events"] for r in items), cost))
