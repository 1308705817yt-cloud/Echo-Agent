"""按相邻时间窗巡检并记录低风险干预。对照组和效果估计均使用显式假设。"""
import json
import math
from collections import Counter
from itertools import product

from .store import dump
from .topics import canonical
from .value import CHECK_COST, EVENT_LOSS, SHIFT_COST, calibrate, candidate, rank, score

DAY = 86400
LABELS = {"refund": "咨询订单退款率", "complaint": "投诉轮次占比", "negative": "未解决反馈率"}
GUIDES = {"refund": "复核商品与签收条件，核对支付回执",
          "complaint": "复核投诉原因，优先说明下一次跟进时间",
          "negative": "核对引用依据和客户实际问题，标注缺失知识"}
BUDGET = 360
SLOTS = 2


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS decisions(
        id INTEGER PRIMARY KEY, started REAL, due REAL, report TEXT, review TEXT)""")


def observe(db, start, end):
    rows = db.execute("""SELECT t.intent,c.order_id,c.topic,f.helpful,o.product
        FROM turns t JOIN contacts c ON t.id=c.turn_id
        LEFT JOIN orders o ON o.id=c.order_id AND o.owner=t.owner
        LEFT JOIN feedback f ON f.turn_id=t.id AND f.created<=?
        WHERE t.created>? AND t.created<=? AND t.intent NOT IN ('chat','profile','restricted')""",
                      (end, start, end))
    records = {name: [] for name in LABELS}
    orders = {}
    for r in rows:
        if r["product"]:
            orders[r["order_id"]] = r["product"]
        topic = canonical(r["topic"])
        records["complaint"].append((topic, r["intent"] == "complaint"))
        if r["helpful"] is not None:
            records["negative"].append((topic, not r["helpful"]))
    issued = {r[0]: r[1] for r in db.execute("""SELECT r.order_id,o.product FROM refunds r
        JOIN orders o ON r.order_id=o.id WHERE r.created>? AND r.created<=?""", (start, end))}
    orders.update(issued)
    records["refund"] = [(label, oid in issued) for oid, label in orders.items()]
    return records


def summarize(rows):
    n = len(rows)
    count = sum(flag for _, flag in rows)
    return dict(n=n, count=count, rate=round(count/n, 4) if n else None)


def investigate(db, now):
    current = observe(db, now-DAY, now)
    base = observe(db, now-8*DAY, now-DAY)
    findings = []
    for name, rows in current.items():
        recent, past = summarize(rows), summarize(base[name])
        if recent["n"] < 5 or past["n"] < 10 or recent["count"] < 3:
            continue
        p = (past["count"]+1)/(past["n"]+2)
        threshold = max(.12, 2*math.sqrt(p*(1-p)*(1/recent["n"]+1/past["n"])))
        if recent["rate"]-past["rate"] < threshold:
            continue
        # 按异常样本的集中度下钻，并给出同组历史，避免直接声称因果。
        groups = Counter(label for label, flag in rows if flag)
        segments = []
        for label, _ in groups.most_common(3):
            segments.append(dict(label=label, recent=summarize([r for r in rows if r[0] == label]),
                                 past=summarize([r for r in base[name] if r[0] == label])))
        findings.append(dict(metric=name, label=LABELS[name], recent=recent, past=past,
                             segments=segments, guide=GUIDES[name],
                             excess=round(recent["count"]-recent["n"]*past["rate"], 2)))
    return findings


def optimize(findings, at_risk, budget=BUDGET, slots=SLOTS, estimates=None):
    """按每个超额事件的损失和干预成本比较可行组合。"""
    estimates = estimates or {}
    actions = [dict(metric=f["metric"], label=f["guide"], cost=CHECK_COST, slots=1,
                    prevented=f["excess"]*estimates.get(f["metric"], {}).get("effect", .35))
               for f in findings]
    if at_risk:
        actions.append(dict(metric="support", label="安排一名机动坐席", cost=SHIFT_COST, slots=1,
                            prevented=at_risk))
    for a in actions:
        a["avoided"] = round(a["prevented"]*EVENT_LOSS, 2)
    gross = sum(f["excess"] for f in findings)+at_risk
    plans = []
    for take in product((False, True), repeat=len(actions)):
        selected = [a for a, include in zip(actions, take) if include]
        plans.append(candidate(gross, selected, budget, slots))
    return rank(plans)


def estimates_from_reviews(db, now):
    # 仅参考未被新方案替代的完整窗口。前后关联没有随机对照，权重减半。
    samples = {name: [] for name in LABELS}
    rows = db.execute("""SELECT review FROM decisions d WHERE due<=? AND due>?
        AND review IS NOT NULL AND NOT EXISTS (SELECT 1 FROM decisions n
        WHERE n.id>d.id AND n.started<d.due) ORDER BY due""", (now, now-90*DAY))
    for row in rows:
        for item in json.loads(row["review"]):
            if item.get("observation") and item.get("metric") in samples:
                samples[item["metric"]].append(item["observation"])
    result = {}
    for name, history in samples.items():
        estimate = calibrate(.35, history)
        estimate["effect"] = round((estimate["effect"]+.35)/2, 4)
        result[name] = estimate
    return result


def patrol(db, now, at_risk):
    for last in db.execute("SELECT * FROM decisions WHERE review IS NULL AND due<=?", (now,)).fetchall():
        report = json.loads(last["report"])
        after = observe(db, last["started"], last["due"])
        review = []
        for f in report["findings"]:
            post = summarize(after[f["metric"]])
            delta = round(post["rate"]-f["recent"]["rate"], 4) if post["n"] >= 5 else None
            action = next((a for a in report["plans"][0]["actions"] if a["metric"]==f["metric"]), None)
            item = dict(label=f["label"], metric=f["metric"], post=post, delta=delta)
            if delta is not None and action:
                # 用干预前同等样本数做标准化。超过历史基线的部分才算超额损失。
                before = f["excess"]
                remaining = max(0, (post["rate"]-f["past"]["rate"])*f["recent"]["n"])
                item["actual"] = score(remaining, action["cost"])
                item["observation"] = dict(control=before, saved=before-remaining,
                                           net=score(before)["total"]-item["actual"]["total"])
            review.append(item)
        if report["at_risk"]:
            claims = db.execute("""SELECT claimed>deadline late FROM claims
                WHERE claimed>? AND claimed<=?""", (last["started"],last["due"]))
            post = summarize([("", c["late"]) for c in claims])
            review.append(dict(label="首次接手超时率", post=post, delta=None))
        db.execute("UPDATE decisions SET review=? WHERE id=?", (dump(review), last["id"]))
    findings = investigate(db, now)
    if not findings and at_risk < 3:
        return
    # 新增异常时重新做全局比较。旧方案保留原定复盘窗口，不重复下发。
    active = db.execute("SELECT report FROM decisions WHERE review IS NULL ORDER BY id DESC LIMIT 1").fetchone()
    if active:
        previous = json.loads(active["report"])
        known = {f["metric"] for f in previous["findings"]}
        if (all(f["metric"] in known for f in findings)
                and not (at_risk >= 3 > previous["at_risk"])):
            return
    estimates = estimates_from_reviews(db, now)
    plans = optimize(findings, at_risk, estimates=estimates)
    db.execute("INSERT INTO decisions(started,due,report) VALUES(?,?,?)",
               (now, now+DAY, dump(dict(findings=findings, plans=plans, estimates=estimates, budget=BUDGET,
                                       slots=SLOTS, at_risk=at_risk))))


def timeline(db, now):
    rows = db.execute("SELECT * FROM decisions ORDER BY id DESC LIMIT 8")
    return [dict(id=r["id"], started=r["started"], due=r["due"],
                 active=i == 0 and r["started"] <= now < r["due"] and not r["review"],
                 review=json.loads(r["review"] or "[]"), **json.loads(r["report"]))
            for i,r in enumerate(rows)]


def active_actions(history):
    if history and history[0]["active"]:
        return {a["metric"]: a["label"] for a in history[0]["plans"][0]["actions"]}
    return {}


def guide(rows, actions):
    for row in rows:
        if row["kind"] == "security":
            continue
        metric = ("refund" if row["kind"] in ("payment", "review") else
                  "complaint" if row["subject"] == "投诉跟进" else "negative")
        if metric in actions:
            row["action"] += " · " + actions[metric]
