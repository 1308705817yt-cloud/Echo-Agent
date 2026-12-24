"""聚合业务标签和人工结论。禁止把历史客户原话、工单说明当成知识引用。"""
import time
from collections import Counter, defaultdict

from .orders import Blocked
from .topics import Topic, canonical, topic

WEEK = 7 * 86400
HINTS = {"photos": "建议提醒客户准备商品和包装照片",
         "receipt": "建议核对购买凭证和实付记录",
         "carrier": "建议先向承运方核实物流节点",
         "policy": "建议补充知识库并复核适用条件"}


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS contacts(
        turn_id TEXT PRIMARY KEY, topic TEXT, order_id TEXT, ticket TEXT,
        source TEXT, learned INTEGER, tokens INTEGER)""")
    db.execute("CREATE INDEX IF NOT EXISTS contact_topic ON contacts(topic,ticket)")
    db.execute("CREATE INDEX IF NOT EXISTS turns_created ON turns(created)")
    db.execute("""CREATE TABLE IF NOT EXISTS assessments(
        ticket TEXT PRIMARY KEY, unnecessary INTEGER, hint TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS economics(
        turn_id TEXT PRIMARY KEY, cost_cents INTEGER, benefit_cents INTEGER)""")


def record(db, t):
    tokens = sum((e.get("input_tokens") or 0)+(e.get("output_tokens") or 0)
                 for e in t.inference if e.get("request"))
    db.execute("INSERT INTO contacts VALUES(?,?,?,?,?,?,?)",
               (t.id, topic(t), t.authorized_order, t.ticket,
                t.sources[0] if len(t.sources) == 1 else "",
                int(any(x["stage"] == "experience" for x in t.inference)), tokens))


def assess(store, ticket, unnecessary, hint):
    if hint and hint not in HINTS:
        raise Blocked("无效经验标签")
    with store.transaction() as db:
        if not db.execute("""SELECT 1 FROM tickets WHERE id=?
                AND status IN ('approve','reject','close')""", (ticket,)).fetchone():
            raise Blocked("请先完成人工处理")
        db.execute("INSERT OR REPLACE INTO assessments VALUES(?,?,?)",
                   (ticket, int(unnecessary), hint))


def account(store, turn_id, cost, benefit):
    if min(cost, benefit) < 0:
        raise Blocked("金额不能为负")
    with store.transaction() as db:
        if not db.execute("SELECT 1 FROM turns WHERE id=?", (turn_id,)).fetchone():
            raise Blocked("轮次不存在")
        db.execute("INSERT OR REPLACE INTO economics VALUES(?,?,?)", (turn_id, cost, benefit))


def similar(store, t):
    """取近 90 天标签交并比最高的已评价案例，人工结论每单只计一次。"""
    key = topic(t)
    tags = set(key.split("+"))
    if key in (Topic.OTHER, Topic.SECURITY, Topic.RESTRICTED, Topic.CHAT, Topic.PROFILE, Topic.HUMAN):
        return []
    rows = store.rows("""SELECT c.topic,c.ticket,c.source,
        CASE WHEN t.owner=? THEN f.helpful END helpful,k.status,a.hint,a.unnecessary
        FROM contacts c JOIN turns t ON t.id=c.turn_id
        LEFT JOIN tickets k ON c.ticket=k.id
        LEFT JOIN assessments a ON a.ticket=k.id
        LEFT JOIN feedback f ON c.turn_id=f.turn_id
        WHERE t.created>=? AND ((t.owner=? AND f.helpful IS NOT NULL) OR k.status IN ('reject','approve','close'))
        ORDER BY t.created DESC LIMIT 1000""", t.owner, time.time()-90*86400, t.owner)
    matches, seen = [], set()
    for r in rows:
        r["topic"] = canonical(r["topic"])
        other = set(r["topic"].split("+"))
        score = len(tags & other)/len(tags | other)
        if score < .6 or (r["ticket"] and r["ticket"] in seen):
            continue
        seen.add(r.pop("ticket"))
        matches.append(dict(r, similarity=score))
    return sorted(matches, key=lambda x: -x["similarity"])[:20]


def advise(store, t):
    rows = similar(store, t)
    decisions = Counter(r["status"] for r in rows if r["status"])
    hints = Counter(r["hint"] for r in rows if r["hint"] and r["helpful"] != 0)
    if sum(r["unnecessary"] == 1 for r in rows) >= 2:
        advice = "多次转接被标为无效，建议核对知识覆盖和分流条件"
    elif hints:
        advice = HINTS[hints.most_common(1)[0][0]]
    elif decisions["reject"] > decisions["approve"]:
        advice = "类似申请曾被拒绝，建议核对资格和凭证"
    elif decisions["close"]:
        advice = "类似问题已有人工办结案例，建议复核处理记录"
    else:
        return ""
    t.inference.append({"stage": "experience", "source": "staff"})
    return advice


def rerank(store, t, hits):
    """只在相近且已通过知识证据检查的候选中调整顺序。"""
    if not hits:
        return hits
    votes = Counter()
    for r in similar(store, t):
        if r["source"] and r["helpful"] is not None and r["topic"] == topic(t):
            votes[r["source"]] += 1 if r["helpful"] else -1
    if not any(votes[h["source"]] for h in hits):
        return hits
    t.inference.append({"stage": "experience", "source": "feedback"})
    def score(hit):
        return hit["score"] + .035*max(-2, min(2, votes[hit["source"]]))
    ranked = sorted(hits, key=score, reverse=True)
    if votes[ranked[0]["source"]] <= -2:
        t.outcome = "clarify"
        t.answer = "请补充具体场景或商品信息，以便核对适用条件。"
        t.done = True
        return []
    return ranked


def ratio(n, total):
    return round(n/total, 4) if total else None


def metrics(store, now=None):
    now = time.time() if now is None else now
    rows = store.rows("""SELECT t.owner,t.sid,t.created,t.outcome,t.intent,c.*,f.helpful,k.reason
        FROM contacts c JOIN turns t ON t.id=c.turn_id
        LEFT JOIN feedback f ON f.turn_id=t.id LEFT JOIN tickets k ON k.id=c.ticket
        WHERE t.created<=? AND t.intent NOT IN ('chat','profile','restricted')
        ORDER BY t.created,t.rowid""", now)
    episodes, last, gaps = [], {}, defaultdict(set)
    for r in rows:
        r["topic"] = canonical(r["topic"])
        key = r["owner"], r["topic"], r["order_id"]
        e = last.get(key)
        if not e or r["created"]-e["start"] > WEEK:
            e = dict(start=r["created"], sid=r["sid"], repeated=False, helpful=None)
            episodes.append(e)
            last[key] = e
        if r["sid"] != e["sid"] or r["created"]-e.get("last", e["start"]) > 1800:
            e["repeated"] = True
        e["last"] = r["created"]
        if not e["repeated"] and r["helpful"] is not None:
            e["helpful"] = r["helpful"]
        if (r["intent"] in ("faq", "exchange") and r["topic"] != Topic.OTHER and
                (r["helpful"] == 0 or r["outcome"] == "failed" or
                 r["reason"] in ("现有资料无法确认该问题", "部分问题缺少可靠依据", "无法核实回答依据"))):
            gaps[r["topic"]].add((r["owner"], r["sid"]))
    mature = [e for e in episodes if now-e["start"] >= WEEK]
    audits = store.rows("SELECT COUNT(*) n,SUM(unnecessary) bad FROM assessments")[0]
    money = store.rows("""SELECT COUNT(*) n,SUM(cost_cents) cost,SUM(benefit_cents) benefit,
                          SUM(benefit_cents-cost_cents) net FROM economics""")[0]
    def cohort(group):
        rated = [r["helpful"] for r in group if r["helpful"] is not None]
        return dict(turns=len(group), rated=len(rated), confirmed_rate=ratio(sum(rated), len(rated)))
    return dict(**cohort(rows), episodes=len(episodes), mature=len(mature),
                first_rated=sum(e["helpful"] is not None for e in mature),
                fcr=ratio(sum(e["helpful"] == 1 and not e["repeated"] for e in mature), len(mature)),
                repeat_rate=ratio(sum(e["repeated"] for e in mature), len(mature)),
                audited=audits["n"], unnecessary_rate=ratio(audits["bad"] or 0, audits["n"]),
                actual_cents=money, tokens=sum(r["tokens"] for r in rows),
                gaps=[dict(topic=k, sessions=len(v)) for k,v in
                      sorted(gaps.items(), key=lambda x: -len(x[1])) if len(v) >= 2][:10],
                cohorts={name: cohort([r for r in rows if r["learned"] == flag])
                         for flag,name in enumerate(("base", "assisted"))})
