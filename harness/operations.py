"""售后值班队列。巡检只记录提醒，不发起退款或替代人工审批。"""
import logging
from datetime import datetime, timedelta, timezone
import time
from . import decisions, alerts, signals, olist_monitor
from .privacy import redact
from .repository import AfterSalesRepository
from .common import Blocked
from .followup import Task, ticket_task, IN_TRANSIT, in_progress


def dispatch_key(task):
    # 相同处理时长下优先处理最早到期的事项。旧单到期后不会一直被新单挤掉。
    return task.deadline, task.created, task.key


def setup(db):
    decisions.setup(db)
    alerts.setup(db)
    db.execute("""CREATE TABLE IF NOT EXISTS staff_replies(
        id INTEGER PRIMARY KEY, ticket TEXT, created REAL, note TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS replies_ticket ON staff_replies(ticket,created)")
    db.execute("""CREATE TABLE IF NOT EXISTS work_alerts(
        task TEXT, stage TEXT, raised REAL NOT NULL, cleared REAL,
        PRIMARY KEY(task,stage))""")
    db.execute("""CREATE TABLE IF NOT EXISTS claims(
        ticket TEXT PRIMARY KEY, claimed REAL NOT NULL, deadline REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS feedback(
        turn_id TEXT PRIMARY KEY, helpful INTEGER NOT NULL, created REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS patrol_state(
        id INTEGER PRIMARY KEY CHECK(id=1), last_run REAL, scans INTEGER)""")


def pending(db, now):
    rows = db.execute("""SELECT t.* FROM tickets t LEFT JOIN claims c ON t.id=c.ticket
                         WHERE t.status='open' AND c.ticket IS NULL""")
    tasks = [ticket_task(r) for r in rows]
    for r in db.execute("""SELECT r.order_id,r.status,r.version,r.source,e.created FROM refunds r
        JOIN refund_events e ON r.order_id=e.order_id AND r.version=e.version
        WHERE r.status IN ('processing','failed')"""):
        failed = r["status"] == "failed"
        tau_payment = (r["source"] or "").startswith("tau/")
        since = r["created"]
        if not failed and tau_payment:
            moment = datetime.fromtimestamp(since,timezone(timedelta(hours=8)))
            left = 7
            while left:
                moment += timedelta(days=1)
                if moment.weekday()<5:
                    left -= 1
            since = moment.timestamp()
        elif not failed:
            since += IN_TRANSIT
        if since <= now:
            tasks.append(Task(f"payment/{r['order_id']}/{r['version']}", "payment", since,
                              "退款失败" if failed else ("超过 7 个工作日无回执" if tau_payment else "超过 72 小时未收到回执"),
                              "核对失败原因，再决定是否重试" if failed else "先对账，避免重复退款",
                              order_id=r["order_id"]))
    return sorted(tasks, key=dispatch_key)


def work_signals(tasks, working, now):
    result = {t.key: dict(title=t.subject, severity=t.stage(now), guide=t.action,
                          facts=dict(deadline=t.deadline, reference=t.ticket or t.order_id))
              for t in tasks if t.stage(now) != "waiting"}
    for item in working:
        if item["stage"] != "working":
            result[item["key"]] = dict(title=item["subject"]+" · 办结时限", severity=item["stage"],
                guide=item["action"], facts=dict(reference=item["ticket"]))
        if item["response_stage"] in ("warning", "overdue"):
            result["reply/"+item["ticket"]] = dict(title=item["subject"]+" · 尚未回复",
                severity=item["response_stage"], guide="在工单中回复客户",
                facts=dict(deadline=item["response_deadline"], reference=item["ticket"]))
    return result


def scan_work(store, now):
    with store.transaction() as db:
        tasks = pending(db, now)
        levels = {(t.key, t.stage(now)) for t in tasks if t.stage(now) != "waiting"}
        working = in_progress(db, now)
        levels.update((item["key"], item["stage"]) for item in working if item["stage"] != "working")
        active = {(r[0],r[1]) for r in db.execute(
            "SELECT task,stage FROM work_alerts WHERE cleared IS NULL")}
        db.executemany("UPDATE work_alerts SET cleared=? WHERE task=? AND stage=? AND cleared IS NULL",
                       [(now, key, stage) for key, stage in active-levels])
        db.executemany("INSERT OR IGNORE INTO work_alerts VALUES(?,?,?,NULL)",
                       [(key, stage, now) for key, stage in levels-active])
        for key, stage in levels-active:
            if key.startswith("resolve/") and stage == "overdue":
                db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)",
                           (key.split("/")[1], "escalate", now))
        alerts.sync(db, "work", work_signals(tasks, working, now), now)
        db.execute("""INSERT INTO patrol_state VALUES(1,?,1)
                      ON CONFLICT(id) DO UPDATE SET last_run=excluded.last_run,scans=scans+1""", (now,))
    return {"checked": len(tasks)+len(working), "raised": len(levels-active), "cleared": len(active-levels)}


def scan(store, now=None, *, kb=None):
    now = time.time() if now is None else now
    result = {"checked": 0, "raised": 0, "cleared": 0}
    errors = {}
    branches = ["work", "business", "quality"]
    if kb is not None:
        branches.append("knowledge")
    if store.retail:
        branches.append("olist")
    for category in branches:
        try:
            if category == "work":
                result = scan_work(store, now)
            elif category == "olist":
                documents = olist_monitor.snapshot()["signals"]
            elif category == "knowledge":
                documents = signals.knowledge(kb)
            with store.transaction() as db:
                if category in ("knowledge","olist"):
                    alerts.sync(db, category, documents, now)
                elif category != "work":
                    detect = {"quality": signals.quality, "business": signals.business}[category]
                    alerts.sync(db, category, detect(db, now), now)
                alerts.evaluate(db, category, now)
                db.execute("DELETE FROM patrol_health WHERE branch=?", (category,))
        except Exception as exc:
            errors[category] = type(exc).__name__
            logging.getLogger(__name__).warning("巡检分支异常 %s %s", category, errors[category])
            with store.transaction() as db:
                db.execute("INSERT OR REPLACE INTO patrol_health VALUES(?,?,?)",
                           (category, now, errors[category]))
    return dict(result, errors=errors)


def reply(store, ticket, note, now=None):
    now = time.time() if now is None else now
    text = redact(note.strip(), limit=160)
    with store.transaction() as db:
        repo = AfterSalesRepository(db)
        row = repo.pending_case(ticket)
        if not text or not row or not repo.claimed(ticket):
            raise Blocked("请先接手未结工单并填写回复")
        repo.reply(ticket, now, text)
        repo.save_case(ticket, "open", dict(repo.summary(row), note=text))
        repo.notify(ticket, "reply", now)
    return {"ticket": ticket, "replied": now}


def claim(store, ticket, now=None):
    now = time.time() if now is None else now
    with store.transaction() as db:
        row = db.execute("SELECT * FROM tickets WHERE id=? AND status='open'", (ticket,)).fetchone()
        if row is None or not db.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?)",
                                       (ticket, now, ticket_task(row).deadline)).rowcount:
            raise Blocked("工单已处理或已接手")
        db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)", (ticket,"claim",now))
        db.execute("UPDATE work_alerts SET cleared=? WHERE task=? AND cleared IS NULL",
                   (now, "ticket/"+ticket))
    return {"ticket": ticket, "claimed": now}


def dashboard(store, now=None):
    now = time.time() if now is None else now
    with store.lock:
        tasks = pending(store.db, now)
        last = store.db.execute("SELECT * FROM patrol_state WHERE id=1").fetchone()
        total, on_time = store.db.execute(
            """SELECT COUNT(*),COALESCE(SUM(first_reply<=deadline),0) FROM claims JOIN
               (SELECT ticket,MIN(created) first_reply FROM staff_replies GROUP BY ticket) USING(ticket)""").fetchone()
        working = in_progress(store.db, now)
        try:
            reports = decisions.timeline(store.db, now)
        except (ValueError, KeyError, TypeError):
            reports = []
    # 已接手且同时超过两个时限时，每张工单只计一次。
    stages = [task.stage(now) for task in tasks]
    for item in working:
        pair = (item["stage"], item["response_stage"])
        stages.append("overdue" if "overdue" in pair else "warning" if "warning" in pair else "working")
    rows = [task.display(now) for task in tasks]
    decisions.guide(rows, decisions.active_actions(reports))
    return {"decisions": reports, "last_scan": dict(last) if last else None, "claimed_open": len(working),
            "working": working,
            "resolution_overdue": sum(r["stage"]=="overdue" for r in working),
            "responded": total, "on_time": on_time,
            "overdue": stages.count("overdue"),
            "warning": stages.count("warning"),
            "queue": rows}
