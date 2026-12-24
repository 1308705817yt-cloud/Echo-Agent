"""售后值班队列。巡检只记录提醒，不发起退款或替代人工审批。"""
import time
from . import decisions
from .followup import history, staffing, in_progress
from dataclasses import dataclass, asdict

# 演示用首次响应时限，单位分钟。支付处理中的观察期单独计算。
TARGETS = {"security": 10, "payment": 15, "urgent": 30, "review": 90, "normal": 120}
LABELS = {"security": "资金或账号风险", "payment": "支付异常", "urgent": "加急工单",
          "review": "退款审批", "normal": "常规工单"}
IN_TRANSIT = 72 * 3600


@dataclass(frozen=True)
class Task:
    key: str
    kind: str
    created: float
    subject: str
    action: str
    ticket: str = ""
    order_id: str = ""

    @property
    def deadline(self):
        return self.created + 60 * TARGETS[self.kind]

    def stage(self, now):
        if now >= self.deadline:
            return "overdue"
        if self.kind in ("security", "payment") or now >= self.created + .8*(self.deadline-self.created):
            return "warning"
        return "waiting"

    def display(self, now):
        return {**asdict(self), "label": LABELS[self.kind], "deadline": self.deadline,
                "stage": self.stage(now), "remaining_seconds": int(self.deadline-now)}


def dispatch_key(task):
    # 相同处理时长下优先处理最早到期的事项。旧单到期后不会一直被新单挤掉。
    return task.deadline, task.created, task.key


def setup(db):
    decisions.setup(db)
    db.execute("""CREATE TABLE IF NOT EXISTS work_alerts(
        task TEXT, stage TEXT, raised REAL NOT NULL, cleared REAL,
        PRIMARY KEY(task,stage))""")
    db.execute("""CREATE TABLE IF NOT EXISTS claims(
        ticket TEXT PRIMARY KEY, claimed REAL NOT NULL, deadline REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS assignments(
        ticket TEXT PRIMARY KEY, team TEXT NOT NULL, updated REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS feedback(
        turn_id TEXT PRIMARY KEY, helpful INTEGER NOT NULL, created REAL NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS patrol_state(
        id INTEGER PRIMARY KEY CHECK(id=1), last_run REAL, scans INTEGER)""")


def ticket_task(row):
    from .aftersales import REVIEW
    if row["category"] == "security":
        kind = "security"
    elif row["priority"] == "urgent":
        kind = "urgent"
    elif row["reason"] == REVIEW:
        kind = "review"
    else:
        kind = "normal"
    return Task("ticket/"+row["id"], kind, row["created"], row["reason"],
                "核对金额及资格后审批" if row["reason"] == REVIEW else "接手并回复客户",
                row["id"], row["order_id"])


def pending(db, now):
    rows = db.execute("""SELECT t.* FROM tickets t LEFT JOIN claims c ON t.id=c.ticket
                         WHERE t.status='open' AND c.ticket IS NULL""")
    tasks = [ticket_task(r) for r in rows]
    for r in db.execute("""SELECT r.order_id,r.status,r.version,e.created FROM refunds r
        JOIN refund_events e ON r.order_id=e.order_id AND r.version=e.version
        WHERE r.status IN ('processing','failed')"""):
        failed = r["status"] == "failed"
        since = r["created"] if failed else r["created"]+IN_TRANSIT
        if since <= now:
            tasks.append(Task(f"payment/{r['order_id']}/{r['version']}", "payment", since,
                              "退款失败" if failed else "超过 72 小时未收到回执",
                              "核对失败原因，再决定是否重试" if failed else "先对账，避免重复退款",
                              order_id=r["order_id"]))
    return sorted(tasks, key=dispatch_key)


def scan(store, now=None):
    now = time.time() if now is None else now
    with store.transaction() as db:
        tasks = pending(db, now)
        alerts = {(t.key, t.stage(now)) for t in tasks if t.stage(now) != "waiting"}
        working = in_progress(db, now)
        alerts.update((item["key"], item["stage"]) for item in working if item["stage"] != "working")
        active = {(r[0],r[1]) for r in db.execute(
            "SELECT task,stage FROM work_alerts WHERE cleared IS NULL")}
        db.executemany("UPDATE work_alerts SET cleared=? WHERE task=? AND stage=? AND cleared IS NULL",
                       [(now, key, stage) for key, stage in active-alerts])
        db.executemany("INSERT OR IGNORE INTO work_alerts VALUES(?,?,?,NULL)",
                       [(key, stage, now) for key, stage in alerts-active])
        for key, stage in alerts-active:
            if key.startswith("resolve/") and stage == "overdue":
                db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)",
                           (key.split("/")[1], "escalate", now))
        minutes = history(db)["minutes"]
        # 轮巡按三人常规班计算增援的边际收益，仅算一人可挽回的超时。
        risk = [capacity(tasks, now, n, minutes)[1]["at_risk"] for n in (3, 4)]
        decisions.patrol(db, now, risk[0]-risk[1])
        db.execute("""INSERT INTO patrol_state VALUES(1,?,1)
                      ON CONFLICT(id) DO UPDATE SET last_run=excluded.last_run,scans=scans+1""", (now,))
    return {"checked": len(tasks)+len(working), "raised": len(alerts-active), "cleared": len(active-alerts)}


def claim(store, ticket, now=None):
    from .orders import Blocked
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


def capacity(tasks, now, agents, minutes=6):
    """队列已按到期时间排序。仅考虑现有任务，所有坐席现在均可接单。"""
    if agents < 1 or minutes <= 0:
        raise ValueError("坐席和处理时间必须为正")
    rows = []
    required = 0
    for rank, task in enumerate(tasks):
        wait = (rank // agents) * minutes
        remaining = task.deadline - now
        if remaining > 0:
            # 统计截止时刻前每个坐席最多能够开始几单，含现在这一单。
            slots = 1 + int(remaining // (minutes * 60))
            required = max(required, (rank + slots) // slots)
        rows.append({**task.display(now), "wait_minutes": wait,
                     "at_risk": 0 < remaining < wait * 60})
    return rows, {"agents": agents, "minutes": minutes, "required": required,
                  "at_risk": sum(t["at_risk"] for t in rows)}


def dashboard(store, now=None, agents=3):
    now = time.time() if now is None else now
    with store.lock:
        tasks = pending(store.db, now)
        last = store.db.execute("SELECT * FROM patrol_state WHERE id=1").fetchone()
        total, on_time = store.db.execute(
            "SELECT COUNT(*),COALESCE(SUM(claimed<=deadline),0) FROM claims").fetchone()
        working = in_progress(store.db, now)
        observed = history(store.db)
        reports = decisions.timeline(store.db, now)
    rows, estimate = capacity(tasks, now, agents, observed["minutes"])
    decisions.guide(rows, decisions.active_actions(reports))
    estimate.update(staffing(tasks, now, agents, observed["minutes"]))
    return {"capacity": estimate, "decisions": reports, "last_scan": dict(last) if last else None, "claimed_open": len(working),
            "working": working, "resolution": observed,
            "resolution_overdue": sum(r["stage"]=="overdue" for r in working),
            "responded": total, "on_time": on_time,
            "overdue": sum(t.stage(now)=="overdue" for t in tasks),
            "warning": sum(t.stage(now)=="warning" for t in tasks),
            "queue": rows}
