"""办结时限从首次接手起算，转派不重置计时。"""
import math
import time
from statistics import median

from .orders import Blocked

RESOLUTION = {"security": 30, "urgent": 60, "review": 120, "normal": 240}
TEAMS = ("一线", "售后专员", "主管")


def in_progress(db, now):
    from .operations import ticket_task
    rows = db.execute("""SELECT t.*,c.claimed,COALESCE(a.team,'一线') team FROM tickets t
                         JOIN claims c ON c.ticket=t.id LEFT JOIN assignments a ON a.ticket=t.id
                         WHERE t.status='open'""")
    result = []
    for row in rows:
        task = ticket_task(row)
        target = RESOLUTION[task.kind]*60
        elapsed = now-row["claimed"]
        stage = "overdue" if elapsed >= target else "warning" if elapsed >= target*.8 else "working"
        result.append(dict(ticket=task.ticket, subject=task.subject, team=row["team"], stage=stage,
                           key="resolve/"+task.ticket, remaining_seconds=round(target-elapsed),
                           action="请主管跟进" if stage=="overdue" else "跟进处理进度"))
    return sorted(result, key=lambda r: r["remaining_seconds"])


def assign(store, ticket, team, now=None):
    now = time.time() if now is None else now
    with store.transaction() as db:
        if team not in TEAMS or not db.execute("""SELECT 1 FROM tickets t JOIN claims c ON c.ticket=t.id
                WHERE t.id=? AND t.status='open'""", (ticket,)).fetchone():
            raise Blocked("请先接手有效工单并选择处理组")
        db.execute("INSERT OR REPLACE INTO assignments VALUES(?,?,?)", (ticket, team, now))
        db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)",
                   (ticket, "assign/"+team, now))
    return {"ticket":ticket, "team":team}


def history(db):
    from .operations import ticket_task
    rows = db.execute("""SELECT t.*,n.created-c.claimed elapsed FROM tickets t
        JOIN claims c ON c.ticket=t.id JOIN notifications n ON n.ticket=t.id
        WHERE n.action IN ('close','reject','approve') AND n.created>=c.claimed ORDER BY n.created DESC LIMIT 200""").fetchall()
    samples = [r["elapsed"]/60 for r in rows if 1 <= r["elapsed"] <= 8*3600]
    minutes = max(1, math.ceil(median(samples))) if len(samples)>=5 else 6
    return {"samples": len(samples), "minutes": minutes, "closed": len(rows),
            "on_time": sum(r["elapsed"] <= RESOLUTION[ticket_task(r).kind]*60 for r in rows)}


def staffing(tasks, now, agents, minutes):
    from .operations import capacity
    choices = []
    for n in range(agents, 9):
        _, cap = capacity(tasks, now, n, minutes)
        choices.append({"agents":n, "at_risk":cap["at_risk"]})
        if not cap["at_risk"]:
            break
    return {"choices":choices, "recommendation":min(choices, key=lambda x:(x["at_risk"],x["agents"]))}
