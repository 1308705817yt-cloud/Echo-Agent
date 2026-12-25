"""已接手工单的办结时限。"""
RESOLUTION = {"security": 30, "urgent": 60, "review": 120, "normal": 240}


def in_progress(db, now):
    from .operations import ticket_task
    rows = db.execute("""SELECT t.*,c.claimed FROM tickets t
                         JOIN claims c ON c.ticket=t.id
                         WHERE t.status='open'""")
    result = []
    for row in rows:
        task = ticket_task(row)
        target = RESOLUTION[task.kind]*60
        elapsed = now-row["claimed"]
        stage = "overdue" if elapsed >= target else "warning" if elapsed >= target*.8 else "working"
        result.append(dict(ticket=task.ticket, subject=task.subject, stage=stage,
                           key="resolve/"+task.ticket, remaining_seconds=round(target-elapsed),
                           action="请主管跟进" if stage=="overdue" else "跟进处理进度"))
    return sorted(result, key=lambda r: r["remaining_seconds"])
