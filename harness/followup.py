"""已接手工单的办结时限。"""
from dataclasses import dataclass, asdict

REVIEW = "大额退款审核"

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


def ticket_task(row):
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


RESOLUTION = {"security": 30, "urgent": 60, "review": 120, "normal": 240}


def in_progress(db, now):
    rows = db.execute("""SELECT t.*,c.claimed,c.deadline,
                         EXISTS(SELECT 1 FROM staff_replies s WHERE s.ticket=t.id) replied FROM tickets t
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
                           replied=bool(row["replied"]), response_deadline=row["deadline"],
                           response_stage="replied" if row["replied"] else task.stage(now),
                           action="请主管跟进" if stage=="overdue" else "跟进处理进度"))
    return sorted(result, key=lambda r: r["remaining_seconds"])
