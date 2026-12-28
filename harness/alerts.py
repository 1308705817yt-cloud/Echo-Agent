"""统一告警账本。检测信号、人工处置和模型建议各自有独立状态。"""
import json
import time

from . import signals as detectors, olist_monitor
from .common import Blocked, dump
from .decisions import DAY
from .privacy import redact


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS incidents(
        id INTEGER PRIMARY KEY, category TEXT NOT NULL, subject TEXT NOT NULL, title TEXT, severity TEXT,
        raised REAL NOT NULL, cleared REAL, facts TEXT NOT NULL, guide TEXT,
        status TEXT NOT NULL DEFAULT 'open', owner TEXT DEFAULT '', version INTEGER DEFAULT 1,
        investigation TEXT, lease REAL, analysis TEXT, executed REAL, due REAL, evaluation TEXT)""")
    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS current_signal
        ON incidents(category,subject) WHERE cleared IS NULL""")
    db.execute("""CREATE TABLE IF NOT EXISTS incident_events(
        id INTEGER PRIMARY KEY, incident INTEGER NOT NULL, created REAL, actor TEXT, action TEXT, detail TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS event_history ON incident_events(incident,id)")
    db.execute("""CREATE TABLE IF NOT EXISTS patrol_health(
        branch TEXT PRIMARY KEY, failed REAL, error TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS patrol_calls(
        id INTEGER PRIMARY KEY, incident INTEGER, started REAL NOT NULL, tokens INTEGER, error TEXT)""")
    db.execute("CREATE INDEX IF NOT EXISTS patrol_usage ON patrol_calls(started)")


def event(db, key, now, action, detail, actor="系统"):
    db.execute("""INSERT INTO incident_events(incident,created,actor,action,detail)
                  VALUES(?,?,?,?,?)""", (key, now, actor, action, dump(detail)))


def sync(db, category, signals, now):
    """每个连续异常只开一单。只对成功检测过的分支撤警。"""
    existing = {r["subject"]: r for r in db.execute(
        "SELECT * FROM incidents WHERE category=? AND cleared IS NULL", (category,))}
    for subject, signal in signals.items():
        severity = signal.get("severity", "warning")
        old = existing.pop(subject, None)
        if old:
            if old["severity"] != severity:
                db.execute("""UPDATE incidents SET severity=?,version=version+1,guide=?
                              WHERE id=?""", (severity, signal["guide"], old["id"]))
                event(db, old["id"], now, "level", severity)
            continue
        key = db.execute("""INSERT INTO incidents(category,subject,title,severity,raised,facts,guide,investigation)
            VALUES(?,?,?,?,?,?,?,?)""", (category, subject, signal["title"], severity, now,
            dump(signal["facts"]), signal["guide"], "rule" if category == "work" else "pending")).lastrowid
        event(db, key, now, "detected", severity)
    for r in existing.values():
        db.execute("""UPDATE incidents SET cleared=?,version=version+1,
            status=CASE WHEN status='open' THEN 'recovered' ELSE status END,
            lease=NULL, investigation=CASE WHEN investigation IN ('running','pending')
            THEN 'stopped' ELSE investigation END WHERE id=?""", (now, r["id"]))
        detail = {"note": "信号已消失，未推断干预效果"}
        if category == "work":
            detail["receipt"] = work_receipt(db, r["subject"])
        event(db, r["id"], now, "cleared", detail)


def work_receipt(db, subject):
    kind, key, *version = subject.split("/")
    if kind == "payment":
        r = db.execute("""SELECT status,version,created FROM refund_events WHERE order_id=?
            AND version=?""", (key, int(version[0])+1)).fetchone()
    elif kind == "ticket":
        r = db.execute("SELECT claimed AS created,'claimed' AS status FROM claims WHERE ticket=?", (key,)).fetchone()
    elif kind == "reply":
        r = db.execute("""SELECT created,'replied' AS status FROM staff_replies
            WHERE ticket=? ORDER BY created LIMIT 1""", (key,)).fetchone()
    else:
        r = db.execute("""SELECT created,action AS status FROM notifications WHERE ticket=?
            AND action IN ('close','approve','reject') ORDER BY id DESC LIMIT 1""", (key,)).fetchone()
    return dict(r) if r else None


def act(store, key, action, version, owner, note, now=None):
    now = time.time() if now is None else now
    owner, note = owner.strip(), redact(note.strip())
    if not owner or not note or owner == "系统":
        raise Blocked("请填写负责人和具体说明")
    with store.transaction() as db:
        r = db.execute("SELECT * FROM incidents WHERE id=?", (key,)).fetchone()
        if not r or r["version"] != version or r["owner"] not in ("", owner):
            raise Blocked("告警已变化或负责人不一致，请刷新")
        updates = {"owner": owner}
        detail = {"note": note}
        if action == "confirm" and r["status"] == "open":
            updates["status"] = "confirmed"
        elif action == "dismiss" and r["status"] in ("open", "confirmed"):
            if r["category"] == "work" and r["cleared"] is None:
                raise Blocked("先处理工单或退款，不能忽略仍生效的业务告警")
            updates["status"] = "dismissed"
        elif action == "execute" and r["status"] == "confirmed":
            if r["category"] == "work":
                receipt = work_receipt(db, r["subject"])
                confirmed = db.execute("""SELECT created FROM incident_events
                    WHERE incident=? AND action='confirm'""", (key,)).fetchone()[0]
                if not receipt or receipt["created"] < confirmed or receipt["created"] > now:
                    raise Blocked("没有确认后对应的业务记录，不能登记执行")
                detail["receipt"] = receipt
            measure = detectors.MEASURES.get(r["category"])
            if measure:
                detail["before"] = measure(db, r["subject"], now-DAY, now)
            delay = DAY if measure else 0
            updates.update(status="executed", executed=now, due=now+delay)
        elif action == "review" and r["status"] == "executed" and r["evaluation"]:
            updates["status"] = "reviewed"
        else:
            raise Blocked("处置步骤不匹配或尚未完成效果评估")
        if r["investigation"] in ("pending", "running"):
            updates.update(investigation="stopped", lease=None)
        fields = ",".join(k+"=?" for k in updates)
        db.execute(f"UPDATE incidents SET version=version+1,{fields} WHERE id=?", (*updates.values(), key))
        event(db, key, now, action, detail, owner)
        return {"id": key, "status": updates["status"], "version": version+1}


def evaluate(db, category, now):
    measure = detectors.MEASURES.get(category)
    rows = db.execute("""SELECT * FROM incidents WHERE category=? AND status='executed'
        AND due<=? AND evaluation IS NULL""", (category, now)).fetchall()
    for r in rows:
        if category == "olist":
            result = olist_monitor.review(r)
        elif measure:
            snapshot = db.execute("""SELECT detail FROM incident_events WHERE incident=? AND action='execute'
                                  ORDER BY id DESC LIMIT 1""", (r["id"],)).fetchone()
            before = json.loads(snapshot[0])["before"]
            after = measure(db, r["subject"], r["executed"], r["due"])
            enough = min(before["n"], after["n"]) >= 5
            result = dict(before=before, after=after, delta=round(after["rate"]-before["rate"], 4)
                          if enough else None, note="前后各 24 小时，变化仅供观察" if enough else "样本不足，无法比较")
        else:
            active = db.execute("""SELECT 1 FROM incidents WHERE category=? AND subject=?
                                   AND cleared IS NULL""", (category, r["subject"])).fetchone()
            result = dict(note="同项信号仍存在" if active else "复检时同项信号已消失")
            if category == "work":
                result["receipt"] = work_receipt(db, r["subject"])
                if r["subject"].startswith("payment/"):
                    result["payment"] = db.execute("SELECT status FROM refunds WHERE order_id=?",
                                                   (r["subject"].split("/")[1],)).fetchone()[0]
                    result["note"] = {"processing": "等待支付回执，尚未确认到账", "failed": "退款仍失败，需继续核对",
                                      "settled": "已有模拟到账回执"}[result["payment"]]
        db.execute("UPDATE incidents SET evaluation=?,version=version+1 WHERE id=?", (dump(result), r["id"]))
        event(db, r["id"], now, "evaluated", result)


def page(store, offset=0, limit=20):
    with store.lock:
        db = store.db
        total, waiting = db.execute("""SELECT COUNT(*),COALESCE(SUM(status IN
            ('open','confirmed','executed')),0) FROM incidents""").fetchone()
        rows = db.execute("""SELECT * FROM incidents ORDER BY status IN ('open','confirmed','executed') DESC,
            severity='overdue' DESC, category='olist', id DESC LIMIT ? OFFSET ?""", (limit, offset))
        items = []
        for row in rows:
            item = dict(row)
            item.pop("lease")
            for name in ("facts", "analysis", "evaluation"):
                item[name] = json.loads(item[name]) if item[name] else None
            item["events"] = [dict(e) | {"detail": json.loads(e["detail"])} for e in db.execute(
                "SELECT * FROM incident_events WHERE incident=? ORDER BY id", (row["id"],))]
            items.append(item)
        return dict(items=items, total=total, waiting=waiting, offset=offset,
                    errors=[dict(e) for e in db.execute("SELECT * FROM patrol_health")])
