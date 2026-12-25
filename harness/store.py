"""会话、用户、工单和审计。只在写入阶段持有 SQLite 事务。"""
import json
import math
import sqlite3
import threading
import time
import uuid

from contextlib import contextmanager
from pathlib import Path

from .privacy import redact


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def uid():
    return uuid.uuid4().hex


class Store:
    def __init__(self, path=".harness/service.sqlite", cache=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.lanes = [threading.Lock() for _ in range(64)]
        self.cache = cache
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS sessions(
            owner TEXT, sid TEXT, updated REAL, state TEXT, PRIMARY KEY(owner,sid));
        CREATE TABLE IF NOT EXISTS profiles(owner TEXT PRIMARY KEY, preference TEXT);
        CREATE TABLE IF NOT EXISTS turns(
            id TEXT PRIMARY KEY, owner TEXT, sid TEXT, created REAL, intent TEXT,
            emotion TEXT, priority TEXT, outcome TEXT, follow_up INTEGER,
            latency REAL, ntools INTEGER, version TEXT, degraded INTEGER, trace TEXT);
        CREATE TABLE IF NOT EXISTS tickets(
            id TEXT PRIMARY KEY, owner TEXT, sid TEXT, order_id TEXT, category TEXT,
            reason TEXT, priority TEXT, status TEXT, created REAL, summary TEXT);
        CREATE TABLE IF NOT EXISTS refunds(
            order_id TEXT PRIMARY KEY, owner TEXT, cents INTEGER, source TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS notifications(
            id INTEGER PRIMARY KEY, ticket TEXT, action TEXT, created REAL);
        """)
        from .orders import migrate
        from . import learning
        from .operations import setup
        with self.transaction() as db:
            migrate(db)
            setup(db)
            learning.setup(db)
            from .runtime import setup as setup_runtime
            setup_runtime(db)

    @contextmanager
    def transaction(self):
        with self.lock:
            if not self.db.in_transaction:
                with self.db:
                    self.db.execute("BEGIN IMMEDIATE")
                    yield self.db
                return
            # 嵌套的工具写入与当前节点断点共用一次外层提交。
            self.db.execute("SAVEPOINT tool_write")
            try:
                yield self.db
            except BaseException:
                self.db.execute("ROLLBACK TO tool_write")
                raise
            finally:
                self.db.execute("RELEASE tool_write")

    def rows(self, sql, *args):
        with self.lock:
            return [dict(row) for row in self.db.execute(sql, args)]

    def load(self, owner, sid):
        rows = self.rows("SELECT updated,state FROM sessions WHERE owner=? AND sid=?", owner, sid)
        if not rows or time.time()-rows[0]["updated"] > 1800:
            return {}
        row = rows[0]
        if self.cache is not None:
            try:
                cached = self.cache.get(f"cs:{owner}:{sid}:{row['updated']}")
                if cached:
                    return json.loads(cached)
            except Exception:
                pass  # Redis 暂时不可用，继续从 SQLite 恢复
        return json.loads(row["state"])

    def save(self, t, ms, result=None):
        from . import learning
        updated = time.time()
        state = dump(t.memory)
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?,?)",
                       (t.owner, t.sid, updated, state))
            db.execute("DELETE FROM sessions WHERE updated < ?", (updated-1800,))
            db.execute("INSERT INTO turns VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (t.id, t.owner, t.sid, updated, t.intent, t.emotion, t.priority,
                        t.outcome, int(bool(t.ticket)), ms, len(t.trace), t.version,
                        int(t.degraded), dump(t.trace)))
            if t.inference:
                db.execute("INSERT INTO inference VALUES(?,?)", (t.id, dump(t.inference)))
            learning.record(db, t)
            if result is not None:
                t.run.checkpoint(db, t, result)
        if self.cache is not None:
            try:
                self.cache.setex(f"cs:{t.owner}:{t.sid}:{updated}", 1800, state)
            except Exception:
                pass

    def profile(self, owner):
        pref = self.rows("SELECT preference FROM profiles WHERE owner=?", owner)
        history = self.rows("SELECT intent,outcome FROM turns WHERE owner=? ORDER BY created DESC LIMIT 3", owner)
        return {"preference": pref[0]["preference"] if pref else "标准", "history": history}

    def open_ticket(self, t, reason):
        from . import learning
        from .aftersales import REVIEW, Blocked
        from .decisions import timeline, active_actions
        from .consent import explicit_order
        order_id = t.authorized_order
        with self.transaction() as db:
            if reason == REVIEW:
                if t.degraded:
                    raise Blocked("降级期间暂停退款审核申请")
                if not order_id or explicit_order(t.question) != order_id:
                    raise Blocked("需要客户明确申请整单退款")
                from .aftersales import LIMIT
                from .orders import get_order, eligible
                order = get_order(db, t.owner, order_id)
                if (type(t.review_cents) is not int or t.review_cents != order["实付分"]
                        or t.review_cents <= LIMIT or not eligible(order)):
                    raise Blocked("审核报价或订单资格已变化")
                if db.execute(
                        "SELECT 1 FROM refunds WHERE order_id=?", (order_id,)).fetchone():
                    raise Blocked("该订单不可重复申请")
                found = db.execute("""SELECT id FROM tickets WHERE owner=? AND order_id=?
                    AND reason=? AND status='open'""", (t.owner, order_id, reason)).fetchone()
            else:
                found = db.execute("""SELECT id FROM tickets WHERE owner=? AND sid=? AND order_id=?
                    AND reason=? AND status='open'""", (t.owner, t.sid, order_id, reason)).fetchone()
            key = found[0] if found else uid()[:12]
            if not found:
                actions = active_actions(timeline(db, time.time()))
                guide = actions.get(t.intent if t.intent in ("refund", "complaint") else "negative", "")
                summary = dump({"category": t.intent, "order": order_id, "reason": reason,
                                "consent": order_id if reason == REVIEW else "",
                                "result": "待人工接管", "follow_up": True, "emotion": t.emotion,
                                "cents": t.review_cents, "issue": redact(t.question)[:100], "turn_id": t.id,
                                "guide": guide if t.intent != "security" else "",
                                "advice": learning.advise(self, t) if t.learn else ""})
                db.execute("INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (key, t.owner, t.sid, order_id, t.intent, reason,
                            t.priority, "open", time.time(), summary))
                db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)",
                           (key, "new", time.time()))
            elif t.priority == "urgent":
                db.execute("UPDATE tickets SET priority='urgent' WHERE id=?", (key,))
            return key

    def tickets(self):
        rows = self.rows("""SELECT t.*,c.claimed,a.unnecessary,a.hint FROM tickets t LEFT JOIN claims c
                         ON t.id=c.ticket LEFT JOIN assessments a ON a.ticket=t.id ORDER BY status='open' DESC,
                         priority='urgent' DESC, created DESC""")
        for row in rows:
            row["summary"] = json.loads(row["summary"])
        return rows

    def refunds(self):
        with self.lock:
            records = self.rows("SELECT * FROM refunds ORDER BY created DESC")
            events = self.rows("SELECT * FROM refund_events ORDER BY version")
        timeline = {}
        for item in events:
            timeline.setdefault(item["order_id"], []).append(item)
        return [{**row, "history": timeline.get(row["order_id"], [])} for row in records]

    def trace(self, turn_id):
        rows = self.rows("SELECT * FROM turns WHERE id=?", turn_id)
        if rows:
            row = rows[0]
            row["trace"] = json.loads(row["trace"])
            model = self.rows("SELECT detail FROM inference WHERE turn_id=?", turn_id)
            row["inference"] = json.loads(model[0]["detail"]) if model else []
            row["interruptions"] = self.rows(
                "SELECT attempt,node,error,created FROM interruptions WHERE turn_id=? ORDER BY attempt",turn_id)
            return row

    def rate(self, owner, sid, turn_id, helpful):
        with self.transaction() as db:
            found = db.execute("SELECT 1 FROM turns WHERE owner=? AND sid=? AND id=?",
                               (owner,sid,turn_id)).fetchone()
            if not found:
                return False
            db.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?)", (turn_id,int(helpful),time.time()))
            return True

    def quality(self):
        summary = self.rows("""SELECT COUNT(*) samples,COALESCE(SUM(helpful),0) helpful
                               FROM feedback""")[0]
        # 只记录问题轮次和失败类型，避免二次复制对话。
        summary["review"] = self.rows("""SELECT t.id,t.intent,t.outcome,t.degraded,f.helpful
            ,t.trace FROM turns t LEFT JOIN feedback f ON f.turn_id=t.id
            WHERE f.helpful=0 OR t.degraded=1 OR t.outcome IN ('failed','clarify')
            ORDER BY t.created DESC LIMIT 20""")
        for row in summary["review"]:
            row["tools"] = [item["tool"] for item in json.loads(row.pop("trace"))]
        return summary

    def stats(self):
        from . import learning
        rows = self.rows("SELECT outcome,latency,ntools,degraded FROM turns ORDER BY latency")
        n = len(rows)
        from .runtime import usage
        calls = (e for row in self.rows("SELECT detail FROM inference") for e in json.loads(row["detail"]))
        recovery = self.rows("""SELECT COUNT(*) interrupted,
            COALESCE(SUM(status='done'),0) recovered FROM runs
            WHERE attempts>1 OR status='failed'""")[0]
        return {"turns": n, "usage": usage(calls), "recovery": recovery, "quality": self.quality(), "business": learning.metrics(self),
                "automation_rate": round(sum(r["outcome"] == "resolved" for r in rows)/(n or 1), 3),
                "avg_tool_calls": round(sum(r["ntools"] for r in rows)/(n or 1), 2),
                "p95_ms": rows[math.ceil(.95*n)-1]["latency"] if n else 0,
                "degraded": sum(r["degraded"] for r in rows),
                "by_intent": {r["intent"]: r["n"] for r in self.rows(
                    "SELECT intent,count(*) AS n FROM turns GROUP BY intent")}}
