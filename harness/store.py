"""会话、用户、工单和审计。只在写入阶段持有 SQLite 事务。"""
import json
import math
import os
import sqlite3
import threading
import time

from contextlib import contextmanager
from pathlib import Path

from .common import dump


class Store:
    def __init__(self, path=".harness/retail.sqlite", cache=None, *, empty=False):
        fixture = os.getenv("HARNESS_REPLAY_DIR") if not empty else None
        self.retail = not (fixture or empty)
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
        CREATE TABLE IF NOT EXISTS ticket_messages(
            turn_id TEXT PRIMARY KEY, ticket TEXT NOT NULL, created REAL NOT NULL, message TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS ticket_messages_by_ticket ON ticket_messages(ticket,created);
        CREATE TABLE IF NOT EXISTS refunds(
            order_id TEXT PRIMARY KEY, owner TEXT, cents INTEGER, source TEXT, created REAL);
        CREATE TABLE IF NOT EXISTS notifications(
            id INTEGER PRIMARY KEY, ticket TEXT, action TEXT, created REAL);
        """)
        from .orders import migrate
        from . import learning
        from .operations import setup
        with self.transaction() as db:
            if fixture and db.execute("SELECT 1 FROM sqlite_master WHERE name='retail_source'").fetchone():
                raise ValueError("归档回归不能向零售业务库写入样本")
            migrate(db, fixture)
            if self.retail:
                from .retail_data import install
                install(db)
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

    def invalidate_quote(self, db, owner, sid):
        # 缓存版本与失效同步更新，避免从旧 Redis 键取回已撤销的报价。
        now = time.time()
        db.execute("""UPDATE sessions SET state=json_remove(state,'$.pending'),
                      updated=max(updated+0.000001,?)
                      WHERE owner=? AND sid=? AND updated>=?
                      AND json_type(state,'$.pending') IS NOT NULL""", (now, owner, sid, now - 1800))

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

    def save(self, db, record):
        from . import learning
        db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?,?)",
                   (record.owner, record.sid, record.updated, record.session))
        db.execute("DELETE FROM sessions WHERE updated < ?", (record.updated-1800,))
        db.execute("INSERT INTO turns VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (record.id, record.owner, record.sid, record.updated, record.intent, record.emotion,
                    record.priority, record.outcome, int(bool(record.ticket)), record.latency_ms,
                    record.tool_count, record.version, int(record.degraded), record.tools))
        if record.events:
            db.execute("INSERT INTO inference VALUES(?,?)", (record.id, record.events))
        learning.record(db, record)

    def cache_session(self, record):
        if self.cache is not None:
            try:
                key = f"cs:{record.owner}:{record.sid}:{record.updated}"
                self.cache.setex(key, 1800, record.session)
            except Exception:
                pass

    def set_preference(self, owner, preference):
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?)", (owner, preference))

    def profile(self, owner):
        pref = self.rows("SELECT preference FROM profiles WHERE owner=?", owner)
        history = self.rows("SELECT intent,outcome FROM turns WHERE owner=? ORDER BY created DESC LIMIT 3", owner)
        return {"preference": pref[0]["preference"] if pref else "标准", "history": history}

    def open_ticket(self, db, key, owner, sid, order_id, category, reason, priority, summary):
        now = time.time()
        db.execute("INSERT INTO tickets VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (key, owner, sid, order_id, category, reason, priority, "open", now, dump(summary)))
        db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)", (key, "new", now))

    def tickets(self):
        rows = self.rows("""SELECT t.*,c.claimed,a.unnecessary,a.hint FROM tickets t LEFT JOIN claims c
                         ON t.id=c.ticket LEFT JOIN assessments a ON a.ticket=t.id ORDER BY status='open' DESC,
                         priority='urgent' DESC, created DESC""")
        messages = {}
        for entry in self.rows("SELECT * FROM ticket_messages ORDER BY created,rowid"):
            messages.setdefault(entry.pop("ticket"), []).append(entry)
        for row in rows:
            row["summary"] = json.loads(row["summary"])
            row["messages"] = messages.get(row["id"], [])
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
