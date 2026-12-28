"""单轮执行限制和 SQLite 断点。只在同一客户、会话、请求和输入下续跑。"""
import json
import os
import time
from dataclasses import asdict
from hashlib import sha256

from .checkpoint import Checkpoint, restore_completed
from .state import Trace
from .common import Blocked, dump, uid


class Conflict(Exception):
    """请求冲突。客户端不得通过替换请求编号重放写入。"""


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS runs(
        owner TEXT, sid TEXT, request_id TEXT, digest TEXT NOT NULL, turn_id TEXT UNIQUE,
        status TEXT NOT NULL, updated REAL NOT NULL, lease TEXT, attempts INTEGER NOT NULL,
        snapshot TEXT, result TEXT, PRIMARY KEY(owner,sid,request_id))""")
    db.execute("CREATE INDEX IF NOT EXISTS runs_session ON runs(owner,sid)")
    db.execute("""CREATE TABLE IF NOT EXISTS run_traces(
        turn_id TEXT PRIMARY KEY, tools TEXT NOT NULL, events TEXT NOT NULL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS interruptions(
        turn_id TEXT, attempt INTEGER, node TEXT, error TEXT, created REAL,
        PRIMARY KEY(turn_id,attempt))""")


def limit(name, default):
    value = int(os.getenv(name, default))
    if value <= 0:
        raise ValueError(f"{name} 必须为正整数")
    return value


def token_limit():
    return limit("HARNESS_TOKEN_BUDGET", 32768)


def request_size(messages, options):
    return len(dump([messages, options]).encode()) + 96


def model_budget(messages, options, execution=None, *, remaining=None):
    """发送前按 UTF-8 字节保守预留，返回后按提供商上报结算。"""
    if remaining is None:
        remaining = execution.token_limit - execution.charged_tokens if execution else token_limit()
    estimate = request_size(messages, options)
    remaining -= estimate
    if remaining < 128:
        raise Blocked("本轮模型预算不足")
    options["max_tokens"] = min(remaining, 2048, options.get("max_tokens", 1024))
    return estimate + options["max_tokens"]


def restore_trace(row):
    """审计缺失或格式损坏只标记日志不完整，绝不据此还原业务证据。"""
    trace = Trace()
    for key in ("tools", "events"):
        try:
            records = json.loads(row[key]) if row else None
        except (ValueError, TypeError, RecursionError):
            records = None
        if isinstance(records, list) and all(isinstance(item, dict) for item in records):
            getattr(trace, key).extend(records)
        else:
            trace.record(dict(stage="audit_gap", section=key))
    return trace


class Run:
    def __init__(self, store, turn, request_id, mode):
        self.store = store
        self.key = turn.request.owner, turn.request.sid, request_id
        self.digest = sha256(dump([mode, turn.request.version, turn.request.question]).encode()).hexdigest()
        self.lease = uid()
        turn.execution.max_steps = limit("HARNESS_MAX_STEPS", 24 if mode.endswith(":tasks") else 10)
        turn.execution.tool_limit = limit("HARNESS_MAX_TOOLS", 16)
        turn.execution.token_limit = token_limit()
        self.current = "start"

    def begin(self, t):
        now = time.time()
        with self.store.transaction() as db:
            row = db.execute("SELECT rowid,* FROM runs WHERE owner=? AND sid=? AND request_id=?", self.key).fetchone()
            if row:
                if row["digest"] != self.digest:
                    raise Conflict("请求编号已绑定其他输入或运行模式")
                if row["status"] == "done":
                    return json.loads(row["result"])
            head = db.execute("SELECT rowid,* FROM runs WHERE owner=? AND sid=? ORDER BY rowid DESC LIMIT 1",
                              self.key[:2]).fetchone()
            if head and head["status"] == "running" and now-head["updated"] < 120:
                raise Conflict("会话正在执行，请稍后使用相同请求编号重试")
            if row:
                if row["rowid"] != head["rowid"] or now-row["updated"] > 1800:
                    raise Conflict("断点已过期或会话已推进，请重新确认业务状态")
                t.id = row["turn_id"]
                if row["snapshot"]:
                    try:
                        state = json.loads(row["snapshot"])
                        if not isinstance(state, dict):
                            raise ValueError("无效断点")
                        if "schema" in state:
                            Checkpoint(**state).restore(t)
                            audit = db.execute("SELECT * FROM run_traces WHERE turn_id=?", (t.id,)).fetchone()
                            t.trace = restore_trace(audit)
                        else:
                            restore_completed(t, state)
                    except (ValueError, TypeError, KeyError) as exc:
                        raise Conflict("断点已失效，请先核对业务状态") from exc
                self.attempt = row["attempts"] + 1
                t.trace.record(dict(stage="resume", attempt=self.attempt, completed=list(t.execution.route)))
                db.execute("""UPDATE runs SET status='running',lease=?,updated=?,attempts=?
                    WHERE turn_id=?""", (self.lease, now, self.attempt, t.id))
            else:
                self.attempt = 1
                db.execute("""INSERT INTO runs VALUES(?,?,?,?,?,'running',?,?,1,NULL,NULL)""",
                           (*self.key, self.digest, t.id, now, self.lease))
        return None

    def checkpoint(self, db, t, result=None):
        state = dump(asdict(Checkpoint.capture(t))) if result is None else None
        saved = db.execute("""UPDATE runs SET snapshot=?,result=?,updated=?,status=?
            WHERE turn_id=? AND lease=? AND status='running' AND rowid=(
            SELECT MAX(rowid) FROM runs WHERE owner=? AND sid=?)""",
            (state, dump(result) if result else None, time.time(), "done" if result else "running",
             t.id, self.lease, t.request.owner, t.request.sid))
        if not saved.rowcount:
            raise Conflict("本次执行已失效")
        if result is None:
            db.execute("INSERT OR REPLACE INTO run_traces VALUES(?,?,?)",
                       (t.id, dump(t.trace.tools), dump(t.trace.events)))
        else:
            db.execute("DELETE FROM run_traces WHERE turn_id=?", (t.id,))

    def failed(self, t, error):
        with self.store.transaction() as db:
            if db.execute("""UPDATE runs SET status='failed',updated=?
                    WHERE turn_id=? AND lease=? AND status='running'""", (time.time(), t.id, self.lease)).rowcount:
                db.execute("INSERT INTO interruptions VALUES(?,?,?,?,?)",
                           (t.id, self.attempt, self.current, type(error).__name__, time.time()))


def usage(events):
    """按上报用量和显式配置单价估算。缺失用量或单价时不猜测费用。"""
    calls = [e for e in events if e.get("request")]
    measured = [e for e in calls if "input_tokens" in e and "output_tokens" in e]
    incoming = sum(e["input_tokens"] for e in measured)
    outgoing = sum(e["output_tokens"] for e in measured)
    cost = 0 if not calls else None
    if calls and len(measured) == len(calls):
        rates = [os.getenv(k) for k in ("HARNESS_INPUT_CNY_PER_M", "HARNESS_OUTPUT_CNY_PER_M")]
        if all(rates):
            import math
            try:
                a, b = map(float, rates)
            except ValueError:
                a, b = -1, -1
            if all(math.isfinite(x) and x >= 0 for x in (a, b)):
                cost = round((incoming*a + outgoing*b)/1_000_000, 8)
    return dict(requests=len(calls), measured=len(measured), input_tokens=incoming,
                output_tokens=outgoing, tokens=incoming+outgoing, cost_cny=cost)
