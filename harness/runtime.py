"""单轮执行限制和 SQLite 断点。只在同一客户、会话、请求和输入下续跑。"""
import json
import os
import time
from dataclasses import asdict
from hashlib import sha256

from .orders import Blocked
from .store import dump, uid


class Conflict(Exception):
    """请求冲突。客户端不得通过替换请求编号重放写入。"""


def setup(db):
    db.execute("""CREATE TABLE IF NOT EXISTS runs(
        owner TEXT, sid TEXT, request_id TEXT, digest TEXT NOT NULL, turn_id TEXT UNIQUE,
        status TEXT NOT NULL, updated REAL NOT NULL, lease TEXT, attempts INTEGER NOT NULL,
        snapshot TEXT, result TEXT, PRIMARY KEY(owner,sid,request_id))""")
    db.execute("CREATE INDEX IF NOT EXISTS runs_session ON runs(owner,sid)")
    db.execute("""CREATE TABLE IF NOT EXISTS interruptions(
        turn_id TEXT, attempt INTEGER, node TEXT, error TEXT, created REAL,
        PRIMARY KEY(turn_id,attempt))""")


def limit(name, default):
    value = int(os.getenv(name, default))
    if value <= 0:
        raise ValueError(f"{name} 必须为正整数")
    return value


def model_budget(messages, options, events):
    """发送前按 UTF-8 字节保守预留，返回后按提供商上报结算。"""
    cap = limit("HARNESS_TOKEN_BUDGET", 32768)
    used = sum(e.get("charged_tokens", 0) for e in events)
    estimate = len(dump([messages, options]).encode()) + 96
    remaining = cap - used - estimate
    if remaining < 128:
        raise Blocked("本轮模型预算不足")
    options["max_tokens"] = min(remaining, 1024, options.get("max_tokens", 1024))
    return estimate + options["max_tokens"]


class Run:
    def __init__(self, store, turn, request_id, mode):
        self.store = store
        self.key = turn.owner, turn.sid, request_id
        self.digest = sha256(dump([mode, turn.version, turn.question]).encode()).hexdigest()
        self.original = turn.question
        self.lease = uid()
        self.max_steps = limit("HARNESS_MAX_STEPS", 10)
        self.tool_limit = limit("HARNESS_MAX_TOOLS", 16)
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
                    state = json.loads(row["snapshot"])
                    if state["intent"] in ("security", "restricted"):
                        t.question = "[敏感内容已省略]"
                    elif state.get("bound_question"):
                        t.question = state.pop("bound_question")
                    vars(t).update(state)
                self.attempt = row["attempts"] + 1
                t.inference.append(dict(stage="resume", attempt=self.attempt, completed=list(t.route)))
                db.execute("""UPDATE runs SET status='running',lease=?,updated=?,attempts=?
                    WHERE turn_id=?""", (self.lease, now, self.attempt, t.id))
            else:
                self.attempt = 1
                db.execute("""INSERT INTO runs VALUES(?,?,?,?,?,'running',?,?,1,NULL,NULL)""",
                           (*self.key, self.digest, t.id, now, self.lease))
        t.run = self
        return None

    def checkpoint(self, db, t, result=None):
        state = None
        if result is None:
            fields = asdict(t)
            fields.pop("question")
            if t.question != self.original and t.intent not in ("security", "restricted"):
                fields["bound_question"] = t.question
            # 用户原句由重试请求重新提供，断点内的分句同样需要脱敏。
            from .privacy import redact
            if redact(t.question) != t.question:
                for field in ("parts", "excluded"):
                    fields[field] = [redact(value) for value in fields[field]]
                for field in ("focus", "refund_part"):
                    fields[field] = redact(fields[field])
            state = dump(fields)
        saved = db.execute("""UPDATE runs SET snapshot=?,result=?,updated=?,status=?
            WHERE turn_id=? AND lease=? AND status='running' AND rowid=(
            SELECT MAX(rowid) FROM runs WHERE owner=? AND sid=?)""",
            (state, dump(result) if result else None, time.time(), "done" if result else "running",
             t.id, self.lease, t.owner, t.sid))
        if not saved.rowcount:
            raise Conflict("本次执行已失效")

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
