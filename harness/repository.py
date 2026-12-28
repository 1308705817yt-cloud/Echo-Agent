"""工单与退款的数据访问。使用调用方持有的连接，不自行提交事务。"""
import json
from .common import dump


class AfterSalesRepository:
    def __init__(self, db):
        self.db = db

    def open_case(self, owner, oid, reason, *, sid=None, topic=None, product="", issue=None):
        sql = "SELECT * FROM tickets WHERE owner=? AND order_id=? AND reason=? AND status='open'"
        params = [owner, oid, reason]
        if sid is not None:
            sql += " AND sid=?"
            params.append(sid)
        if topic is not None:
            sql += """ AND json_extract(summary,'$.topic')=?
                       AND coalesce(json_extract(summary,'$.product'),'')=?"""
            params.extend((topic, product))
        if issue is not None:
            sql += " AND json_extract(summary,'$.issue')=?"
            params.append(issue)
        return self.db.execute(sql + " ORDER BY created DESC,rowid DESC LIMIT 1", params).fetchone()

    def pending_case(self, ticket):
        return self.db.execute("SELECT * FROM tickets WHERE id=? AND status='open'", (ticket,)).fetchone()

    def customer_case(self, owner, *, ticket="", oid="", category=""):
        if ticket:
            return self.db.execute("SELECT * FROM tickets WHERE id=? AND owner=?", (ticket, owner)).fetchone()
        if category:
            return self.db.execute("""SELECT * FROM tickets WHERE owner=? AND order_id=? AND category=?
                ORDER BY created DESC LIMIT 1""", (owner, oid, category)).fetchone()
        if oid:
            return self.db.execute("""SELECT * FROM tickets WHERE owner=? AND order_id=?
                AND category!='refund' ORDER BY created DESC,rowid DESC LIMIT 1""", (owner, oid)).fetchone()
        return self.db.execute("SELECT * FROM tickets WHERE owner=? ORDER BY created DESC LIMIT 1",
                               (owner,)).fetchone()

    @staticmethod
    def summary(row):
        return json.loads(row["summary"])

    def priority(self, ticket, value):
        self.db.execute("UPDATE tickets SET priority=? WHERE id=?", (value, ticket))

    def append_message(self, turn_id, ticket, created, message):
        self.db.execute("""INSERT INTO ticket_messages(turn_id,ticket,created,message)
            VALUES(?,?,?,?) ON CONFLICT(turn_id) DO NOTHING""", (turn_id, ticket, created, message))

    def claim(self, ticket, now, deadline):
        self.db.execute("INSERT OR IGNORE INTO claims VALUES(?,?,?)", (ticket, now, deadline))

    def reply(self, ticket, now, note):
        self.db.execute("INSERT INTO staff_replies(ticket,created,note) VALUES(?,?,?)", (ticket, now, note))

    def claimed(self, ticket):
        return self.db.execute("SELECT 1 FROM claims WHERE ticket=?", (ticket,)).fetchone() is not None

    def save_case(self, ticket, status, summary):
        self.db.execute("UPDATE tickets SET status=?,summary=? WHERE id=?", (status, dump(summary), ticket))

    def notify(self, ticket, action, now):
        self.db.execute("INSERT INTO notifications(ticket,action,created) VALUES(?,?,?)", (ticket, action, now))

    def clear_alerts(self, now, *tasks):
        self.db.executemany("UPDATE work_alerts SET cleared=? WHERE task=? AND cleared IS NULL",
                            [(now, task) for task in tasks])

    def refund(self, oid, *, owner=None):
        if owner is not None:
            return self.db.execute("SELECT * FROM refunds WHERE owner=? AND order_id=?", (owner, oid)).fetchone()
        return self.db.execute("SELECT * FROM refunds WHERE order_id=?", (oid,)).fetchone()

    def insert_refund(self, owner, oid, cents, source, now):
        return bool(self.db.execute("""INSERT INTO refunds(order_id,owner,cents,source,created)
            VALUES(?,?,?,?,?) ON CONFLICT(order_id) DO NOTHING""", (oid, owner, cents, source, now)).rowcount)

    def update_refund(self, oid, previous, version, status):
        return self.db.execute("""UPDATE refunds SET status=?,version=version+1
            WHERE order_id=? AND status=? AND version=?""", (status, oid, previous, version)).rowcount == 1

    def refund_event(self, oid, version, status, now):
        self.db.execute("INSERT INTO refund_events VALUES(?,?,?,?)", (oid, version, status, now))
