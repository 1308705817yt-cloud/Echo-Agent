"""巡检闭环、账本与自主调查边界。所有模型均为本地替身。"""
from tests.retail_helpers import handoff, cancel
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness import alerts, decisions, operations, signals
from harness.aftersales import transition, lookup
from harness.api import create_app
from harness.common import Blocked
from harness.decisions import DAY
from harness.knowledge import Knowledge
from harness.patrol_agent import Investigator
from harness.service import Service
from harness.store import Store


def query(name):
    return dict(sufficient=False, tool=name)


def answer(*names):
    return dict(sufficient=True, reason="仅为可能原因", suggestion="请对账", references=list(names))


class Model:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.requests = []

    def ask(self, prompt, data, **kwargs):
        self.requests.append(data)
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        return SimpleNamespace(content=json.dumps(step))


class Patrol(TestCase):
    def setUp(self):
        self.enterContext(patch("harness.olist_monitor.snapshot", return_value={"signals": {}}))
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.svc = Service(self.store)
        self.kb = self.svc.tools.kb
        self.now = time.time()

    def scan(self, at=None):
        return operations.scan(self.store, at or self.now, kb=self.kb)

    def item(self, branch):
        return next(i for i in alerts.page(self.store)["items"] if i["category"] == branch)

    def act(self, row, name, at=None, owner="值班甲"):
        return alerts.act(self.store, row["id"], name, row["version"], owner, "工单记录已核对", at or self.now)

    def agent(self, *steps, limit=12):
        return Investigator(SimpleNamespace(store=self.store, tools=SimpleNamespace(kb=self.kb),
                                             model=Model(*steps)), limit)

    def turns(self, n, at, intent="faq", bad=False):
        with self.store.transaction() as db:
            for i in range(n):
                key = f"{at}-{i}"
                trace = [dict(tool="search_policy", status="SUCCESS", arguments={"q": "不可外发"})]
                db.execute("""INSERT INTO turns(id,owner,sid,created,intent,outcome,degraded,trace)
                    VALUES(?,?,?,?,?,?,?,?)""", (key, "private", "private", at, intent,
                    "resolved", 0, json.dumps(trace)))
                db.execute("INSERT INTO contacts(turn_id,topic) VALUES(?,'配送')", (key,))
                if bad:
                    db.execute("INSERT INTO feedback VALUES(?,0,?)", (key, at))

    def complaint(self):
        self.turns(15, self.now-2*DAY)
        self.turns(6, self.now-50, intent="complaint")
        self.scan()

    def quality(self):
        self.turns(6, self.now-50, bad=True)
        self.scan()

    def test_urgent_alert_survives_business_failure_and_work_never_calls_model(self):
        handoff(self.store, urgent=True)
        self.now = time.time()
        with patch.object(decisions, "patrol", side_effect=RuntimeError("内部数据")):
            self.assertEqual(self.scan()["errors"], {"business": "RuntimeError"})
        self.assertEqual(self.item("work")["investigation"], "rule")
        self.assertNotIn("内部数据", str(alerts.page(self.store)))
        self.assertEqual(self.scan()["raised"], 0)
        self.assertEqual(alerts.page(self.store)["errors"], [])
        self.assertFalse(self.agent().run_one())
        self.assertEqual(alerts.page(self.store)["total"], 1)

    def test_duplicate_severity_change_claim_reply_and_resolution(self):
        key = handoff(self.store)
        created = self.store.tickets()[0]["created"]
        self.scan(created+96*60)
        first = self.item("work")
        self.scan(created+120*60)
        urgent = self.item("work")
        self.assertEqual(urgent["id"], first["id"])
        self.assertEqual(urgent["severity"], "overdue")
        with self.assertRaises(Blocked):
            self.act(first, "confirm")
        operations.claim(self.store, key, created+121*60)
        self.scan(created+122*60)
        self.assertEqual(self.item("work")["subject"], "reply/"+key)
        self.assertEqual(operations.dashboard(self.store, created+122*60)["responded"], 0)
        operations.reply(self.store, key, "我们正在核对", created+123*60)
        self.assertEqual(lookup(self.store,self.store.tickets()[0]["owner"],ticket=key)["note"], "我们正在核对")
        self.scan(created+124*60)
        self.assertEqual(alerts.page(self.store)["waiting"], 0)
        self.scan(created+400*60)
        board = operations.dashboard(self.store, created+400*60)
        self.assertEqual((board["overdue"], board["responded"], board["on_time"]), (1,1,0))
        self.assertEqual(self.item("work")["subject"], "resolve/"+key)

    def test_refund_cannot_report_execution_before_receipt(self):
        oid = cancel(self.store)
        transition(self.store, oid, "fail", 0)
        self.now = time.time()
        self.scan()
        self.act(self.item("work"), "confirm")
        with self.assertRaises(Blocked):
            self.act(self.item("work"), "execute")
        self.assertEqual(self.store.refunds()[0]["version"], 1)
        transition(self.store, oid, "retry", 1)
        self.now = time.time()
        self.scan()
        self.act(self.item("work"), "execute")
        self.scan()
        r = self.item("work")
        self.assertEqual(r["evaluation"]["payment"], "processing")
        self.assertEqual(r["evaluation"]["receipt"]["version"], 2)
        self.act(r, "review")
        self.assertEqual(self.item("work")["status"], "reviewed")
        transition(self.store, oid, "fail", 2)
        self.scan(time.time())
        self.assertEqual(self.item("work")["subject"], f"payment/{oid}/3")

    def test_natural_recovery_cannot_create_savings_including_legacy_reports(self):
        self.complaint()
        with self.store.transaction() as db:
            db.execute("UPDATE decisions SET report=json_remove(report,'$.applied')")
        self.turns(6, self.now+100)
        self.scan(self.now+DAY)
        r = self.item("business")
        self.assertEqual(r["status"], "recovered")
        self.assertIsNone(r["evaluation"])
        raw = json.loads(self.store.rows("SELECT review FROM decisions")[0]["review"])[0]
        self.assertEqual(raw["delta"], -1)
        self.assertNotIn("actual", raw)
        self.assertNotIn("observation", raw)

    def test_review_uses_execution_time_and_requires_owner_and_measurement(self):
        self.complaint()
        row = self.item("business")
        with self.assertRaises(Blocked):
            self.act(row, "execute")
        self.act(row, "confirm")
        row = self.item("business")
        with self.assertRaises(Blocked):
            self.act(row, "execute", owner="另一负责人")
        self.act(row, "execute", self.now+500)
        self.turns(7, self.now+DAY+200)
        self.scan(self.now+DAY)
        with self.assertRaises(Blocked):
            self.act(self.item("business"), "review", self.now+DAY)
        self.scan(self.now+DAY+500)
        row = self.item("business")
        self.assertEqual(row["evaluation"]["after"]["n"], 7)
        self.assertEqual(row["evaluation"]["delta"], -1)
        self.assertNotIn("saved", str(row))
        self.act(row, "review", self.now+DAY+510)
        self.assertEqual(self.item("business")["status"], "reviewed")

    def test_low_volume_and_same_window_are_not_credited(self):
        self.quality()
        self.act(self.item("quality"), "confirm")
        self.act(self.item("quality"), "execute")
        self.turns(1, self.now+1)
        self.scan(self.now+DAY)
        self.scan(self.now+DAY+1)
        r = self.item("quality")
        self.assertIsNone(r["evaluation"]["delta"])
        self.assertEqual(sum(e["action"] == "evaluated" for e in r["events"]), 1)

    def test_knowledge_changes_conflicts_and_empty_sections(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"policy.md"
            path.write_text("# 配送\n"+"正文。"*400)
            self.kb = Knowledge(path.parent)
            self.assertFalse(signals.knowledge(self.kb))
            path.write_text("# 配送\n当天\n# 配送\n次日\n# 退货\n")
            self.scan()
            self.assertEqual({r["subject"] for r in alerts.page(self.store)["items"]},
                             {"index", "title/配送", "empty/policy.md/退货"})
            agent = self.agent(query("versions"), answer("versions"))
            self.assertTrue(agent.run_one())
            path.write_text("# 配送\n次日")
            self.kb = Knowledge(path.parent)
            self.scan()
            self.assertEqual(alerts.page(self.store)["waiting"], 0)

    def test_quality_agent_chains_read_only_evidence_and_redacts_trace(self):
        self.quality()
        agent = self.agent(query("samples"), query("history"), answer("samples", "history"))
        self.assertTrue(agent.run_one())
        self.assertFalse(agent.run_one())
        self.assertEqual(len(agent.model.requests), 3)
        self.assertEqual(set(agent.model.requests[-1]["已查证据"]), {"samples", "history"})
        self.assertNotIn("不可外发", str(agent.model.requests))
        self.assertNotIn("private", str(agent.model.requests))
        self.assertEqual(self.item("quality")["investigation"], "complete")
        self.assertFalse(self.store.refunds())

    def test_agent_refuses_writes_empty_evidence_and_repeated_calls(self):
        self.complaint()
        for steps in [(query("approve_refund"),), (answer("trend"),),
                      (query("segments"), query("segments")), (query("refund_states"), answer("refund_states"))]:
            agent = self.agent(*steps)
            row = self.item("business")
            if row["investigation"] == "failed":
                agent.retry(row["id"], row["version"])
            self.assertTrue(agent.run_one())
            self.assertEqual(self.item("business")["investigation"], "failed")
        self.assertFalse(self.store.refunds())
        self.assertEqual(self.item("business")["status"], "open")

    def test_missing_data_and_retry_history(self):
        self.quality()
        agent = self.agent(query("samples"), dict(sufficient=False, missing="缺少业务上下文"),
                           query("samples"), answer("无效引用"), answer("samples"))
        agent.run_one()
        row = self.item("quality")
        self.assertEqual(row["investigation"], "insufficient")
        agent.retry(row["id"], row["version"])
        agent.run_one()
        final = self.item("quality")
        self.assertEqual(final["investigation"], "complete")
        self.assertIn("insufficient", [e["action"] for e in final["events"]])
        self.assertIn("上轮校验", agent.model.requests[-1])

    def test_timeout_and_budget_are_persistent(self):
        self.quality()
        agent = self.agent(query("samples"), TimeoutError("机密"), limit=2)
        agent.run_one()
        row = self.item("quality")
        self.assertEqual(row["investigation"], "failed")
        self.assertNotIn("机密", str(row))
        self.assertIn("samples", row["analysis"]["evidence"])
        restarted = self.agent(limit=2)
        restarted.retry(row["id"], row["version"])
        self.assertFalse(restarted.run_one())
        self.assertEqual(restarted.usage()["used"], 2)
        limited = self.agent(query("samples"), answer("samples"), limit=3)
        limited.run_one()
        self.assertEqual(limited.usage()["used"], 3)
        self.assertEqual(len(limited.model.requests), 1)
        self.assertIn("上限", self.item("quality")["analysis"]["missing"])

    def test_model_does_not_lock_store_or_overwrite_human_action(self):
        self.quality()
        agent = self.agent(query("samples"))
        entered, release = Event(), Event()
        def slow(*args, **kwargs):
            entered.set()
            release.wait(2)
            return SimpleNamespace(content=json.dumps(query("samples")))
        agent.model.ask = slow
        with ThreadPoolExecutor(2) as pool:
            pending = pool.submit(agent.run_one)
            self.assertTrue(entered.wait(1))
            try:
                self.assertFalse(pool.submit(agent.run_one).result(timeout=1))
                self.act(self.item("quality"), "confirm")
            finally:
                release.set()
            pending.result(timeout=1)
        self.assertEqual(self.item("quality")["investigation"], "stopped")
        self.assertEqual(self.item("quality")["status"], "confirmed")

    def test_lease_recovery_reuses_committed_evidence(self):
        self.quality()
        agent = self.agent(answer("samples"))
        row = agent.take()
        with self.store.transaction() as db:
            db.execute("UPDATE incidents SET lease=1,analysis=? WHERE id=?",
                (json.dumps(dict(evidence={"samples": [1]}, rounds=1)), row["id"]))
        self.assertTrue(agent.run_one())
        self.assertEqual(agent.model.requests[0]["已查证据"], {"samples":[1]})
        self.assertNotIn("samples", agent.model.requests[0]["可用工具"])

    def test_staff_only_and_event_trigger_before_timer(self):
        base = "/api/operations/alerts"
        with TestClient(create_app(self.svc, "secret")) as api:
            self.assertEqual(api.get(base).status_code, 403)
            for path in [base+"/1", base+"/1/retry","/api/tickets/id/reply","/api/operations/investigation"]:
                self.assertEqual(api.post(path, json={}).status_code,403)
            api.headers["Authorization"] = "Bearer secret"
            self.assertEqual(api.post("/api/operations/investigation", json={"limit":3}).status_code, 409)
            api.post("/api/operations/scan")
            key = handoff(self.store, urgent=True)
            from tests.retail_helpers import customer
            _, sid, oid, token = customer(self.store)
            response = api.post("/api/chat", headers={"X-Customer-Token": token},
                                json={"session_id": sid, "question": oid})
            self.assertEqual(response.status_code, 200)
            until = time.monotonic()+3
            while time.monotonic()<until:
                data = api.get(base).json()
                if data["waiting"]:
                    break
                time.sleep(.03)
            self.assertEqual(data["waiting"], 1)
            r = data["items"][0]
            url = base+"/"+str(r["id"])
            payload = dict(action="confirm",version=r["version"],owner="甲",note="核查")
            self.assertEqual(api.post(url,json=payload).status_code,200)
            self.assertEqual(api.post(url,json=payload).status_code,409)
            ticket = "/api/tickets/"+key
            self.assertEqual(api.post(ticket+"/claim").status_code,200)
            self.assertEqual(api.post(ticket+"/reply",json={"note":"请核对"}).status_code,200)
            self.assertEqual(api.get("/api/operations").json()["responded"], 1)

    def test_execution_freezes_baseline_even_when_feedback_is_revised(self):
        self.quality()
        self.act(self.item("quality"), "confirm")
        self.act(self.item("quality"), "execute")
        with self.store.transaction() as db:
            db.execute("UPDATE feedback SET helpful=1,created=?", (self.now+50,))
        self.turns(8, self.now+100)
        self.scan(self.now+DAY)
        result = self.item("quality")["evaluation"]
        self.assertEqual(result["before"]["count"], 6)
        self.assertEqual(result["after"]["count"], 0)
        self.assertEqual(result["delta"], -1)

    def test_admin_switch_processes_pending_investigations_and_no_new_calls_on_rescan(self):
        self.quality()
        fake = Model(query("samples"), answer("samples"))
        service = Service(self.store, fake)
        with patch.dict("os.environ", HARNESS_PATROL_DAILY_CALLS="0"):
            app = create_app(service, "staff")
        with TestClient(app, headers={"Authorization":"Bearer staff"}) as api:
            path = "/api/operations/investigation"
            api.post("/api/operations/scan")
            self.assertEqual(fake.requests, [])
            self.assertEqual(api.post(path,json={"limit":121}).status_code,422)
            self.assertEqual(api.post(path,json={"limit":3}).status_code,200)
            until=time.monotonic()+3
            while time.monotonic()<until and self.item("quality")["investigation"]!="complete":
                time.sleep(.02)
            self.assertEqual(self.item("quality")["investigation"],"complete")
            api.post("/api/operations/scan")
            self.assertEqual(api.post(path,json={"limit":0}).json()["used"],2)

    def test_reopen_preserves_history_dedup_and_budget(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"patrol.sqlite"
            with self.store.lock:
                self.quality()
                self.agent(query("samples"), answer("samples")).run_one()
                self.act(self.item("quality"), "confirm")
                with closing(sqlite3.connect(path)) as dest:
                    self.store.db.backup(dest)
            reopened = Store(path)
            with closing(reopened.db):
                operations.scan(reopened,self.now+10,kb=self.kb)
                page = alerts.page(reopened)
                self.assertEqual(page["total"], 1)
                self.assertEqual(page["items"][0]["owner"], "值班甲")
                self.assertEqual(page["items"][0]["analysis"]["references"], ["samples"])
                self.assertEqual(Investigator(Service(reopened)).usage()["used"], 2)
