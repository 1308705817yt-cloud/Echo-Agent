from tests.retail_helpers import handoff, cancel
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fastapi.testclient import TestClient

from harness import operations
from harness.aftersales import transition
from harness.api import create_app
from harness.common import Blocked
from harness.service import Service
from harness.aftersales import lookup
from harness.store import Store


class OperationsTests(TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.svc = Service(self.store)

    def test_first_response_clock(self):
        key = handoff(self.store)
        t = self.store.tickets()[0]["created"]
        self.assertEqual(operations.scan(self.store, t+95*60)["raised"], 0)
        self.assertEqual(operations.scan(self.store, t+96*60)["raised"], 1)
        self.assertEqual(operations.scan(self.store, t+100*60)["raised"], 0)
        self.assertEqual(operations.scan(self.store, t+120*60)["raised"], 1)
        operations.claim(self.store, key, t+121*60)
        self.assertIn("已接手", lookup(self.store, self.store.tickets()[0]["owner"], ticket=key)["decision"])
        d = operations.dashboard(self.store, t+122*60)
        self.assertEqual((d["on_time"], d["responded"], d["claimed_open"]), (0,0,1))
        self.assertEqual(d["overdue"], 1)
        operations.reply(self.store,key,"正在核对订单",t+123*60)
        self.assertEqual(operations.dashboard(self.store,t+124*60)["responded"],1)
        self.assertFalse(d["queue"])
        self.assertFalse(self.store.rows("SELECT * FROM work_alerts WHERE cleared IS NULL"))

    def test_concurrent_claim(self):
        key = handoff(self.store)

        def assign(_):
            try:
                operations.claim(self.store, key)
                return True
            except Blocked:
                return False

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(assign, range(2))), 1)
        self.assertEqual(len(self.store.rows("SELECT * FROM notifications WHERE action='claim'")),1)

    def test_no_automatic_money_action(self):
        oid = cancel(self.store)
        t = self.store.refunds()[0]["created"]
        self.assertFalse(operations.dashboard(self.store,t+3*86400)["queue"])
        operations.scan(self.store,t+14*86400)
        self.assertIn("对账",operations.dashboard(self.store,t+14*86400)["queue"][0]["action"])
        self.assertEqual(len(self.store.refunds()[0]["history"]),1)
        transition(self.store,oid,"fail",0)
        self.assertEqual(operations.scan(self.store)["raised"],1)
        self.assertEqual(operations.scan(self.store)["raised"],0)
        transition(self.store,oid,"retry",1)
        self.assertFalse(operations.dashboard(self.store)["queue"])
        transition(self.store,oid,"fail",2)
        self.assertEqual(operations.scan(self.store)["raised"],1)

    def test_restart_preserves_alerts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ops.sqlite"
            store = Store(path)
            try:
                handoff(store, urgent=True)
                self.assertEqual(operations.scan(store)["raised"],1)
            finally:
                store.db.close()
            reopened = Store(path)
            try:
                self.assertEqual(operations.scan(reopened)["raised"],0)
                self.assertEqual(len(reopened.rows("SELECT * FROM work_alerts")),1)
            finally:
                reopened.db.close()

    def test_workbench_staff_only(self):
        handoff(self.store, urgent=True)
        operations.scan(self.store)
        with TestClient(create_app(self.svc,"demo-staff")) as api:
            self.assertEqual(api.get("/api/operations").status_code,403)
            self.assertEqual(api.post("/api/operations/scan").status_code,403)
            api.headers["Authorization"]="Bearer demo-staff"
            queue = api.get("/api/operations").json()
            self.assertEqual(len(queue["queue"]),1)
            self.assertEqual(queue["overdue"],0)
            self.assertEqual(queue["queue"][0]["kind"],"security")
            self.assertEqual(api.post("/api/operations/scan").json()["raised"],0)
            key = queue["queue"][0]["ticket"]
            path = "/api/tickets/"+key+"/claim"
            self.assertEqual(api.post(path).status_code,200)
            self.assertEqual(api.post(path).status_code,409)
            self.assertEqual(len(api.get("/api/operations").json()["queue"]),0)
            self.assertEqual(api.post("/api/tickets/"+key+"/close", json={"note":"已核实"}).status_code,200)
            self.assertEqual(api.get("/api/operations").json()["responded"],1)

    def test_customer_ticket_lookup_requires_exact_identity_and_ticket(self):
        from harness.aftersales import lookup
        key = handoff(self.store)
        owner = self.store.rows("SELECT owner FROM tickets WHERE id=?", key)[0]["owner"]
        self.assertEqual(lookup(self.store, owner, ticket=key)["ticket"], key)
        self.assertEqual(lookup(self.store, owner, ticket=""), {})
        self.assertEqual(lookup(self.store, owner, ticket="unknown"), {})
        self.assertEqual(lookup(self.store, "other", ticket=key), {})

    def test_incomplete_or_wrong_stage_cannot_mutate(self):
        ticket = handoff(self.store)
        operations.claim(self.store,ticket)
        with self.assertRaises(Blocked):
            self.svc.tools.resolve(ticket,"approve")
        self.svc.tools.resolve(ticket,"reject","已拒绝")
        self.assertFalse(self.store.refunds())
        self.assertEqual(operations.dashboard(self.store)["claimed_open"],0)
        self.assertEqual(operations.dashboard(self.store)["responded"],1)
