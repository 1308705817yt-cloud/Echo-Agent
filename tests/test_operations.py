from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

from fastapi.testclient import TestClient

from harness import operations
from harness.aftersales import transition
from harness.api import create_app
from harness.orders import Blocked
from harness.service import Service
from harness.simulation import compare, seed_demo
from harness.store import Store


class OperationsTests(TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.svc = Service(self.store)

    def ask(self, q, sid="alice"):
        return self.svc.chat("alice", sid, q)

    def test_first_response_clock(self):
        key = self.ask("请转人工")["ticket"]
        t = self.store.tickets()[0]["created"]
        self.assertEqual(operations.scan(self.store, t+95*60)["raised"], 0)
        self.assertEqual(operations.scan(self.store, t+96*60)["raised"], 1)
        self.assertEqual(operations.scan(self.store, t+100*60)["raised"], 0)
        self.assertEqual(operations.scan(self.store, t+120*60)["raised"], 1)
        operations.claim(self.store, key, t+121*60)
        self.assertIn("已接手", self.ask("工单进度")["answer"])
        d = operations.dashboard(self.store, t+122*60)
        self.assertEqual((d["on_time"], d["responded"], d["claimed_open"]), (0,1,1))
        self.assertFalse(d["queue"])
        self.assertFalse(self.store.rows("SELECT * FROM work_alerts WHERE cleared IS NULL"))

    def test_concurrent_claim(self):
        key = self.ask("请转人工")["ticket"]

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
        self.ask("我要退款10090")
        self.ask("确认退款10090")
        t = self.store.refunds()[0]["created"]
        self.assertFalse(operations.dashboard(self.store,t+71*3600)["queue"])
        operations.scan(self.store,t+73*3600)
        self.assertIn("对账",operations.dashboard(self.store,t+73*3600)["queue"][0]["action"])
        self.assertEqual(len(self.store.refunds()[0]["history"]),1)
        transition(self.store,"10090","fail",0)
        self.assertEqual(operations.scan(self.store)["raised"],1)
        self.assertEqual(operations.scan(self.store)["raised"],0)
        transition(self.store,"10090","retry",1)
        self.assertFalse(operations.dashboard(self.store)["queue"])
        transition(self.store,"10090","fail",2)
        self.assertEqual(operations.scan(self.store)["raised"],1)

    def test_restart_preserves_alerts(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"ops.sqlite"
            store = Store(path)
            try:
                Service(store).chat("alice","s","账户被盗")
                self.assertEqual(operations.scan(store)["raised"],1)
                with self.assertRaises(ValueError):
                    seed_demo(store)
            finally:
                store.db.close()
            reopened = Store(path)
            try:
                self.assertEqual(operations.scan(reopened)["raised"],0)
                self.assertEqual(len(reopened.rows("SELECT * FROM work_alerts")),1)
            finally:
                reopened.db.close()

    def test_workbench_staff_only(self):
        seed_demo(self.store)
        with TestClient(create_app(self.svc,"demo-staff")) as api:
            self.assertEqual(api.get("/api/operations").status_code,403)
            self.assertEqual(api.post("/api/operations/scan").status_code,403)
            api.headers["Authorization"]="Bearer demo-staff"
            queue = api.get("/api/operations").json()
            self.assertEqual(len(queue["queue"]),5)
            self.assertEqual(queue["overdue"],1)
            self.assertEqual(queue["queue"][0]["kind"],"urgent")
            self.assertEqual(api.post("/api/operations/scan").json()["raised"],0)
            key = queue["queue"][0]["ticket"]
            path = "/api/tickets/"+key+"/claim"
            self.assertEqual(api.post(path).status_code,200)
            self.assertEqual(api.post(path).status_code,409)
            self.assertEqual(len(api.get("/api/operations").json()["queue"]),4)
            self.assertEqual(api.post("/api/tickets/"+key+"/close").status_code,200)
            self.assertEqual(api.get("/api/operations").json()["responded"],1)

    def test_replay_same_arrivals(self):
        baseline = compare(days=2)
        self.assertEqual(baseline,compare(days=2))
        self.assertEqual(baseline["cases"],480)
        self.assertLess(baseline["deadline"]["breaches"],baseline["fifo"]["breaches"])
        for name in ("fifo","deadline"):
            self.assertEqual(sum(x["count"] for x in baseline[name]["by_kind"].values()),480)

    def test_simultaneous_arrivals_do_not_start_before_arrival(self):
        from harness.simulation import simulate
        jobs = [(operations.Task(str(i), "normal", 400, "", ""), 90) for i in range(3)]
        for policy in ("deadline", "fifo"):
            self.assertEqual([x[1] for x in simulate(jobs, 2, policy)], [0, 0, 90])

    def test_capacity_accounts_for_overdue_and_deadline_boundary(self):
        tasks = [operations.Task(str(i), "security", created, "", "")
                 for i, created in enumerate([0, 361, 362, 721])]
        rows, cap = operations.capacity(tasks, 601, 1)
        self.assertEqual([r["at_risk"] for r in rows], [False, False, True, True])
        self.assertEqual(cap["required"], 2)
        self.assertEqual(operations.capacity(tasks, 601, 2)[1]["at_risk"], 0)

    def test_replay_is_private_bounded_and_independent_of_store(self):
        path = "/api/operations/replay"
        with TestClient(create_app(self.svc, "staff")) as api:
            self.assertEqual(api.get(path).status_code, 403)
            api.headers["Authorization"] = "Bearer staff"
            for endpoint in (path, "/api/operations"):
                self.assertEqual(api.get(endpoint + "?agents=0").status_code, 422)
                self.assertEqual(api.get(endpoint + "?agents=9").status_code, 422)
            replay = api.get(path + "?agents=2").json()
            self.assertEqual(replay["cases"], 1680)
            self.assertGreater(replay["deadline"]["breaches"], replay["fifo"]["breaches"])
            queue = api.get("/api/operations?agents=2").json()
            self.assertEqual(queue["capacity"]["agents"], 2)
            self.assertFalse(queue["queue"])

    def test_followup_and_cancel(self):
        self.ask("订单10088 查询商品")
        self.svc.version="v3"
        self.svc.model=mock.Mock()
        self.svc.model.classify.return_value=SimpleNamespace(
            intent="logistics",confidence=.94,emotion="normal",urgent=False)
        self.assertIn("上海",self.ask("那它目前在什么地方呢")["answer"])
        self.svc.model=None
        self.ask("申请退款10090")
        self.assertIn("清除",self.ask("先别退了")["answer"])
        self.assertEqual(self.ask("确认退款 10090")["outcome"],"confirm")
        self.assertFalse(self.store.refunds())

    def test_incomplete_or_wrong_stage_cannot_mutate(self):
        ticket = self.ask("订单10089申请退款")["ticket"]
        operations.claim(self.store,ticket)
        with self.assertRaises(Blocked):
            self.svc.tools.resolve(ticket,"close")
        self.svc.tools.resolve(ticket,"reject","已拒绝")
        self.assertFalse(self.store.refunds())
        self.assertEqual(operations.dashboard(self.store)["claimed_open"],0)
        self.assertEqual(operations.dashboard(self.store)["responded"],1)
