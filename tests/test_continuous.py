from tests.replay import setUpModule, tearDownModule
import json
import os
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness.api import create_app
from harness.continuous import Simulation, calibration, shipments
from experiments.intervention import experiment
from harness.decisions import estimates_from_reviews, optimize, DAY
from harness.investigation import ACTIONS
from harness.common import Blocked
from harness.service import Service
from harness.store import Store
from harness.state import Understanding
from harness.topics import Topic, canonical
from harness.value import calibrate, score


def proposal(*choices):
    return NS(tool_calls=[NS(function=NS(name="investigate", arguments=json.dumps({"choice":x})))
                          for x in choices])


class SandboxLifecycle(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.service = Service(self.store)

    def tables(self):
        return self.store.rows("SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'sim_*'")

    def test_lazy_initialization_and_shutdown(self):
        path = "/api/operations/continuous"
        instances = []

        def factory(store, model):
            instances.append(Simulation(store, model))
            return instances[-1]

        with patch("harness.continuous.Simulation", side_effect=factory):
            with TestClient(create_app(self.service, "test")) as api:
                self.assertFalse(self.tables())
                self.assertEqual(api.get(path).status_code, 403)
                api.headers["Authorization"] = "Bearer test"
                self.assertEqual(api.get("/api/operations").status_code, 200)
                self.assertFalse(self.tables())
                self.assertTrue(api.get("/api/runtime").json()["sandbox"])
                self.assertEqual(api.get(path).json()["tick"], 0)
                self.assertTrue(self.tables())
                self.assertTrue(api.post(path+"/start", json={}).json()["running"])
                self.assertEqual(len(instances), 1)
            self.assertFalse(instances[0].running)
            with TestClient(create_app(self.service, "test")) as api:
                api.headers["Authorization"] = "Bearer test"
                self.assertFalse(api.get(path).json()["running"])

    def test_disabled_sandbox_keeps_patrol_and_chat(self):
        with patch.dict(os.environ, HARNESS_SANDBOX="0"):
            with TestClient(create_app(self.service, "test")) as api:
                api.headers["Authorization"] = "Bearer test"
                self.assertFalse(api.get("/api/runtime").json()["sandbox"])
                self.assertEqual(api.get("/api/operations/continuous").status_code, 404)
                self.assertEqual(api.post("/api/operations/improvement/preview").status_code, 404)
                self.assertEqual(api.post("/api/chat", json={"session_id":"s","question":"查订单10090"}).status_code, 200)
                self.assertEqual(api.get("/api/operations").status_code, 200)
            self.assertTrue(self.store.rows("SELECT scans FROM patrol_state")[0]["scans"])
            self.assertFalse(self.tables())


class ClosedLoop(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.sim = Simulation(self.store)

    def test_only_future_orders_affected_and_cost_once(self):
        for i in range(5):
            self.assertFalse(self.sim.advance()["trials"])
        start = self.sim.advance()["trials"][0]
        self.assertEqual((start["start"],start["due"],start["batches"]), (6,9,[]))
        risk = start["signal"]["current"]["events"]*3
        self.assertAlmostEqual(start["expected_net"],score(risk)["total"]-start["plans"][0]["total"])
        self.assertTrue(all(a["feasible"] for a in start["plans"][:1]))
        for tick in range(7,10):
            view = self.sim.advance()
            r = view["trials"][0]
            self.assertEqual(len(r["batches"]),tick-6)
            self.assertEqual(bool(r["result"]),tick==9)
            self.assertEqual(r["plans"], start["plans"])
        out = r["result"]
        self.assertEqual(out["net"],out["saved"]*100-sum(b["cost"] for b in view["series"]))
        self.assertEqual(view["net"],out["net"])
        self.assertLessEqual(out["treated"],ACTIONS[start["action"]]["capacity"]*3)
        self.assertNotEqual(out["verdict"],"净收益为正")
        self.assertFalse(self.store.tickets() or self.store.refunds())

    def test_same_random_shocks_and_untreated_results(self):
        baseline = shipments(3,6,0)
        actual = shipments(3,6,0,dict(action="reroute",target={"region":"东区"}))
        self.assertEqual([r["issue"] for r in baseline],[r["control"] for r in actual])
        for before,after in zip(baseline,actual):
            if not after["treated"]:
                self.assertEqual(before,after)
            self.assertEqual(after["issue"],after["complaint"]+after["refund"])

    def test_constraints_and_persistent_pause(self):
        self.sim.control("start",budget=0,slots=0)
        for _ in range(7):
            self.sim.advance(True)
        self.sim.control("pause")
        resumed = Simulation(self.store)
        self.assertFalse(resumed.running)
        self.assertEqual(resumed.clock()["tick"],7)
        resumed.advance()
        report = resumed.advance()["trials"][0]
        self.assertFalse(report["action"])
        self.assertEqual(report["result"]["net"],0)
        self.assertEqual(report["result"]["verdict"],"仅观察")
        self.assertTrue(all(p["constraints"] for p in report["plans"][1:]))

    def test_model_replans_and_only_sees_aggregates(self):
        def ask(prompt, data, **kwargs):
            self.assertNotIn('"control"',json.dumps(data))
            self.assertNotIn('"treated"',json.dumps(data))
            paths = data["investigations"]
            if not paths:
                return proposal("region","product")
            if len(paths)==1:
                self.assertEqual(paths[0]["axis"],"region")
                return proposal("channel")
            key = paths[0]["groups"][0]["id"]
            return proposal("cross/"+key+"/hub" if len(paths)==2 else "select/"+key)
        run = experiment(42,9,NS(ask=ask))
        r = run["trials"][0]
        self.assertEqual((r["selected_by"],r["calls"],r["fallback"]),("model",4,False))
        self.assertEqual(r["trace"][2]["within"],r["target"]["target"])
        self.assertEqual(r["target"]["preview"]["expected_net"],r["expected_net"])
        self.assertEqual(r["target"]["preview"]["effect"],r["estimates"][r["action"]]["effect"])
        self.assertEqual(r["result"]["segment"],["region"])

    def test_invalid_model_response_cannot_execute_arbitrary_target(self):
        model = Mock()
        model.ask.return_value=proposal("select/666")
        run = experiment(42,9,model)
        self.assertEqual(run["net"],experiment(42,9)["net"])
        self.assertTrue(run["trials"][0]["fallback"])
        self.assertEqual(model.ask.call_count,1)

    def test_pause_during_inference_invalidates_old_result(self):
        def ask(*args,**kwargs):
            sim.control("pause")
            return proposal("carrier")
        sim = Simulation(self.store,NS(ask=ask))
        sim.control("start",online=True)
        for _ in range(5):
            sim.advance(True)
        with self.assertRaises(Blocked):
            sim.advance(True)
        self.assertEqual((sim.clock()["tick"],sim.remaining),(5,0))
        self.assertFalse(sim.snapshot()["trials"])

    def test_bounds_stale_fallback_and_segment_isolation(self):
        good = dict(control=100, saved=98, net=9700)
        self.assertEqual(calibrate(.55,[good]*2)["effect"],.55)
        self.assertEqual(calibrate(.55,[dict(control=1,saved=1,net=40)]*3)["effect"],.55)
        self.assertEqual(calibrate(.55,[good]*3)["effect"],.63)
        self.assertEqual(calibrate(.55,[good]*15)["effect"],.75)
        negative = dict(control=40,saved=-1,net=-160)
        self.assertEqual(calibrate(.55,[good]*4+[negative]*2)["effect"],.55)
        history = [dict(good,end=i,segment=["hub"],action="reroute",exposed=100) for i in range(3)]
        for tick,axes,effect in [(1,["hub"],.55),(2,["carrier"],.55),(2,["hub"],.63),(200,["hub"],.55)]:
            self.assertEqual(calibration(history,tick,axes)["reroute"]["effect"],effect)

    def test_completed_nonoverlapping_service_reviews(self):
        review = [dict(metric="refund",observation=dict(control=15,saved=12,net=1140))]
        with self.store.transaction() as db:
            for i in range(4):
                db.execute("INSERT INTO decisions(started,due,report,review) VALUES(?,?,?,?)",
                           (i*DAY,(i+1)*DAY,"{}",json.dumps(review)))
            self.assertEqual(estimates_from_reviews(db,2*DAY)["refund"]["effect"],.35)
            learned = estimates_from_reviews(db,3*DAY)
            self.assertGreater(learned["refund"]["effect"],.35)
            findings = [dict(metric="refund",excess=15,guide="复核")]
            self.assertLess(optimize(findings,estimates=learned)[0]["total"],
                            optimize(findings)[0]["total"])
            self.assertEqual(estimates_from_reviews(db,100*DAY)["refund"]["effect"],.35)

    def test_api_lifecycle_and_authorization(self):
        path = "/api/operations/continuous"
        with TestClient(create_app(Service(self.store),"test")) as api:
            self.assertEqual(api.get(path).status_code,403)
            self.assertEqual(api.post(path+"/start",json={}).status_code,403)
            api.headers["Authorization"]="Bearer test"
            self.assertEqual(api.post(path+"/start",json={"slots":-1}).status_code,422)
            self.assertEqual(api.post(path+"/start",json={"online":True}).status_code,409)
            self.assertEqual(api.post(path+"/step",json={"budget":10}).json()["budget"],10)
            self.assertTrue(api.post(path+"/start",json={}).json()["running"])
            self.assertEqual(api.post(path+"/step",json={}).status_code,409)
            deadline=time.monotonic()+3
            while self.sim.clock()["tick"]<2 and time.monotonic()<deadline:
                time.sleep(.05)
            self.assertGreaterEqual(api.get(path).json()["tick"],2)
            self.assertFalse(api.post(path+"/pause",json={}).json()["running"])


class SemanticScope(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.service = Service(self.store)

    def test_background_and_corrections(self):
        for i,(q,fact,excluded) in enumerate([
                ("之前找人工投诉过，现在只想知道10088物流","上海","5999"),
                ("10088不是查物流，是查实付","5999","上海"),
                ("10088只查物流，不问价格","上海","5999"),
                ("不要查实付，10088买了什么","iPhone","5999"),
                ("我没有收到货，10088物流到哪了","上海","5999")]):
            r=self.service.chat("alice",str(i),q)
            self.assertEqual(r["outcome"],"resolved")
            self.assertIn(fact,r["answer"])
            self.assertNotIn(excluded,r["answer"])
        self.assertFalse(self.store.tickets())

    def test_local_scope_and_topic(self):
        parts=["家里人提到过投诉价格","10088快递到哪了"]
        choice = Understanding(intent="logistics", confidence=1, urgent=False, emotion="normal",
                               topics=["物流"], reference="本句指定", excluded=["投诉", "实付"])
        with patch("harness.router.offline", return_value=choice):
            r = self.service.chat("alice", "m", "，".join(parts))
        self.assertNotIn("5999",r["answer"])
        self.assertIn("上海",r["answer"])
        self.assertEqual(self.store.rows("SELECT topic FROM contacts")[0]["topic"],Topic.LOGISTICS.value)
        self.assertEqual(canonical("物流+快递+延误"),Topic.LOGISTICS.value)
        self.assertEqual(canonical("重开+价格"),canonical("实付+修改发票"))
        self.assertTrue(any(e["stage"]=="semantics" and e["topics"]==["物流"] for e in r["inference"]))

    def test_no_authorization_from_projection(self):
        for q in ["昨天申请过退款，现在想知道10089实付多少","我不想查物流，10089申请退款"]:
            self.service.chat("alice","m",q)
        self.assertFalse(self.store.refunds())
        self.assertFalse(any(t["summary"].get("consent") for t in self.store.tickets()))
