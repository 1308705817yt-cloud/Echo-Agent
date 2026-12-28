"""跨进程恢复、权限、故障注入、预算与模拟干预。"""
from tests.replay import setUpModule, tearDownModule
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from fakeredis import FakeRedis

from harness import aftersales
from harness.api import create_app
from harness.state import Turn
from harness.continuous import Simulation
from harness.model import DeepSeek
from harness.common import Blocked
from harness.runtime import Conflict, Run, usage
from harness.service import Service
from harness.store import Store


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "case.sqlite"
        self.restart()

    def restart(self):
        self.db = Store(self.path)
        self.addCleanup(self.db.db.close)
        self.svc = Service(self.db)

    def ask(self, text, key, progress=None):
        return self.svc.chat("alice", "s", text, progress, request_id=key)

    def test_checkpoint_after_refund_survives_restart_and_replay(self):
        self.ask("申请退款10090", "quote")

        def stop(label):
            if label == "检查退款条件":
                raise ConnectionError("private detail")

        with self.assertRaises(ConnectionError):
            self.ask("确认退款10090", "accept", stop)
        self.assertEqual(len(self.db.refunds()), 1)
        self.db.db.close()
        self.restart()
        with patch.object(self.svc.tools, "call", side_effect=AssertionError):
            result = self.ask("确认退款10090", "accept")
            self.assertEqual(result, self.ask("确认退款10090", "accept"))
        self.assertIn("已提交", result["answer"])
        self.assertEqual(result["attempt"], 2)
        trace = self.db.trace(result["id"])
        self.assertEqual(len(trace["interruptions"]), 1)
        self.assertNotIn("private detail", str(trace))
        self.assertEqual(self.db.stats()["recovery"]["recovered"], 1)
        self.assertEqual(len(self.db.refunds()[0]["history"]), 1)
        with self.assertRaises(Conflict):
            self.ask("确认退款10092", "accept")

    def test_failed_checkpoint_rolls_back_money_and_resume_finishes(self):
        self.ask("申请退款10090", "quote")
        original = Run.checkpoint

        def interrupt(run, db, t, result=None):
            if t.done and t.intent == "refund":
                raise RuntimeError("模拟落盘异常")
            original(run, db, t, result)

        with patch.object(Run, "checkpoint", interrupt), self.assertRaises(RuntimeError):
            self.ask("确认退款10090", "pay")
        self.assertFalse(self.db.refunds())
        self.assertIn("已提交", self.ask("确认退款10090", "pay")["answer"])
        self.assertEqual(len(self.db.refunds()), 1)

    def test_newer_request_invalidates_unfinished_execution(self):
        self.ask("申请退款10090", "quote")
        with self.assertRaises(TimeoutError):
            self.ask("确认退款10090", "pay", Mock(side_effect=TimeoutError))
        self.ask("取消退款", "cancel")
        with self.assertRaises(Conflict):
            self.ask("确认退款10090", "pay")
        self.assertFalse(self.db.refunds())

    def test_cancel_checkpoint_invalidates_quote_before_finalize_and_restart(self):
        cache = self.db.cache = FakeRedis()
        self.ask("申请退款10090", "quote")
        self.assertIn("pending", self.db.load("alice", "s"))
        with patch.object(self.db, "save", side_effect=OSError), self.assertRaises(OSError):
            self.ask("取消退款", "cancel")
        self.db.db.close()
        self.restart()
        self.db.cache = cache
        self.assertNotIn("pending", self.db.load("alice", "s"))
        self.assertEqual(self.ask("确认退款10090", "new")["outcome"], "confirm")
        self.assertFalse(self.db.refunds())
        with self.assertRaises(Conflict):
            self.ask("取消退款", "cancel")

    def test_failed_router_checkpoint_rolls_back_invalidation(self):
        self.ask("申请退款10090", "quote")
        original = Run.checkpoint

        def crash(run, db, t, result=None):
            original(run, db, t, result)
            raise OSError

        with patch.object(Run, "checkpoint", crash), self.assertRaises(OSError):
            self.ask("取消退款", "cancel")
        self.assertIn("pending", self.db.load("alice", "s"))
        self.ask("取消退款", "cancel")
        self.assertNotIn("pending", self.db.load("alice", "s"))

    def test_interrupted_confirm_does_not_authorize_new_request(self):
        self.ask("申请退款10090", "quote")
        with self.assertRaises(TimeoutError):
            self.ask("确认退款10090", "pay", Mock(side_effect=TimeoutError))
        self.assertEqual(self.ask("确认退款10090", "other")["outcome"], "confirm")
        self.assertFalse(self.db.refunds())

    def test_degraded_checkpoint_also_invalidates_quote(self):
        self.ask("申请退款10090", "quote")
        self.svc = Service(self.db, limited=True)
        with self.assertRaises(ConnectionError):
            self.ask("查订单10090", "failed", Mock(side_effect=ConnectionError))
        self.svc = Service(self.db)
        self.assertEqual(self.ask("确认退款10090", "after")["outcome"], "confirm")
        self.assertFalse(self.db.refunds())

    def test_request_key_scoped_to_identity_and_session(self):
        with patch.dict(os.environ, HARNESS_ALICE_TOKEN="A", HARNESS_BOB_TOKEN="B"):
            api = self.enterContext(TestClient(create_app(self.svc, "admin")))
        body = dict(session_id="s", request_id="id1", question="查订单10088")
        self.assertEqual(api.post("/api/chat", json=body).status_code, 401)
        api.headers["X-Customer-Token"] = "A"
        result = api.post("/api/chat", json=body).json()
        self.assertEqual(api.post("/api/chat", json=body).json(), result)
        self.assertIn("iPhone", result["answer"])
        self.assertEqual(api.post("/api/chat", json=body|dict(question="查订单10089")).status_code, 409)
        api.headers["X-Customer-Token"] = "B"
        self.assertNotIn("iPhone", api.post("/api/chat", json=body).json()["answer"])
        self.assertEqual(api.get("/api/turns/"+result["id"]+"?session_id=s").status_code, 404)
        self.assertEqual(api.get("/api/refunds").status_code, 403)
        paths = api.get("/openapi.json").json()["paths"]
        self.assertIn("/api/operations", paths)
        self.assertFalse(any("csds" in path or "olist" in path for path in paths))
        for source in ("csds", "olist"):
            self.assertEqual(api.get("/api/operations/" + source).status_code, 404)

    def test_tool_and_token_limits(self):
        t = Turn("alice", "s", "查订单10090", {}, "v4", order_id="10090")
        for payload in (dict(order_id=10090), dict(order_id="10090", owner="bob"), {}):
            with self.assertRaises(Blocked):
                self.svc.tools.call(t, "get_order", **payload)
        with patch.dict(os.environ, HARNESS_MAX_TOOLS="1"):
            self.ask("申请退款10090", "quote")
            self.assertFalse(self.db.load("alice", "s").get("pending"))
        with patch.dict(os.environ, HARNESS_MAX_STEPS="1"):
            self.assertEqual(self.ask("申请退款10089", "big")["outcome"], "blocked")
        client = Mock()
        self.svc = Service(self.db, DeepSeek(client))
        with patch.dict(os.environ, HARNESS_TOKEN_BUDGET="40"):
            self.assertTrue(self.ask("查订单10090", "budget")["degraded"])
            client.chat.completions.create.assert_not_called()
        self.assertFalse(self.db.refunds() or self.db.tickets())
        with patch.dict(os.environ, HARNESS_INPUT_CNY_PER_M="1", HARNESS_OUTPUT_CNY_PER_M="2"):
            self.assertEqual(usage([dict(request=True,input_tokens=100,output_tokens=30)])["cost_cny"],.00016)
            self.assertIsNone(usage([dict(request=True)])["cost_cny"])

    def test_payment_transition_requires_exact_version(self):
        self.ask("申请退款10090", "quote")
        self.ask("确认退款10090", "pay")
        with self.assertRaises(Blocked):
            aftersales.transition(self.db, "10090", "fail", False)
        for i, action in enumerate(("fail", "retry", "settle")):
            aftersales.transition(self.db, "10090", action, i)
            with self.assertRaises(Blocked):
                aftersales.transition(self.db, "10090", action, i)
        self.assertEqual(len(self.db.refunds()[0]["history"]), 4)

    def test_simulation_rechecks_saved_action_before_execution(self):
        sim = Simulation(self.db)
        for _ in range(6):
            sim.advance()
        trial = sim.snapshot()["trials"][0]
        self.assertTrue(trial["action"])
        self.assertTrue(all("stress_net" in p for p in trial["plans"]))
        trial["budget"] = 0
        with self.db.transaction() as db:
            db.execute("UPDATE sim_trials SET report=?", (json.dumps(trial),))
        with self.assertRaises(Blocked):
            sim.advance()
        self.assertEqual(sim.clock()["tick"], 6)
        self.assertFalse(self.db.refunds())
