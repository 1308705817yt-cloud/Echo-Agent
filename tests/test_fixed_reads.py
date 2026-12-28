"""固定只读路径的权限、恢复与证据复用。"""
from tests.replay import setUpModule, tearDownModule
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from harness.api import create_app
from harness.orders import get_logistics, get_order
from harness.runtime import Conflict
from harness.service import Service
from harness.store import Store


class FixedReadsTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.svc = Service(self.db)

    def ask(self, q, **kwargs):
        return self.svc.chat("alice", "s", q, **kwargs)

    def tools(self, result):
        return [e["tool"] for e in self.db.trace(result["id"])["trace"]]

    def test_six_goals_and_evidence_reuse(self):
        r = self.ask("10090的物流，实付多少，耳机续航，配对，保修和运费")
        coverage = next(e for e in r["inference"] if e["stage"] == "coverage")
        self.assertEqual((coverage["answered"], coverage["total"]), (6, 6))
        self.assertTrue(all(e["evidence"] for e in coverage["items"]))
        self.assertEqual(self.tools(r).count("get_order"), 1)
        self.assertEqual(self.tools(r).count("search_policy"), 3)
        self.assertEqual(r["answer"].count("6 小时"), 1)
        self.assertEqual(r["outcome"], "resolved")
        self.assertFalse(self.tools(self.ask("10090物流、价格、发票、保修、配对、续航、运费")))

    def test_follow_up_only_missing_fields(self):
        r = self.ask("快递公司和单号、实付和发票怎么开")
        self.assertEqual(r["outcome"], "clarify")
        self.assertIn("开票", r["answer"])
        follow = self.ask("10088")
        for fact in ("顺丰速运", "SF10088001", "5999"):
            self.assertIn(fact, follow["answer"])
        self.assertNotIn("发票", follow["answer"])
        self.assertFalse(self.db.load("alice", "s").get("agent_waiting"))

    def test_excluded_and_unsupported(self):
        r = self.ask("10088不要查实付，物流到哪了")
        self.assertNotIn("5999", r["answer"])
        for q, fact in [("10090的快递单号", "SF10088"), ("10090能开纸质发票吗", "发票中心"),
                        ("10090支持无线充电吗", "USB-C"), ("10089保修期多久", "12 个月")]:
            r = self.ask(q)
            self.assertNotEqual(r["outcome"], "resolved", q)
            self.assertNotIn(fact, r["answer"])

    def test_step_and_tool_limits(self):
        for key in ("HARNESS_MAX_TOOLS", "HARNESS_MAX_STEPS"):
            with patch.dict(os.environ, {key: "1" if key.endswith("TOOLS") else "2"}):
                r = self.ask("10088实付和物流")
                self.assertEqual(self.tools(r), ["get_order"])
                self.assertIn("5999", r["answer"])
                self.assertEqual(r["outcome"], "blocked")

    def test_confirmation_and_review_remain_deterministic(self):
        for q in ("申请退款10090", "确认退款10090", "申请退款10089", "取消退款10089"):
            self.assertNotIn("agent", self.ask(q)["route"])
        self.assertEqual(len(self.db.refunds()), 1)
        self.assertEqual(self.db.tickets()[0]["status"], "withdraw")

    def test_checkpoint_replay_mode_and_restart(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "db.sqlite"
        db = Store(path)
        self.addCleanup(db.db.close)
        svc = Service(db)
        def stop(label):
            if label == "按序核验":
                raise ConnectionError
        args = ("alice", "case", "10088的物流、实付和发票")
        with self.assertRaises(ConnectionError):
            svc.chat(*args, progress=stop, request_id="a")
        db.db.close()
        db = Store(path)
        self.addCleanup(db.db.close)
        with self.assertRaises(Conflict):
            Service(db, limited=True).chat(*args, request_id="a")
        svc = Service(db)
        with (patch("harness.business.get_order", wraps=get_order) as lookup,
              patch("harness.business.get_logistics", wraps=get_logistics) as shipping):
            r = svc.chat(*args, request_id="a")
            lookup.assert_not_called()
            shipping.assert_called_once_with(db.db, "alice", "10088")
        self.assertEqual(r["attempt"], 2)
        self.assertEqual(r["outcome"], "resolved")
        self.assertEqual(svc.chat(*args, request_id="a"), r)

    def test_api_observable(self):
        with TestClient(create_app(self.svc, "admin")) as api:
            self.assertEqual(api.get("/api/runtime").json()["workflow"], "local")
            r = api.post("/api/chat", json={"question": "查订单10088", "session_id": "local"}).json()
            self.assertIn("reads", r["route"])
            self.assertIn("coverage", str(r["inference"]))
