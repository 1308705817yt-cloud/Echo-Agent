"""复合交易、字段核验、对照公平性和隔离模拟的回归测试。"""
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness import agent_eval, improvement
from harness.api import create_app
from harness.service import Service
from harness.state import Understanding
from harness.store import Store


class Improvements(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.svc = Service(self.db)

    def ask(self, question, sid="session"):
        return self.svc.chat("alice", sid, question)

    def test_refund_and_withdrawal_in_both_classifiers(self):
        for online in (False, True):
            for suffix in ("？", "?", ""):
                with self.subTest(online=online, suffix=suffix):
                    sid = str(online) + str(ord(suffix or " "))
                    self.svc.model = Mock() if online else None
                    if online:
                        self.svc.model.classify.return_value = Understanding(
                            intent="faq", topics=["退货运费"], excluded=[], reference="本句指定",
                            confidence=.98, urgent=False, emotion="normal")
                    quote = self.ask("10090申请退款，顺便问下退货运费谁承担"+suffix, sid)
                    self.assertIn("买家承担", quote["answer"])
                    self.assertEqual(quote["outcome"], "confirm")
                    self.assertEqual(self.db.load("alice", sid)["pending"]["cents"], 19900)
                    self.ask("这单我决定留下了，请把刚才的申请作废。", sid)
                    self.assertNotIn("pending", self.db.load("alice", sid))
                    self.assertEqual(self.ask("确认退款10090", sid)["outcome"], "confirm")
                    self.assertFalse(self.db.refunds())

    def test_ambiguous_requests_are_not_consent(self):
        for i, q in enumerate(("10090申请退款？顺便问下退货运费谁承担",
                               "如果有问题，申请退款10090，发票怎么开？",
                               "别申请退款10090，先问运费", "10089申请退款，发票怎么开？",
                               "10090申请退款一百元，发票怎么开？")):
            self.ask(q, str(i))
            self.assertFalse(self.db.load("alice", str(i)).get("pending"), q)
        self.ask("昨天申请退款10090", "history")
        self.assertNotIn("pending", self.db.load("alice", "history"))
        self.assertFalse(self.db.refunds())
        self.assertFalse(any(t["summary"].get("consent") for t in self.db.tickets()))

    def test_signed_fields_can_resume_without_fabricating_dates(self):
        for auto in (True, False):
            self.svc.autonomous = auto
            sid = str(auto)
            question = "已签收几天了，还剩几天可退？"
            self.assertEqual(self.ask(question, sid)["outcome"], "clarify")
            reply = self.ask("10089", sid)
            self.assertIn("已签收 3 天", reply["answer"])
            self.assertIn("还剩 4 天", reply["answer"])
            self.assertEqual(reply["outcome"], "resolved")
            self.assertIn("最后一天", self.ask("10092还剩几天可退", sid)["answer"])
            self.assertIn("超过退货期限", self.ask("10093还剩几天可退", sid)["answer"])
            r = self.ask("10090"+question, sid)
            self.assertNotEqual(r["outcome"], "resolved")
            self.assertIn("无法计算", r["answer"])
            self.assertFalse(self.db.load("alice", sid).get("pending"))

    def test_field_values_come_from_database(self):
        with self.db.transaction() as db:
            db.execute("UPDATE orders SET days=5 WHERE id='10089'")
        r = self.ask("10089已签收几天了，还剩几天可退？")
        self.assertIn("还剩 2 天", r["answer"])
        items = next(e["items"] for e in r["inference"] if e["stage"] == "coverage")
        self.assertTrue(any(x["fields"]["签收天数"] == 5 and x["evidence"] for x in items))
        self.assertNotIn("剩", self.ask("10091还剩几天可退")["answer"])

    def test_carrier_eta_and_unavailable_action(self):
        reply = self.ask("10088的快递是哪家公司？预计什么时候送到？")
        self.assertIn("顺丰速运", reply["answer"])
        self.assertIn("暂无预计送达时间", reply["answer"])
        self.assertNotEqual(reply["outcome"], "resolved")
        r = self.ask("10088 包裹没动静，能帮我催一下吗？")
        self.assertIn("暂未提交催件", r["answer"])
        self.assertNotEqual(r["outcome"], "resolved")

    def test_unrequested_tracking_fields_cannot_turn_location_into_missing_eta(self):
        self.svc.model = Mock()
        self.svc.model.classify.return_value = Understanding(
            intent="logistics", topics=["物流"], fields=["单号", "承运商", "预计送达"],
            excluded=[], reference="本句指定", confidence=.99, urgent=False, emotion="normal")
        result = self.ask("10088快递到哪了")
        self.assertEqual(result["outcome"], "resolved")
        self.assertNotIn("预计送达", result["answer"])
        self.assertNotIn("SF10088", result["answer"])

    def test_ordered_retry_service_and_replay_isolation(self):
        from harness.runtime import Conflict
        with self.assertRaises(ValueError):
            Service(self.db, autonomous=True, ordered_retry=True)
        ordered = Service(self.db, ordered_retry=True)
        with TestClient(create_app(ordered, "secret")) as client:
            self.assertTrue(client.get("/api/runtime").json()["ordered_retry"])
        args = ("alice", "session", "10088物流、发票")
        r = ordered.chat(*args, request_id="read-order")
        self.assertEqual(r["outcome"], "resolved")
        self.assertTrue(any(e.get("planner") == "ordered_retry" for e in r["inference"]))
        with self.assertRaises(Conflict):
            self.svc.chat(*args, request_id="read-order")

    def test_same_retries_and_live_regression_gate(self):
        case = agent_eval.Case("timeout", "10088物流和实付", ("上海", "5999"), outage="once")
        with patch.object(agent_eval, "CASES", (case,)):
            report = agent_eval.compare(repeats=3)
        self.assertEqual(len({p["sequence"][0] for p in report["cases"]}), 3)
        self.assertEqual(report["matched_goals"], 3)
        for name in ("ordered_retry", "autonomous"):
            for pair in report["cases"]:
                self.assertTrue(pair[name]["success"])
                self.assertEqual(pair[name]["tools"].count("get_logistics"), 2)
        with self.assertRaises(SystemExit):
            agent_eval.check(report, min_rate=.9, max_degraded=0)
        report["mode"] = "live"
        with self.assertRaisesRegex(SystemExit, "在线用量"):
            agent_eval.check(report, min_rate=0, max_degraded=1)

    def test_isolated_sandbox_approval_and_learning(self):
        with TestClient(create_app(self.svc, "secret")) as client:
            base = "/api/operations/improvement/"
            self.assertEqual(client.post(base+"approve").status_code, 403)
            headers = {"Authorization": "Bearer secret"}
            preview = client.post(base+"preview", headers=headers).json()["cycles"][0]
            self.assertEqual(preview["topics"][0]["topic"], "配对")
            self.assertNotIn("review", preview)
            skip = client.post(base+"skip", headers=headers).json()["cycles"][0]
            self.assertEqual(skip["next"]["windows"], 0)
            self.assertEqual(skip["spike"], skip["review"][0]["post"])
        approved = improvement.run("approve", 3)["cycles"]
        self.assertEqual(approved[-1]["next"]["windows"], 3)
        self.assertEqual(approved[-1]["next"]["state"], "已校准")
        self.assertIn("断开旧设备", approved[0]["after"])
        self.assertLess(approved[0]["review"][0]["delta"], 0)
        self.assertFalse(self.db.refunds() or self.db.rows("SELECT * FROM decisions"))
        self.assertEqual(len(self.db.rows("SELECT * FROM orders")), 6)
        self.assertNotIn("断开旧设备", self.ask("10090耳机换手机怎么配对")["answer"])
