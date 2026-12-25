"""故障注入只用本地虚构数据，不联网，不依赖已导入的 CSDS。"""
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from experiments import classifier as fallback
from harness.aftersales import REVIEW
from harness.business import Blocked, Turn
from experiments.csds_classifier import Centroids
from harness.model import DeepSeek, Understanding
from harness.service import Service, configured_service
from harness.store import Store


def training_data():
    return [{"Dialogue": [{"speaker": "Q", "utterance": text}], "QA": [{"intent": label}]}
            for text, label in [("明天能到吗", "配送周期"), ("请帮我退款", "申请退款")] * 2]


def signal():
    return Understanding(intent="refund", topics=[], reference="本句指定", excluded=[],
                         confidence=.99, urgent=False, emotion="normal")


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.model = Mock()
        self.model.classify.side_effect = TimeoutError("private")
        self.service = Service(self.store, self.model)
        self.classifier = Centroids(training_data())


    def ask(self, question):
        return self.service.chat("alice", "s", question)

    def test_policy_from_train_only_with_evidence_and_recovery(self):
        with patch("harness.offline.rules", side_effect=AssertionError):
            r = self.ask("配送时效")
        self.assertTrue(r["sources"] and r["degraded"])
        self.assertIn("48", r["answer"])
        self.assertNotIn("private", str(r))
        self.assertTrue(any(e.get("stage") == "shortcut" for e in r["inference"]))
        self.model.classify.side_effect = None
        self.model.classify.return_value = signal()
        self.assertEqual(self.ask("申请退款10090")["outcome"], "confirm")


    def test_abstains_for_close_low_unmapped_or_mutating_first_choice(self):
        self.assertEqual(fallback.suggest(self.classifier,"明天能到吗")[0],"配送时效")
        for first, second in [(("配送周期", .16), ("拒收", .01)),
                              (("配送周期", .8), ("拒收", .79)),
                              (("其他", .9), ("配送周期", .7)),
                              (("申请退款", .9), ("配送周期", .7))]:
            mock = Mock()
            mock.ranked.return_value = [first, second]
            self.assertIsNone(fallback.suggest(mock, "提问")[0])
        self.assertEqual(self.ask("请帮我退款")["outcome"], "handoff")
        self.assertFalse(self.store.refunds())
        self.assertNotEqual(self.store.tickets()[0]["reason"], REVIEW)
        self.assertFalse(self.ask("不要转人工，随便看看")["ticket"])

    def test_no_local_data_order_scope_and_explicit_handoff(self):
        self.assertIn("上海", self.ask("查询订单10088物流")["answer"])
        self.assertEqual(self.ask("物流")["outcome"], "clarify")
        self.assertNotIn("旅行包", self.ask("查订单10091")["answer"])
        self.assertTrue(self.ask("转人工")["ticket"])
        self.assertEqual(self.ask("明天能到吗")["outcome"], "handoff")
        self.assertFalse(self.store.refunds())

    def test_outage_invalidates_quote_and_blocks_fresh_review(self):
        self.model.classify.side_effect = None
        self.model.classify.return_value = signal()
        self.assertEqual(self.ask("申请退款10090")["outcome"], "confirm")
        self.model.classify.side_effect = TimeoutError()
        for q in ("确认退款10090", "申请退款10089", "申请退款10090"):
            r = self.ask(q)
            self.assertEqual(r["outcome"], "blocked")
            self.assertTrue(r["degraded"])
            self.assertFalse(self.store.trace(r["id"])["trace"])
        self.assertFalse(self.store.load("alice", "s").get("pending"))
        self.model.classify.side_effect = None
        self.assertEqual(self.ask("确认退款10090")["outcome"], "confirm")
        self.assertFalse(self.store.refunds() or self.store.tickets())

    def test_outage_cannot_withdraw_or_change_preferences(self):
        self.model.classify.side_effect = None
        self.model.classify.return_value = signal()
        self.assertTrue(self.ask("申请退款10089")["ticket"])
        self.model.classify.side_effect = TimeoutError()
        self.assertEqual(self.ask("取消退款10089")["outcome"], "blocked")
        self.assertEqual(self.store.tickets()[0]["status"], "open")
        self.ask("以后简洁回复")
        self.assertEqual(self.store.profile("alice")["preference"], "标准")

    def test_business_layer_rejects_writes_even_if_route_is_wrong(self):
        t = Turn("alice", "s", "申请退款10089", {}, "v4", order_id="10089", degraded=True)
        self.service.tools.call(t, "get_order", order_id="10089")
        t.review_cents = 399900
        with self.assertRaisesRegex(Blocked, "降级"):
            self.service.tools.call(t, "create_ticket", reason=REVIEW)
        with self.assertRaisesRegex(Blocked, "降级"):
            self.service.tools.call(t, "request_refund", order_id="10089", cents=399900)
        self.assertFalse(self.store.refunds() or self.store.tickets())

    def test_backup_is_bounded_and_uses_same_adapter(self):
        client = Mock()
        create = client.chat.completions.create
        svc = Service(self.store, DeepSeek(client))
        args = signal().model_dump() | dict(intent="logistics", topics=["物流"])
        call = NS(function=NS(name="understand", arguments=json.dumps(args)))
        reply = NS(choices=[NS(message=NS(tool_calls=[call]))], usage=None)
        with patch.dict(os.environ, HARNESS_MODEL="main", HARNESS_BACKUP_MODEL="backup"):
            create.side_effect = [TimeoutError(), reply]
            r = svc.chat("alice", "s", "看看10088")
            self.assertIn("上海", r["answer"])
            self.assertFalse(r["degraded"])
            self.assertEqual([c.kwargs["model"] for c in create.call_args_list], ["main", "backup"])
            create.reset_mock()
            create.side_effect = TimeoutError()
            self.assertTrue(svc.chat("alice", "s", "明天能到吗")["degraded"])
            self.assertEqual(create.call_count, 2)
            create.reset_mock()
            error = RuntimeError()
            error.status_code = 401
            create.side_effect = error
            self.assertTrue(svc.chat("alice", "s", "申请退款10089")["degraded"])
            create.assert_called_once()

    def test_missing_key_defaults_to_limited_explicit_demo_still_works(self):
        with patch.dict(os.environ, {"HARNESS_DB": ":memory:"}, clear=True):
            for simulation, outcome in [(False, "blocked"), (True, "confirm")]:
                svc = configured_service(simulation=simulation)
                self.addCleanup(svc.store.db.close)
                self.assertEqual(svc.chat("alice", "s", "申请退款10090")["outcome"], outcome)
