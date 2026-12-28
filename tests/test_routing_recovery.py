"""当前任务协议下的补查、引用边界与失败恢复。"""
from tests.replay import setUpModule, tearDownModule
import unittest
from unittest.mock import patch

from tests import test_routed as fixture
from tests.test_routed import plan, scope, answer, lookup, step


class RoutingRecoveryTests(unittest.TestCase):
    setUp = fixture.RoutedTests.setUp
    ask = fixture.RoutedTests.ask

    def tools(self, result):
        return [x["tool"] for x in self.service.store.trace(result["id"])["trace"]]

    def test_single_policy_survives_missing_reference(self):
        result = self.ask("这笔怎么开发票", plan(("search_policy", "发票"), output=scope()),
                          answer("可在发票中心开票。"))
        self.assertIn("开票", result["answer"])
        self.assertEqual(self.tools(result), ["search_policy"])
        self.assertTrue(result["sources"])
        self.assertFalse(result["degraded"])

    def test_supplement_cannot_introduce_an_unmentioned_order(self):
        result = self.ask("查10088物流", plan(("get_logistics", "10088"), no_writes=True),
                          lookup( ("get_order", "10089")))
        self.assertEqual(self.tools(result), ["get_logistics"])
        self.assertNotIn("iPad", result["answer"])
        self.assertFalse(result["ticket"])

    def test_retry_checks_ownership_and_does_not_repeat_denied_query(self):
        result = self.ask("查询10091的商品和物流", plan(("get_order", "10091"), no_writes=True),
                          lookup(("get_logistics", "10091")))
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(self.tools(result), ["get_order"])
        self.assertNotIn("旅行包", result["answer"])
        self.assertFalse(result["ticket"])

    def test_missing_order_resumes_with_explicit_id(self):
        result = self.ask("这笔快递到哪了", plan(branch="order"), answer("请提供订单号", action="clarify"))
        self.assertEqual(result["outcome"], "clarify")
        self.assertFalse(self.tools(result))
        follow = self.ask("10088", plan(("get_logistics", "10088"), output=scope("rows", ["物流动态"])), answer("上海"))
        self.assertIn("上海", follow["answer"])
        self.assertEqual(self.tools(follow), ["get_logistics"])

    def test_wrong_protocol_cannot_trigger_transaction_or_order_lookup(self):
        for name in ("understand", "next_read"):
            result = self.ask("查10090的退款条件", step(name, intent="refund"))
            self.assertTrue(result["degraded"])
            self.assertFalse(self.tools(result))
            self.assertFalse(self.service.store.load("alice", "s").get("pending"))
        self.assertFalse(self.service.store.refunds() or self.service.store.tickets())

    def test_failed_plan_invalidates_quote(self):
        self.assertEqual(self.ask("申请退款10090")["outcome"], "confirm")
        result = self.ask("请问发票怎么开", TimeoutError("private"))
        self.assertTrue(result["degraded"])
        self.assertNotIn("private", str(result))
        self.assertNotIn("pending", self.service.store.load("alice", "s"))
        self.assertEqual(self.ask("确认退款10090")["outcome"], "confirm")
        self.assertFalse(self.service.store.refunds())

    def test_resume_restores_plan_without_repeating_model_or_policy_lookup(self):
        def stop(label):
            if label == "调度查询与补查":
                raise ConnectionError
        prompt = "这笔怎么开发票"
        with self.assertRaises(ConnectionError):
            self.ask(prompt, plan(("search_policy", "发票"), output=scope()),
                     request_id="resume", progress=stop)
        with patch.object(self.service.tools.kb, "candidates", side_effect=AssertionError):
            result = self.ask(prompt, answer("可在发票中心开票。"), request_id="resume")
        self.assertIn("开票", result["answer"])
        self.assertEqual(self.tools(result), ["search_policy"])
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(result, self.ask(prompt, request_id="resume"))
