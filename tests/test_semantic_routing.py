"""真实适配器 + 本地工具响应，无外部请求。"""
from tests.replay import setUpModule, tearDownModule
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from harness.__main__ import configure_model
from tests import test_routed as fixture
from tests.test_routed import plan, scope, answer


class SemanticRoutingTests(unittest.TestCase):
    setUp = fixture.RoutedTests.setUp
    ask = fixture.RoutedTests.ask

    def test_only_task_protocol_used_for_lookup(self):
        with patch("harness.offline.rules", side_effect=AssertionError):
            r = self.ask("10088这包裹跑哪座城了我掏了多少，不打算差评",
                         plan(("get_logistics", "10088"), output=scope("rows", ["物流动态", "实付"])), answer("上海，5999元"))
        self.assertIn("上海", r["answer"])
        self.assertIn("5999", r["answer"])
        self.assertFalse(r["ticket"] or r["degraded"])
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(self.api.call_args.kwargs["tool_choice"]["function"]["name"], "answer")

    def test_policy_during_quote_and_exact_confirmation(self):
        self.assertEqual(self.ask("申请退款 10090")["outcome"], "confirm")
        r = self.ask("钱会退到哪儿？", plan(("search_policy", "退款到账"), output=scope()),
                     answer("原路返回"))
        self.assertIn("原路", r["answer"])
        self.assertFalse(self.service.store.refunds())
        self.assertIn("已提交", self.ask("确认退款 10090")["answer"])
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(len(self.service.store.refunds()), 1)

    def test_model_cannot_authorize_or_cancel_review(self):
        r = self.ask("10089 如果我申请退款呢？", plan(branch="operation"), answer("请确认需求", action="clarify"))
        self.assertFalse(r["ticket"])
        ticket = self.ask("申请退款10089")["ticket"]
        self.assertTrue(ticket)
        self.ask("10089 取消退款是什么意思？", plan(branch="operation"), answer("请确认需求", action="clarify"))
        self.assertEqual(self.service.store.tickets()[0]["status"], "open")
        self.assertIn("撤销", self.ask("取消退款10089")["answer"])
        self.assertFalse(self.service.store.refunds())

    def test_only_requested_shipping_fields_are_rendered(self):
        result = self.ask("家里人提到过投诉价格，10088快递到哪了",
                          plan(("get_logistics", "10088"), output=scope("rows", ["物流动态"])), answer("上海"))
        self.assertIn("上海", result["answer"])
        self.assertNotIn("5999", result["answer"])
        self.assertFalse(self.service.store.tickets())

    def test_planning_failure_and_recovery(self):
        r = self.ask("查询订单10088物流", TimeoutError("private"))
        self.assertTrue(r["degraded"])
        self.assertEqual(r["outcome"], "blocked")
        self.assertNotIn("private", str(r))
        self.assertFalse(self.service.store.trace(r["id"])["trace"])
        r = self.ask("10088到手价呢", plan(("get_order", "10088"), output=scope("rows", ["实付"])), answer("5999元"))
        self.assertFalse(r["degraded"])
        self.assertIn("5999", r["answer"])

    def test_invalid_schema_cannot_change_order_or_amount(self):
        for extra in (dict(order_id="10091"), dict(cents=1), dict(tool="request_refund")):
            reply = plan(("get_order", "10089"))
            call = reply.choices[0].message.tool_calls[0].function
            call.arguments = json.dumps(json.loads(call.arguments) | extra)
            r = self.ask("查订单10089", reply)
            self.assertTrue(r["degraded"])
            self.assertFalse(self.service.store.trace(r["id"])["trace"])
        self.assertFalse(self.service.store.tickets() or self.service.store.refunds())

    def test_keyword_free_lookup(self):
        r = self.ask("公司名字写错了，开出来的票还能改不",
                     plan(("search_policy", "修改发票"), output=scope()), answer("可重开"))
        self.assertIn("重开", r["answer"])
        self.assertTrue(r["sources"])

    def test_followup_reuses_only_a_verified_order(self):
        self.ask("订单10088 查询商品", plan(("get_order", "10088"), output=scope("rows", ["商品"])), answer("手机"))
        result = self.ask("那它目前在什么地方呢",
                          plan(("get_logistics", "10088"), output=scope("rows", ["物流动态"])), answer("上海"))
        self.assertIn("上海", result["answer"])
        self.assertNotIn("5999", result["answer"])

    def test_launch_mode(self):
        with patch.dict(os.environ, {}, clear=True), patch("harness.model.use_project_key") as load:
            args = NS(live=False, offline=True, project_key=False)
            configure_model(args)
            load.assert_not_called()
            self.assertEqual(os.environ.pop("HARNESS_LIVE"), "0")
            args.offline = False
            configure_model(args)
            self.assertEqual(os.environ.pop("HARNESS_LIVE"), "0")
            os.environ["DEEPSEEK_API_KEY"] = "fake"
            configure_model(args)
            self.assertEqual(os.environ["HARNESS_LIVE"], "0")
            load.assert_not_called()
            args.live = True
            configure_model(args)
            load.assert_called_once_with(prefer_file=False)
            self.assertEqual(os.environ["HARNESS_LIVE"], "1")
