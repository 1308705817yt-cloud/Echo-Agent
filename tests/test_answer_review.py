"""在线答复不再单独调用审核模型。服务端只处理输出和工具边界。"""
import json
import os
import unittest
from unittest.mock import Mock, patch

from harness.model import DeepSeek
from harness.service import Service
from harness.store import Store
from tests.test_dialogue import step
from tests.test_tool_dialogue import message


class AnswerBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        client = Mock()
        self.api = client.chat.completions.create
        self.service = Service(self.store, DeepSeek(client), autonomous=True, learn=False)

    def run_flow(self, question, *steps, **kw):
        self.api.side_effect = steps
        return self.service.chat("alice", "boundary", question, **kw)

    def packet(self, i):
        return json.loads(self.api.call_args_list[i].kwargs["messages"][1]["content"])

    def test_output_guard_can_requery_for_missing_facts(self):
        r = self.run_flow("想了解期限", message("期限为7天。"), step(search=["退款条件"]),
                          step(answer="已签收商品在签收后7天内可申请退货退款。", sources=[0]))
        self.assertIn("feedback", self.packet(1))
        self.assertTrue(self.packet(1)["can_lookup"])
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(r["outcome"], "resolved")
        self.assertNotIn("feedback", self.packet(2))

    def test_numeric_fact_must_come_from_the_selected_rows(self):
        r = self.run_flow("请说明时效", step(search=["退款到账", "配送时效"]),
                          step(answer="需要48小时。", sources=[1]),
                          step(answer="现货通常在付款后48小时内发货。", sources=[0]))
        self.assertIn("feedback", self.packet(2))
        self.assertNotIn("需要48小时", r["answer"])
        self.assertEqual(r["sources"], ["商品与配送 · 配送时效"])

    def test_only_current_sources_and_no_forged_receipt(self):
        r = self.run_flow("介绍一下", step(search=["发票"]),
                          step(answer="前一版", sources=[-1]),
                          message("已为您提交退款"), message("需要核实订单状态。"))
        self.assertEqual(r["answer"], "需要核实订单状态。")
        self.assertFalse(self.store.refunds() or self.store.tickets())
        self.assertFalse(r["sources"])
        self.assertEqual(self.api.call_count, 4)

    def test_no_exposure_after_exhaustion_or_late_service_call(self):
        with patch.dict(os.environ, HARNESS_MAX_STEPS="3"):
            r = self.run_flow("公开查询", step(search=["配送时效"]), message("已为您提交退款"))
        self.assertNotIn("已为您提交", r["answer"])
        self.assertTrue(r["degraded"])
        self.assertFalse(self.packet(1)["can_lookup"])
        r = self.run_flow("查询下", step(search=["公开查询"]), step(service="human"))
        self.assertTrue(r["degraded"])
        self.assertFalse(self.store.refunds() or self.store.tickets())

    def test_single_step_can_ask_for_input_without_lookup(self):
        with patch.dict(os.environ, HARNESS_MAX_STEPS="1"):
            r = self.run_flow("查一下", message("您希望核对哪项信息？"))
        self.assertEqual(self.api.call_count, 1)
        self.assertFalse(self.packet(0)["can_lookup"])
        self.assertEqual(r["answer"], "您希望核对哪项信息？")

    def test_denied_fields_do_not_leak_in_followup(self):
        self.run_flow("我想查包裹位置，不要查金额", step(answer="请提供订单号。", missing=["订单号"]))
        self.assertIn("物流", self.packet(0)["after_id"])
        self.assertNotIn("实付", self.packet(0)["after_id"])
        r = self.run_flow("10088", step(read=["物流", "实付"]), step(answer="包裹已到上海。", sources=[0]))
        self.assertEqual(self.packet(-1)["after_id"], [])
        self.assertNotIn("5999", str(self.packet(-1)))
        self.assertEqual(r["answer"], "包裹已到上海。")
