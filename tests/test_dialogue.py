"""真实适配器的网络边界测试。用任意领域资料验证按需读取。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from harness.knowledge import Knowledge
from harness.model import DeepSeek
from harness.service import Service, configured_service
from harness.store import Store


def step(name=None, **data):
    if name is None:
        name = ("search_knowledge" if "search" in data else "read_records" if "read" in data
                else "request_service" if "service" in data else "answer")
    call = NS(function=NS(name=name, arguments=json.dumps(data)))
    return NS(choices=[NS(message=NS(tool_calls=[call]))],
              usage=NS(prompt_tokens=50, completion_tokens=20))


def message(text, *calls):
    tools = [c.choices[0].message.tool_calls[0] for c in calls]
    return NS(choices=[NS(message=NS(content=text, tool_calls=tools or None))],
              usage=NS(prompt_tokens=100, completion_tokens=40))


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        client = Mock()
        self.api = client.chat.completions.create
        self.svc = Service(self.db, DeepSeek(client), autonomous=True)

    def run_turn(self, question, *steps, **options):
        self.api.side_effect = steps
        return self.svc.chat("alice", "s", question, **options)

    def packet(self, n=-1):
        return json.loads(self.api.call_args_list[n].kwargs["messages"][1]["content"])

    def test_live_defaults_and_opt_out(self):
        from fastapi.testclient import TestClient
        from harness.api import create_app
        with patch.dict(os.environ, {"HARNESS_LIVE": "1", "HARNESS_DB": ":memory:"}, clear=True), \
                patch("harness.service.DeepSeek", return_value=self.svc.model):
            for options, enabled in [({}, True), ({"autonomous": False}, False), ({"ordered_retry": True}, False)]:
                svc = configured_service(**options)
                self.addCleanup(svc.store.db.close)
                with TestClient(create_app(svc, "admin")) as api:
                    self.assertIs(api.get("/api/runtime").json()["dialogue"], enabled)
        self.api.assert_not_called()

    def test_repeat_query_stops_and_disallows_actions_after_read(self):
        self.run_turn("查询公开资料", step(search=["指南"]), step(search=["指 南"]),
                      step(text="请补充资料名称。", missing=["待补充信息"]))
        self.assertEqual(self.packet()["searched"], ["指南"])
        self.assertIn("没有新的可执行查询", self.packet()["feedback"])
        r = self.run_turn("帮忙看看", step(search=["公开规则"]), step(service="human"))
        self.assertTrue(r["degraded"])
        self.assertFalse(self.db.tickets() or self.db.refunds())

    def test_order_references_and_price_followup(self):
        self.run_turn("想知道实际付了多少钱", step(text="请回复订单号。", missing=["待补充信息"]))
        self.run_turn("10090", step(read=["实付"]), step(text="您付了199元。", sources=[0]))
        self.assertIn("199", str(self.packet()["facts"]))
        self.run_turn("10088物流", step(read=["物流"]), step(text="到上海了。", sources=[0]))
        r = self.run_turn("前一笔的订单状态", step(read=["订单"], reference="前一笔"),
                          step(text="您前一笔订单还没发货。", sources=[0]))
        self.assertFalse(r["degraded"])
        self.assertIn("蓝牙耳机", str(self.packet()["facts"]))
        self.assertNotIn("199", str(self.packet()["facts"]))

    def test_unseen_domain_and_large_catalog(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        file = folder / "指南.md"
        file.write_text("# 入馆须知\n携带预约凭证从西门入馆。\n" +
                        "".join(f"# 未命中目录{i}\n无关内容{i}。\n" for i in range(500)), encoding="utf8")
        self.svc.tools.kb = Knowledge(folder)
        text = "请带好预约凭证，走西门就能入馆。"
        r = self.run_turn("预约后怎么进场？", step(search=["入馆须知"]), step(text=text, sources=[0]))
        self.assertEqual(r["answer"], text)
        self.assertEqual(r["sources"], ["指南 · 入馆须知"])
        self.assertEqual(self.packet(0)["facts"], [])
        self.assertNotIn("入馆须知", str(self.api.call_args_list[0]))
        self.assertNotIn("未命中目录", str(self.api.call_args_list))
        self.assertEqual(len(self.packet()["facts"]), 1)

    def test_bound_hits_and_reformulation(self):
        def search(q, **options):
            return [dict(source=q + str(i), text="片段" * 400, private="secret") for i in range(60)]
        with patch.object(self.svc.tools.kb, "search", side_effect=search):
            self.run_turn("多个问题", step(search=["甲", "乙", "丙"]),
                          step(search=["甲", "丁"]), step(text="还缺适用条件", missing=["待补充信息"]))
        self.assertEqual(len(self.packet()["facts"]), 6)
        self.assertTrue(all(len(x["text"]) <= 400 for x in self.packet()["facts"]))
        self.assertEqual(self.packet()["searched"], ["甲", "乙", "丙", "丁"])
        self.assertNotIn("secret", str(self.api.call_args_list))

    def test_missing_evidence_query_again_then_answer(self):
        with patch.object(self.svc.tools.kb, "search", side_effect=[[], [dict(source="指南", text="南侧入口")]]):
            r = self.run_turn("从哪进", step(search=["通道"]), step(search=["入口"]),
                              step(text="请从南侧进入。", sources=[0]))
        self.assertEqual(self.packet(1)["facts"], [])
        self.assertEqual(r["answer"], "请从南侧进入。")
        self.assertEqual(r["sources"], ["指南"])

    def test_private_projections_and_late_order(self):
        r = self.run_turn("10088物流到哪了，不要实付", step(search=["配送"]),
                          step(read=["物流", "实付"]), step(text="包裹到了上海。", sources=[0]))
        self.assertFalse(r["degraded"])
        self.assertIn("上海", str(self.packet()["facts"]))
        for private in ("5999", "SF10088001", "实付分", "alice"):
            self.assertNotIn(private, str(self.api.call_args_list))

    def test_denied_record_and_forged_arguments(self):
        r = self.run_turn("10091物流", step(read=["物流"]))
        self.assertEqual(r["outcome"], "blocked")
        self.assertEqual(self.api.call_count, 1)
        self.assertNotIn("旅行包", r["answer"])
        for bad in (step(read=["物流"], order_id="10090"), step(service="request_refund"),
                    step(search=["私人邮箱 a@example.com"]), step(read=["request_refund"])):
            r = self.run_turn("帮我看看", bad)
            self.assertTrue(r["degraded"])
            self.assertFalse(self.db.refunds() or self.db.tickets())

    def test_protected_and_commands(self):
        self.run_turn("验证码123456")
        self.run_turn("申请退款10090")
        self.run_turn("确认退款10090")
        self.assertEqual(len(self.db.refunds()), 1)
        self.api.assert_not_called()

    def test_reject_bad_evidence_and_forged_receipt(self):
        for answer in (step(text="可以", sources=[9]), step(text="已为您提交退款", sources=[0]),
                       step(text="保证999元", sources=[0])):
            r = self.run_turn("咨询下运费", step(search=["运费"]), answer,
                              step(text="请补充配送地区。", missing=["待补充信息"]))
            self.assertIn("feedback", self.packet())
            self.assertTrue(self.packet()["can_lookup"])
            self.assertEqual(r["answer"], "请补充配送地区。")
            self.assertFalse(r["sources"] or self.db.refunds())

    def test_missing_id_resume_and_no_side_effects(self):
        r = self.run_turn("帮我查物流", step(text="请补充本次查询的订单编号。", missing=["待补充信息"]))
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(self.packet()["records"], [])
        self.assertNotIn("read_records", {t["function"]["name"] for t in self.api.call_args_list[-1].kwargs["tools"]})
        r = self.run_turn("10088", step(read=["物流"]), step(text="已到上海", sources=[0]))
        self.assertIn("上海", r["answer"])
        self.assertEqual(self.packet()["history"], ["帮我查物流"])
        self.assertEqual(self.api.call_count, 3)

    def test_checkpoint_and_tool_budget(self):
        def stop(stage):
            if stage == "查询证据":
                raise ConnectionError
        with patch.dict(os.environ, HARNESS_MAX_TOOLS="1"), self.assertRaises(ConnectionError):
            self.run_turn("我想咨询下", step(search=["运费", "配送"]), request_id="x", progress=stop)
        r = self.run_turn("我想咨询下", step(text="请先确定地区。", missing=["待补充信息"]), request_id="x")
        self.assertFalse(self.packet()["can_lookup"])
        self.assertEqual(len(self.db.trace(r["id"])["trace"]), 1)
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(self.run_turn("我想咨询下", request_id="x"), r)

    def test_output_guard_can_requery_for_missing_facts(self):
        r = self.run_turn("想了解期限", message("期限为7天。"), step(search=["退款条件"]),
                          step(text="已签收商品在签收后7天内可申请退货退款。", sources=[0]))
        self.assertIn("feedback", self.packet(1))
        self.assertTrue(self.packet(1)["can_lookup"])
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(r["outcome"], "resolved")
        self.assertNotIn("feedback", self.packet(2))

    def test_numeric_fact_must_come_from_the_selected_rows(self):
        r = self.run_turn("请说明时效", step(search=["退款到账", "配送时效"]),
                          step(text="需要48小时。", sources=[1]),
                          step(text="现货通常在付款后48小时内发货。", sources=[0]))
        self.assertIn("feedback", self.packet(2))
        self.assertNotIn("需要48小时", r["answer"])
        self.assertEqual(r["sources"], ["商品与配送 · 配送时效"])

    def test_only_current_sources_and_no_forged_receipt(self):
        r = self.run_turn("介绍一下", step(search=["发票"]),
                          step(text="前一版", sources=[-1]),
                          message("已为您提交退款"), message("需要核实订单状态。"))
        self.assertEqual(r["answer"], "需要核实订单状态。")
        self.assertFalse(self.db.refunds() or self.db.tickets())
        self.assertFalse(r["sources"])
        self.assertEqual(self.api.call_count, 4)

    def test_no_exposure_after_exhaustion_or_late_service_call(self):
        with patch.dict(os.environ, HARNESS_MAX_STEPS="3"):
            r = self.run_turn("公开查询", step(search=["配送时效"]), message("已为您提交退款"))
        self.assertNotIn("已为您提交", r["answer"])
        self.assertTrue(r["degraded"])
        self.assertFalse(self.packet(1)["can_lookup"])
        r = self.run_turn("查询下", step(search=["公开查询"]), step(service="human"))
        self.assertTrue(r["degraded"])
        self.assertFalse(self.db.refunds() or self.db.tickets())

    def test_single_step_can_ask_for_input_without_lookup(self):
        with patch.dict(os.environ, HARNESS_MAX_STEPS="1"):
            r = self.run_turn("查一下", message("您希望核对哪项信息？"))
        self.assertEqual(self.api.call_count, 1)
        self.assertFalse(self.packet(0)["can_lookup"])
        self.assertEqual(r["answer"], "您希望核对哪项信息？")

    def test_denied_fields_do_not_leak_in_followup(self):
        self.run_turn("我想查包裹位置，不要查金额", step(text="请提供订单号。", missing=["订单号"]))
        self.assertIn("物流", self.packet(0)["after_id"])
        self.assertNotIn("实付", self.packet(0)["after_id"])
        r = self.run_turn("10088", step(read=["物流", "实付"]), step(text="包裹已到上海。", sources=[0]))
        self.assertEqual(self.packet(-1)["after_id"], [])
        self.assertNotIn("5999", str(self.packet(-1)))
        self.assertEqual(r["answer"], "包裹已到上海。")
