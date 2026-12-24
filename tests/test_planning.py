"""拆解、证据范围、口语背景和补查的跨模块回归。"""
import unittest
from unittest.mock import Mock
from types import SimpleNamespace as NS

from harness.contrast import compare
from harness.planning import plan_readonly
from harness.router import aligned_parts
from harness.service import Service
from harness.store import Store


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.service = Service(self.store)

    def ask(self, q):
        return self.service.chat("alice", "session", q)

    @staticmethod
    def coverage(result):
        return next(e for e in result["inference"] if e["stage"]=="coverage")

    def test_alignment_requires_original_words(self):
        self.assertEqual(aligned_parts("价格，怎么开票？", ["价格","怎么开票"]), ["价格","怎么开票"])
        for wrong in (["退款","开发票"], ["开发票","别退款"], ["别退款","开发票10091"]):
            self.assertFalse(aligned_parts("别退款，开发票", wrong))
        self.assertFalse(aligned_parts("电话13812345678，运费", ["电话13812345678","运费"]))

    def test_preserve_limitations_from_source(self):
        plan = plan_readonly("有纸质发票吗，物流怎样", ["有纸质","发票吗","物流怎样"])
        self.assertEqual(plan, ["有纸质发票吗", "物流怎样"])
        result = self.ask("查10090的物流，纸质发票怎么开，能配对吗")
        self.assertEqual(result["outcome"],"handoff")
        self.assertIn("3 秒",result["answer"])
        self.assertNotIn("发票中心",result["answer"])
        self.assertEqual([i["supported"] for i in self.coverage(result)["items"]], [True,False,True])

    def test_filler_and_combined_order(self):
        result = self.ask("麻烦您了！我在对账，10092买的啥，实付多少，还有拒收手续，感谢！")
        self.assertEqual(result["outcome"],"resolved")
        self.assertEqual(self.coverage(result)["answered"],2)
        for fact in ("键盘","500","拒签"):
            self.assertIn(fact,result["answer"])
        self.assertEqual(sum(e["tool"]=="get_order" for e in self.store.trace(result["id"])["trace"]),1)

    def test_two_shipping_scopes_both_orders(self):
        for q in ("退货运费和普通运费分别怎么收", "普通邮费怎么算，寄回的快递费呢"):
            r = self.ask(q)
            self.assertEqual(r["outcome"], "resolved")
            self.assertIn("买家承担",r["answer"])
            self.assertIn("8 元",r["answer"])
            self.assertEqual(len(r["sources"]),2)

    def test_missing_order_only_resumes_outstanding_questions(self):
        r = self.ask("实付多少，物流到哪了，另外发票怎么开")
        self.assertEqual(r["outcome"],"clarify")
        self.assertIn("开票",r["answer"])
        self.assertEqual(self.coverage(r)["answered"],1)
        self.ask("谢谢你")
        follow = self.ask("10088")
        self.assertEqual(follow["outcome"],"resolved")
        self.assertIn("上海",follow["answer"])
        self.assertIn("5999",follow["answer"])
        self.assertNotIn("开票",follow["answer"])
        self.assertNotIn("awaiting_reads",self.store.load("alice","session"))
        self.assertFalse(self.store.tickets())

    def test_negated_refund_keeps_only_read_goals(self):
        self.ask("申请退款10090")
        r = self.ask("10090先别申请退款，查物流和价格")
        self.assertEqual(self.coverage(r)["answered"],2)
        self.assertIn("没有发起退款",r["answer"])
        self.assertIn("未发货",r["answer"])
        self.assertIn("199",r["answer"])
        self.assertNotIn("pending",self.store.load("alice","session"))
        self.assertFalse(self.store.tickets() or self.store.refunds())

    def test_unknown_part_blocks_quote(self):
        result = self.ask("10090申请退款，配对怎么操作，防水性能呢")
        self.assertEqual(result["outcome"],"handoff")
        self.assertIn("3 秒", result["answer"])
        self.assertNotIn("pending", self.store.load("alice","session"))
        self.assertFalse(self.store.refunds())

    def test_followup_binds_to_evidence_not_its_own_search(self):
        r = self.ask("想咨询一下，订单10090物流到哪了，少发了配件，得提供什么照片？")
        self.assertEqual(r["outcome"],"resolved")
        self.assertIn("面单",r["answer"])
        self.assertEqual(self.coverage(r)["total"],2)
        other = self.ask("查下物流，缺件怎么补发？需要什么视频？")
        self.assertNotEqual(other["outcome"],"resolved")
        self.assertIn("未发货",other["answer"])

    def test_context_keeps_unknown_condition(self):
        r = self.ask("如果我想开纸质的，发票如何申请，另外耳机如何配对")
        self.assertNotEqual(r["outcome"],"resolved")
        self.assertNotIn("发票中心", r["answer"])
        self.assertIn("3 秒", r["answer"])

    def test_reject_excess_parts_without_calls(self):
        result = self.ask("10090物流、价格、发票、保修、配对、续航、运费")
        self.assertEqual(result["outcome"], "clarify")
        self.assertFalse(self.store.trace(result["id"])["trace"])

    def test_identifier_is_not_an_answer(self):
        result = self.ask("订单10090的积分倍率，另外想开票")
        self.assertNotEqual(result["outcome"], "resolved")
        self.assertIn("开票",result["answer"])
        self.assertNotIn("实付 199",result["answer"])

    def test_mock_omission_does_not_override_policy_scope(self):
        model = self.service.model = Mock()
        model.classify.return_value = NS(intent="logistics",confidence=.9,urgent=False,emotion="normal",
                                         parts=["查订单10088物流","发票"])
        model.complete.return_value = NS(tool_calls=[])
        r = self.ask("查订单10088物流，能开纸质发票吗")
        self.assertNotEqual(r["outcome"],"resolved")
        self.assertTrue(r["degraded"])
        self.assertNotIn("发票中心",r["answer"])
        self.assertIn("上海",r["answer"])

    def test_report_separates_direct_routes_from_model_success(self):
        model = Mock()
        report = compare([dict(history=[],question="别转人工，查订单10090",
                               facts=["199"],tools=["get_order"])],model)
        self.assertEqual(report["model"]["correct"],0)
        self.assertEqual(report["model"]["system_correct"],1)
        self.assertEqual(report["usage"]["requests"],0)
        model.classify.assert_not_called()
