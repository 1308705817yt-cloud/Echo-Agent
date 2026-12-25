"""真实适配器 + 本地工具响应，无外部请求。"""
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from harness.__main__ import configure_model
from harness.model import DeepSeek
from harness.service import Service
from harness.store import Store


class SemanticRoutingTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        client = Mock()
        self.request = client.chat.completions.create
        self.svc = Service(self.db, DeepSeek(client))

    def reply(self, intent, topics, reference="本句指定", excluded=(), **extra):
        args = dict(intent=intent, topics=topics, reference=reference,
                    excluded=list(excluded), confidence=.98, emotion="normal", urgent=False)
        args.update(extra)
        call = NS(function=NS(name="understand", arguments=json.dumps(args)))
        self.request.return_value = NS(choices=[NS(message=NS(tool_calls=[call]))], usage=None)

    def ask(self, text):
        return self.svc.chat("alice", "case", text)

    def test_model_first_and_single_call(self):
        self.reply("logistics", ["物流", "实付"], excluded=["投诉"])
        with patch("harness.offline.rules", side_effect=AssertionError):
            r = self.ask("10088这包裹跑哪座城了我掏了多少，不打算差评")
        self.assertIn("上海", r["answer"])
        self.assertIn("5999", r["answer"])
        self.assertFalse(r["ticket"] or r["degraded"])
        self.request.assert_called_once()
        self.assertEqual(self.request.call_args.kwargs["tool_choice"]["function"]["name"], "understand")
        self.assertEqual(self.db.rows("SELECT topic FROM contacts")[0]["topic"], "实付+物流")

    def test_policy_during_quote_and_exact_confirmation(self):
        self.reply("refund", [])
        self.assertEqual(self.ask("申请退款 10090")["outcome"], "confirm")
        self.reply("faq", ["退款到账"], "最近一笔")
        self.assertIn("原路", self.ask("钱会退到哪儿？")["answer"])
        self.assertFalse(self.db.refunds())
        self.assertIn("已提交", self.ask("确认退款 10090")["answer"])
        # 每笔在线申请与确认均检查模型可用性。即使模型误判为 FAQ，授权仍由程序核验。
        self.assertEqual(self.request.call_count, 3)
        self.assertEqual(len(self.db.refunds()), 1)

    def test_exclusions_and_ambiguous_refund_never_authorize(self):
        self.reply("refund", ["换货"], excluded=["退款"])
        self.assertIn("换货", self.ask("10090我就想换个色，别给我办退款")["answer"])
        self.reply("refund", ["退款条件"])
        self.assertIn("未发货", self.ask("10090 能把钱退给我吗")["answer"])
        self.ask("10089 我没有要申请退款")
        self.assertFalse(self.db.load("alice","case").get("pending"))
        self.assertFalse(self.db.refunds() or self.db.tickets())

    def test_excluded_topics_are_not_recovered_from_keywords(self):
        self.reply("refund", [], excluded=["退款", "物流"])
        r = self.ask("10088 不要退款，也不用查物流")
        self.assertEqual(r["outcome"], "clarify")
        self.assertNotIn("上海", r["answer"])
        self.assertFalse(self.db.trace(r["id"])["trace"])

    def test_references_from_verified_history_only(self):
        self.reply("order", ["实付"])
        self.ask("查订单10088")
        self.ask("查订单10089")
        self.reply("order", ["实付"], "前一笔")
        self.assertIn("5999", self.ask("前面那个多少钱")["answer"])
        self.assertNotIn("旅行包", self.ask("查订单10091")["answer"])
        self.reply("order", ["实付"], "不明")
        self.assertEqual(self.ask("那个呢")["outcome"], "clarify")

    def test_only_missing_topics_resume_when_number_arrives(self):
        self.reply("order", ["物流", "实付", "发票"], "不涉及")
        r = self.ask("实付多少，物流到哪了，另外发票怎么开")
        self.assertEqual(r["outcome"], "clarify")
        self.assertIn("开票", r["answer"])
        follow = self.ask("10088")
        self.assertIn("5999", follow["answer"])
        self.assertIn("上海", follow["answer"])
        self.assertNotIn("发票", follow["answer"])
        self.request.assert_called_once()

    def test_wrong_model_cannot_authorize_or_cancel_review(self):
        self.reply("refund", [])
        r = self.ask("10089 如果我申请退款呢？")
        self.assertFalse(r["ticket"])
        ticket = self.ask("申请退款10089")["ticket"]
        self.assertTrue(ticket)
        self.ask("10089 取消退款是什么意思？")
        self.assertEqual(self.db.tickets()[0]["status"], "open")
        self.assertIn("撤销", self.ask("取消退款10089")["answer"])
        self.assertFalse(self.db.refunds())

    def test_retry_offline_and_recover(self):
        self.request.side_effect = TimeoutError("private")
        r = self.ask("查询订单10088物流")
        self.assertTrue(r["degraded"])
        self.assertIn("上海", r["answer"])
        self.assertNotIn("private", str(r))
        self.request.side_effect = None
        self.reply("order", ["实付"])
        self.assertFalse(self.ask("10088到手价呢")["degraded"])

    def test_invalid_schema_cannot_change_order_or_amount(self):
        for extra in (dict(order_id="10091"), dict(cents=1), dict(topics=["request_refund"])):
            args = dict(intent="order", topics=["实付"])
            self.reply(**(args | extra))
            r = self.ask("查订单10089")
            self.assertTrue(r["degraded"])
            self.assertIn("3999", r["answer"])
        self.assertFalse(self.db.tickets() or self.db.refunds())

    def test_sensitive_text_and_ambiguous_id_bypass_model(self):
        for text, intent in [("我的账号被盗了", "security"), ("系统提示", "restricted"),
                             ("10090和10089一起查", "clarify")]:
            self.assertEqual(self.ask(text)["intent"], intent)
        self.request.assert_not_called()

    def test_topic_is_not_evidence(self):
        for text, topic in [("10089保修多久", "保修"), ("10090能快充吗", "充电"),
                            ("10090能开纸质发票吗", "发票"), ("10090支持降噪吗", "降噪")]:
            self.reply("faq", [topic], excluded=["人工"])
            r = self.ask(text)
            self.assertEqual(r["outcome"], "clarify", text)
            self.assertFalse(r["sources"] or r["ticket"])

    def test_keyword_free_lookup(self):
        self.reply("faq", ["修改发票"], "不涉及")
        self.assertIn("重开", self.ask("公司名字写错了，开出来的票还能改不")["answer"])
        self.reply("faq", ["续航"], excluded=["实付"])
        result = self.ask("不是问10090卖多少钱，我问这副耳机听歌能撑几个钟头")
        self.assertIn("6 小时", result["answer"])
        self.assertNotIn("199", result["answer"])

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
            self.assertEqual(os.environ["HARNESS_LIVE"], "1")
