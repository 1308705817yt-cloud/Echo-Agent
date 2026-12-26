"""真实适配器输出经结构化验证后，按依赖分别处理订单、政策与交易。"""
import unittest
from unittest.mock import Mock

from experiments import paired_routing, routing_delta
from harness.knowledge import Knowledge
from harness.service import Service
from harness.state import Understanding
from harness.store import Store


def choice(*topics, intent="faq", reference="不明", **kwargs):
    return Understanding.model_validate(dict(intent=intent, topics=topics, reference=reference,
                                             confidence=.95, emotion="normal", urgent=False,
                                             excluded=[]) | kwargs)


class RoutingRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.model = Mock()
        self.svc = Service(self.store, self.model)

    def ask(self, text, response, sid="case", **kwargs):
        self.model.classify.return_value = response
        return self.svc.chat("alice", sid, text, **kwargs)

    def tools(self, result):
        return [x["tool"] for x in self.store.trace(result["id"])["trace"]]

    def test_single_policy_survives_missing_reference(self):
        r = self.ask("这笔怎么开发票", choice("发票", reference="本句指定"))
        self.assertEqual(r["outcome"], "resolved")
        self.assertIn("开票", r["answer"])
        self.assertEqual(self.tools(r), ["search_policy"])
        self.assertTrue(r["sources"])
        self.assertFalse(r["degraded"])

    def test_missing_order_never_guesses_from_history_and_resumes_only_missing(self):
        for i, flags in enumerate(({}, {"ordered_retry": True}, {"autonomous": True})):
            self.svc = Service(self.store, self.model, **flags)
            sid = f"scope{i}"
            self.ask("查订单10089", choice("订单", intent="order", reference="本句指定"), sid)
            r = self.ask("上一笔快递单号和退款一般多久到账",
                         choice("物流", "退款到账", reference="前一笔", intent="logistics", fields=["单号"]), sid)
            self.assertIn("工作日", r["answer"])
            self.assertIn("订单号", r["answer"])
            self.assertNotIn("10089", r["answer"])
            self.assertEqual(r["outcome"], "clarify")
            self.assertEqual(self.tools(r), ["search_policy"])
            self.assertEqual(self.store.load("alice", sid)["agent_waiting"], ["物流"])
            self.model.classify.reset_mock()
            follow = self.ask("10088", None, sid)
            self.model.classify.assert_not_called()
            self.assertEqual(self.tools(follow), ["get_order", "get_logistics"])
            self.assertIn("SF10088001", follow["answer"])
            self.assertNotIn("工作日", follow["answer"])

    def test_recovery_does_not_bypass_ownership(self):
        self.ask("前一笔实付多少，发票怎么开", choice("实付", "发票", intent="order"))
        result = self.ask("10091", None)
        self.assertNotIn("旅行包", result["answer"])
        self.assertNotIn("99 元", result["answer"])
        self.assertNotIn("search_policy", self.tools(result))

    def test_same_role_duplicates_merge_without_mutating_input(self):
        c = choice("物流", "退款到账", intent="logistics", reference="最近一笔",
                   segments=[dict(part=0, role="请求", topics=[x]) for x in ("物流", "退款到账")])
        r = self.ask("我的订单怎么还没到？另外退款一般多久到账？", c)
        self.assertEqual(len(c.segments), 2)
        self.assertIn("工作日", r["answer"])
        self.assertEqual(r["outcome"], "clarify")
        self.assertTrue(any(e["stage"] == "merge_segments" for e in r["inference"]))
        self.assertFalse(r["ticket"] or r["degraded"])

    def test_conflict_cannot_recover_denied_topics(self):
        c = choice("发票", "退货运费", "订单", segments=[
            dict(part=0, role=role, topics=["发票"]) for role in ("请求", "否定")])
        r = self.ask("发票怎么开，退货运费谁出，查订单10088", c)
        self.assertEqual(self.tools(r), ["search_policy"])
        self.assertNotIn("发票中心", r["answer"])
        self.assertNotIn("iPhone", r["answer"])
        self.assertIn("买家承担", r["answer"])
        self.assertEqual(r["outcome"], "clarify")

    def test_invalid_segment_cannot_trigger_transaction_or_order_lookup(self):
        c = choice("实付", "发票", "退货运费", intent="refund",
                   segments=[dict(part=10, role="请求", topics=["物流"])])
        r = self.ask("10090申请退款，发票怎么开", c)
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(self.tools(r), ["search_policy"])
        self.assertIn("发票中心", r["answer"])
        self.assertNotIn("买家承担", r["answer"])
        self.assertFalse(self.store.load("alice", "case").get("pending"))
        self.assertFalse(self.store.refunds() or self.store.tickets())

    def test_uncertainty_needs_independent_support(self):
        r = self.ask("查订单10088，退货运费、发票怎么开",
                     choice("订单", "发票", "退货运费", "修改地址", confidence=.3, excluded=["退货运费"]))
        self.assertEqual(self.tools(r), ["search_policy"])
        self.assertIn("发票中心", r["answer"])
        self.assertNotIn("买家承担", r["answer"])
        self.assertEqual(r["outcome"], "clarify")
        self.assertFalse(self.store.tickets())

    def test_unbound_refund_cannot_reuse_pending_quote(self):
        self.ask("申请退款10090", choice(intent="refund"))
        self.assertIn("pending", self.store.load("alice", "case"))
        r = self.ask("上一笔我想申请退款，顺便问发票怎么开？",
                     choice("发票", intent="refund", reference="前一笔"))
        self.assertIn("没有发起退款", r["answer"])
        self.assertEqual(self.tools(r), ["search_policy"])
        self.assertNotIn("pending", self.store.load("alice", "case"))
        self.ask("确认退款10090", choice(intent="refund"))
        self.assertFalse(self.store.refunds())

    def test_new_read_replaces_old_refund_followup(self):
        self.ask("申请退款", choice(intent="refund", reference="最近一笔"))
        self.assertEqual(self.store.load("alice", "case")["awaiting"], "refund")
        self.ask("物流到哪了，发票怎么开", choice("物流", "发票", intent="logistics"))
        follow = self.ask("10090", None)
        self.assertEqual(self.tools(follow), ["get_order", "get_logistics"])
        self.assertNotIn("pending", self.store.load("alice", "case"))

    def test_ticket_context_is_not_guessed(self):
        for intent in ("human", "complaint", "ticket_status"):
            r = self.ask("这笔工单还有发票怎么开", choice("发票", intent=intent))
            self.assertEqual(self.tools(r), ["search_policy"])
            self.assertEqual(r["outcome"], "clarify")
            self.assertIn("工单", r["answer"])
            self.assertIn("开票", r["answer"])
        self.assertFalse(self.store.tickets())

    def test_checkpoint_replay_preserves_read_guard(self):
        def stop(stage):
            if stage == "识别需求":
                raise ConnectionError
        q, c = "申请退款，发票怎么开", choice("发票", intent="refund")
        with self.assertRaises(ConnectionError):
            self.ask(q, c, request_id="recover", progress=stop)
        r = self.ask(q, None, request_id="recover")
        self.model.classify.assert_called_once()
        self.assertIn("没有发起退款", r["answer"])
        self.assertEqual(self.tools(r), ["search_policy"])

    def test_paired_replay_uses_one_classification_and_no_question_cache(self):
        text = "我这笔怎么开票"
        self.model.classify.return_value = choice("发票")
        kb = Knowledge()
        row = paired_routing.capture_window(text, self.model, kb)
        self.assertNotIn(text, str(row))
        row["before"].update(topics=[], supported=[])
        report = routing_delta.compare([[text]], [{"发票"}], [[row]], kb)
        self.model.classify.assert_called_once()
        self.assertEqual(report["routing_delta"]["gained"], 1)
        self.assertEqual(report["evidence_delta"]["gained"], 1)
