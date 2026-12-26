"""共享语义、原句覆盖和人工接管。模型响应使用本地桩。"""
import json
import unittest
from unittest.mock import Mock, patch

from harness.model import Understanding
from harness.service import Service
from harness.store import Store


def understanding(**overrides):
    values = dict(intent="logistics", confidence=.99, emotion="normal", urgent=False,
                  reference="本句指定", topics=["物流"], excluded=[])
    return Understanding.model_validate(values | overrides)


class SharedFlowTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.svc = Service(self.db)

    def ask(self, question, sid="s", **kwargs):
        return self.svc.chat("alice", sid, question, **kwargs)

    def test_unrecognized_questions_remain_in_coverage_in_both_modes(self):
        for auto in (False, True):
            self.svc.autonomous = auto
            r = self.ask("10088物流、支持以旧换新吗、积分怎么用")
            self.assertIn("上海", r["answer"])
            for part in ("支持以旧换新吗", "积分怎么用", "尚未解决"):
                self.assertIn(part, r["answer"])
            coverage = next(e for e in r["inference"] if e["stage"] == "coverage")
            self.assertEqual((coverage["answered"], coverage["total"]), (1, 3))
            self.assertNotEqual(r["outcome"], "resolved")
            r = self.ask("能用京豆吗，能分期吗")
            self.assertIn("京豆", r["answer"])
            self.assertIn("分期", r["answer"])
        self.assertEqual(self.db.stats()["automation_rate"], 0)

    def test_model_omission_detected_without_model_reporting_other(self):
        self.svc.model = Mock()
        self.svc.model.classify.return_value = understanding()
        r = self.ask("10088物流、可以用优惠券吗")
        self.assertIn("上海", r["answer"])
        self.assertIn("可以用优惠券吗", r["answer"])
        self.assertNotEqual(r["outcome"], "resolved")
        self.svc.model.classify.assert_called_once()

    def test_semantic_segments_fields_and_exclusions(self):
        self.svc.model = Mock()
        self.svc.model.classify.return_value = understanding(
            topics=[], fields=["承运商", "单号"], excluded=["实付"],
            segments=[dict(part=0, role="请求", topics=["物流"]),
                      dict(part=1, role="请求", topics=["发票"]),
                      dict(part=2, role="否定", topics=["实付"])])
        r = self.ask("10088谁在送，报账那张票去哪拿，不查实付")
        for fact in ("顺丰", "SF10088001", "开票"):
            self.assertIn(fact, r["answer"])
        self.assertNotIn("5999", r["answer"])
        self.assertEqual(r["outcome"], "resolved")

    def test_quote_cancellation_and_refund_duration_are_not_applications(self):
        for auto in (False, True):
            self.svc.autonomous = auto
            self.ask("申请退款10090")
            self.ask("我不想退了")
            self.assertNotIn("pending", self.db.load("alice", "s"))
            self.assertIn("工作日", self.ask("10090退款要多久")["answer"])
            self.assertNotIn("pending", self.db.load("alice", "s"))
            r = self.ask("10090申请退款，另外怎么开发票，能以旧换新吗")
            self.assertIn("以旧换新", r["answer"])
            self.assertNotIn("pending", self.db.load("alice", "s"))
        self.assertFalse(self.db.refunds())

    def test_model_rejection_invalidates_quote_without_authorizing_a_write(self):
        self.ask("申请退款10090")
        self.svc.model = Mock()
        self.svc.model.classify.return_value = understanding(
            intent="faq", topics=["发票"], excluded=["退款"], reference="最近一笔")
        self.ask("算了还是留着吧，怎么开票")
        self.assertNotIn("pending", self.db.load("alice", "s"))
        self.assertFalse(self.db.refunds())

    def test_fixed_flow_preserves_evidence_during_outage_without_retry(self):
        with patch("harness.business.get_logistics", side_effect=TimeoutError) as query:
            r = self.ask("10088物流、实付多少、发票怎么开")
        query.assert_called_once()
        self.assertEqual(r["outcome"], "handoff")
        self.assertIn("5999", r["answer"])
        self.assertIn("开票", r["answer"])
        self.assertNotIn("上海", r["answer"])
        coverage = next(e for e in r["inference"] if e["stage"] == "coverage")
        self.assertEqual(coverage["answered"], 2)

    def test_supplemental_policy_never_promises_a_date(self):
        r = self.ask("10088明天能到吗？")
        self.assertIn("48 小时", r["answer"])
        self.assertIn("无法确认", r["answer"])
        self.assertEqual(r["outcome"], "clarify")

    def test_product_change_and_ticket_query(self):
        for auto in (False, True):
            self.svc.autonomous = auto
            self.ask("查订单10090")
            self.assertNotIn("12 个月", self.ask("键盘保修多久")["answer"])
            ticket = self.ask("转人工")["ticket"]
            r = self.ask("我的工单和发票怎么开")
            self.assertIn(ticket, r["answer"])
            self.assertIn("开票", r["answer"])

    def test_ticket_topic_followup_replay_and_close(self):
        a = self.ask("转人工，物流没更新")
        b = self.ask("转人工，快递还没到，电话138 0000 0000", request_id="b")
        self.assertEqual(b, self.ask("转人工，快递还没到，电话138 0000 0000", request_id="b"))
        self.assertEqual(a["ticket"], b["ticket"])
        self.assertIn("追加", b["answer"])
        row, = self.db.tickets()
        self.assertEqual(row["summary"]["topic"], "物流")
        self.assertEqual([m["turn_id"] for m in row["messages"]], [a["id"], b["id"]])
        self.assertNotIn("138 0000", json.dumps(row, ensure_ascii=False))
        self.assertEqual(len(self.db.rows("SELECT * FROM notifications")), 1)
        self.svc.tools.resolve(a["ticket"], "close")
        self.assertNotEqual(self.ask("转人工，物流没更新")["ticket"], a["ticket"])

    def test_unrelated_tickets_and_order_isolation(self):
        questions = ["转人工，键盘少了键帽", "转人工，耳机左边没有声音",
                     "转人工，10088物流没更新", "转人工，10090物流没更新"]
        refs = [self.ask(q)["ticket"] for q in questions]
        refs.append(self.ask(questions[0], "other")["ticket"])
        refs.append(self.svc.chat("bob", "s", questions[0])["ticket"])
        self.assertEqual(len(set(refs)), 6)
        self.assertEqual({r["order_id"] for r in self.db.tickets()}, {"", "10088", "10090"})

    def test_distinct_products_and_unknown_subjects_stay_separate(self):
        questions = ["转人工，键盘保修", "转人工，耳机保修", "转人工，能分期吗", "转人工，能赠礼吗"]
        self.assertEqual(len({self.ask(q)["ticket"] for q in questions}), len(questions))

    def test_messages_and_checkpoint_commit_together(self):
        first = self.ask("转人工，发票不对")
        def stop(label):
            if label == "提交人工工单":
                raise ConnectionError
        with self.assertRaises(ConnectionError):
            self.ask("转人工，发票还没收到", progress=stop, request_id="more")
        r = self.ask("转人工，发票还没收到", request_id="more")
        self.assertEqual(first["ticket"], r["ticket"])
        self.assertEqual(len(self.db.tickets()[0]["messages"]), 2)
        self.ask("申请退款10089")
        self.ask("申请退款10089", "other")
        reviews = [r for r in self.db.tickets() if r["reason"] == "大额退款审核"]
        self.assertEqual(len(reviews), 1)
        self.assertEqual(reviews[0]["messages"], [])
