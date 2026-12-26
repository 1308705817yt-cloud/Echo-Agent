import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from experiments import online_audit, online_metrics, online_replay, online_validation
from harness.knowledge import Knowledge
from harness.state import Understanding


def classifier():
    model = Mock(unavailable=False)
    model.classify.return_value = Understanding(
        intent="faq", topics=["发票"], excluded=[], confidence=.99,
        emotion="normal", urgent=False, reference="不涉及")
    call = SimpleNamespace(function=SimpleNamespace(
        name="next_read", arguments='{"action_id":"a0"}'))
    model.ask.return_value = SimpleNamespace(tool_calls=[call])
    return model


class OnlineValidationTests(unittest.TestCase):
    def test_no_labels_answers_or_identifiers_in_replay(self):
        row = dict(Session_id="secret", Dialogue=[
            dict(speaker="Q", utterance="发 票 怎么开 1234567890"),
            dict(speaker="Q", utterance="https://example.com/secret"),
            dict(speaker="A", utterance="答案保密")],
            QA=[dict(intent="配送周期", QueSumm="标签保密")])
        (chunks, gold), = online_validation.prepare([row])
        self.assertEqual(gold, {"配送时效"})
        self.assertEqual(chunks, ["发票怎么开[标识]"])
        model = classifier()
        with tempfile.TemporaryDirectory() as tmp:
            result = online_validation.collect([chunks], Path(tmp), model, 1)
            self.assertEqual(result, online_validation.collect([chunks], Path(tmp), model, 1))
            model.classify.assert_called_once()
            stored = (Path(tmp) / "0.json").read_text(encoding="utf8")
            for text in ("发票怎么开", "123456", "答案保密", "标签保密", "配送时效", "secret"):
                self.assertNotIn(text, stored)
            self.assertEqual(result[0], json.loads(stored))

    def test_shared_classification_and_read_only_repair(self):
        model = classifier()
        item = online_replay.predict("发票怎么开，退货运费谁承担", model, Knowledge())
        model.classify.assert_called_once()
        model.ask.assert_called_once()
        self.assertEqual(item["model"], ["发票"])
        self.assertEqual(set(item["harness"]), {"发票", "退货运费"})
        for arm in ("ordered", "autonomous"):
            self.assertEqual(item[arm]["supported"], item["harness"])
            self.assertEqual(item[arm]["searches"], 2)
        self.assertNotIn("发票怎么开", str(model.ask.call_args))

    def test_no_business_execution(self):
        model = classifier()
        model.classify.return_value = model.classify.return_value.model_copy(
            update={"intent": "refund", "topics": ()})
        with patch("harness.business.Tools.call", side_effect=AssertionError):
            result = online_replay.predict("申请退款", model, Knowledge())
        self.assertFalse(result["autonomous"]["supported"])
        self.assertEqual(result["ordered"]["searches"], 0)

    def test_failures_are_not_dropped_and_sessions_are_deduplicated(self):
        model = classifier()
        kb = Knowledge()
        ok = online_replay.predict("发票怎么开", model, kb)
        model.classify.side_effect = RuntimeError("绝不写入这个错误明细")
        failed = online_replay.predict("发票怎么开", model, kb)
        summary = online_metrics.summarize([{"发票", "退款"}, {"发票"}, {"退货运费"}],
                                           [[ok, ok], [failed], []])
        self.assertEqual(summary["routing"]["model"]["topic_recall"]["total"], 4)
        self.assertEqual(summary["routing"]["model"]["topic_recall"]["hits"], 1)
        self.assertEqual(summary["evidence"]["ordered"]["topic_recall"]["total"], 3)
        self.assertEqual(summary["empty_sessions"], 1)
        self.assertEqual(summary["errors"], {"RuntimeError": 1})
        self.assertNotIn("绝不写入", str(summary))

    def test_default_never_calls_live_or_reads_test(self):
        row = dict(Dialogue=[dict(speaker="Q", utterance="开票")], QA=[dict(intent="电子发票")])
        with patch("sys.argv", ["online_validation"]), patch.object(
                online_validation.csds, "verified", return_value=[row]) as read, patch.object(
                    online_validation, "DeepSeek", side_effect=AssertionError):
            online_validation.main()
        read.assert_called_once_with(online_validation.csds.ROOT, "val")

    def test_audit_skips_topics_recovered_elsewhere_in_the_session(self):
        samples = [(["第一段", "第二段"], {"运费", "发票"})]
        results = [[dict(model=["发票", "运费"], harness=[]), dict(model=[], harness=["发票"])]]
        (text, topics, _), = online_audit.select(samples, results)
        self.assertEqual((text, topics), ("第一段", {"运费"}))
        model = classifier()
        model.classify.return_value = model.classify.return_value.model_copy(
            update={"reference": "本句指定"})
        before, after, reason, _ = online_audit.audit("这笔怎么开发票", model)
        self.assertEqual(before, ["发票"])
        self.assertEqual(after, before)
        self.assertNotEqual(reason, "unresolved_reference")
        model.classify.assert_called_once()

    def test_paired_recall_keeps_gains_and_losses(self):
        stats = online_metrics.paired([{"发票", "运费"}, {"退款"}], [{"运费"}, {"退款"}],
                                      [{"运费", "发票"}, set()])
        self.assertEqual((stats["gained"], stats["lost"], stats["recall_delta"]), (1, 1, 0))
