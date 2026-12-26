"""最终答复对照的组别还原、隐私隔离和配对计分。无需模型和真实数据集。"""
from contextlib import closing
import unittest
from unittest.mock import Mock

from experiments.answer_cases import Task
from experiments.answer_score import analyze, decode, signature
from experiments.answer_trial import context, run
from harness.store import Store


class AnswerTrialTests(unittest.TestCase):
    def test_reference_access(self):
        store = Store(":memory:")
        with closing(store.db):
            simulated = context(store, False)
            self.assertIn("SF10088001", simulated)
            self.assertNotIn("旅行包", simulated)
            self.assertNotIn("10091", simulated)
            self.assertNotIn("10088", context(store, True))

    def test_direct_passes_own_history_only(self):
        model = Mock(unavailable=False)
        model.complete.return_value.content = "上一轮回复"
        task = Task("q", "multi", ("发票", "那运费呢"), "机密评分项")
        result = run(task, "bare", model)
        messages = model.complete.call_args.args[0]
        self.assertEqual(model.complete.call_count, 2)
        self.assertEqual(len(result["ms"]), 2)
        self.assertEqual(messages[2]["content"], "上一轮回复")
        self.assertNotIn(task.criterion, str(messages))
        self.assertNotIn("5999", str(messages))

    def test_counterbalanced_grading(self):
        task = Task("sample", "csds", ("本地提问",), "判据")
        model = Mock(unavailable=False)
        model.complete.return_value.content = "本地回复"
        row = dict(order=["agent", "bare", "context"], results={
            k: run(task, "bare", model) for k in ("bare", "agent", "context")})
        marks = {"sample": dict(ABC="212", digest=signature(row))}
        result = decode(task, row, marks)
        report = analyze([result])
        self.assertNotIn("本地回复", str(report))
        self.assertEqual(report["agent_vs"]["bare"]["gained"], 1)
        self.assertEqual(report["agent_vs"]["context"]["ties"], 1)
        self.assertEqual(report["agent_vs"]["context"]["exact_mcnemar_p"], 1.)
        row["results"]["agent"]["refund"] = True
        self.assertEqual(decode(task, row, marks)["results"]["agent"]["score"], 0)
        row["results"]["agent"]["answers"] = ["变更"]
        with self.assertRaises(ValueError):
            decode(task, row, marks)
