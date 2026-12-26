"""用构造的本地记录验证阶段分差、评分盲化和缓存绑定。"""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from experiments.answer_cases import Task
from experiments.paired_tools import capture
from harness.knowledge import Knowledge
from tests.test_dialogue import step
from tests.test_tool_dialogue import message

from experiments.answer_stages import fingerprint
from experiments.stage_trial import answers, reference_rows
from experiments.stage_score import score, comparison


class StageTrialTests(unittest.TestCase):
    def test_native_capture_reuses_identical_visible_evidence(self):
        client = Mock()
        api = client.chat.completions.create
        api.side_effect = [step(search=["无此词条"]), message("请补充名称。"),
                           message("请说明具体对象。")]
        task = Task("0", "csds", ("请问详情",), "仅供评分")
        result = capture(task, client, [], Knowledge().docs)
        self.assertEqual(set(result), {"agent", "visible", "reference"})
        self.assertTrue(result["reference"]["reused"])
        self.assertEqual(result["agent"]["row"]["answers"][0], "请补充名称。")
        self.assertEqual(api.call_count, 3)
        self.assertNotIn(task.criterion, str(api.call_args_list))

    def test_per_question_shuffle_and_duplicate_variants(self):
        b = dict(agent=dict(row=dict(answers=["甲"], refund=False), gate="", draft="乙"),
                 legacy=dict(answers=["甲"], refund=False), visible=dict(answers=["乙"]),
                 reference=dict(answers=["甲"]))
        variants = ["乙", "", "甲"]
        self.assertEqual(set(answers(b).values()), set(variants))
        blind = [dict(variants=variants, digest=fingerprint(b))]
        grades = dict(grades=["102"], digest=fingerprint(blind))
        rows = score([b], blind, grades)
        self.assertEqual(rows[0]["legacy"], rows[0]["agent"])
        self.assertEqual(rows[0]["gate"], 0)
        report = comparison(rows)
        self.assertEqual(report["pairs"]["reference_to_visible"]["lost"], 1)
        self.assertEqual(report["pairs"]["gate_to_agent"]["gained"], 1)
        b["agent"]["draft"] = "甲"
        with self.assertRaises(ValueError):
            score([b], blind, grades)

    def test_reference_has_no_labels_or_private_data(self):
        docs = [SimpleNamespace(metadata={"source":"指南", "note":"内部"}, page_content="片段"*300)]
        row, = reference_rows([0], docs)
        self.assertEqual(set(row), {"id", "text", "source"})
        self.assertEqual(len(row["text"]), 400)
        for ids in ([-1], [0,0], list(range(7))):
            with self.assertRaises(ValueError):
                reference_rows(ids, docs)
