"""验证历史缓存评分绑定和统计方向。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.answer_ablation import analyze, grade, read, save
from experiments.answer_cases import Task


class AblationTests(unittest.TestCase):
    def test_blind_review_and_paired_direction(self):
        task = Task("0", "csds", ("原文",), "评分项")
        item = dict(answers=["仅保存在本地"], ms=[1], tools=0, degraded=0, planning=0, refund=False, tickets=0,
                    usage=dict(requests=1, measured=1, input_tokens=2, output_tokens=1, tokens=3))
        root = Path(self.enterContext(TemporaryDirectory()))
        order = ["agent", "facts", "full"]
        save(root / "0.json", dict(results=dict.fromkeys(order, item), order=order, reviewed=True))
        with patch("builtins.print"):
            grade(root, [task], True)
        marks = read(root / "ratings.json")
        marks["0"]["ABC"] = "021"
        save(root / "ratings.json", marks)
        report = analyze(grade(root, [task], False))
        self.assertEqual(report["facts_vs_agent"]["gained"], 1)
        self.assertEqual(report["facts_vs_full"]["gained"], 1)
        self.assertEqual(report["agent_vs_full"]["ties"], 1)
        self.assertNotIn("仅保存在本地", str(report))
        save(root / "0.json", dict(order=order))
        with self.assertRaises(ValueError):
            grade(root, [task], False)
