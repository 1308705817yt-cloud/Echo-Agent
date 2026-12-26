"""混合检索和在线实验诊断的离线回归，测试资料只在临时目录中使用。"""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from experiments.answer_cases import Task
from experiments.answer_stages import diagnose, fingerprint, stage_summary
from experiments.answer_trial import run
from harness.privacy import evidence_key
from harness.knowledge import Knowledge
from harness.model import DeepSeek
from tests.test_dialogue import step


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "说明.md").write_text("# 开放日\n凭邀请函进场，登记后在门口领取铭牌。\n"
                                          "# 参会须知\n凭邀请函到服务台登记。\n"
                                          "# 参会路线\n沿连廊前往大楼大厅。\n", encoding="utf8")

    def test_sparse_body_phrase_and_bounds(self):
        kb = Knowledge(self.root)
        self.assertTrue(kb.search("铭牌")[0]["source"].endswith("开放日"))
        self.assertEqual(len(kb.search("邀请函", limit=1)), 1)
        self.assertEqual(kb.search("铭牌遗失补办凭证"), [])
        self.assertEqual(kb.search("预约期限"), [])
        self.assertEqual(kb.search("参会路线")[0]["source"], "说明 · 参会路线")

    def test_weak_vector_does_not_veto_exact_phrase_or_relax_scope(self):
        def embed(text):
            return [0., 0.]
        embed.calibrated = True
        self.assertTrue(Knowledge(self.root, embed=embed).search("铭牌"))
        self.assertFalse(Knowledge(embed=embed).search("纸质发票"))
        self.assertFalse(Knowledge().search("蓝牙耳机降噪"))


class StageTests(unittest.TestCase):
    def collect(self):
        client = Mock()
        client.chat.completions.create.side_effect = [
            step(need="寄回费用", search=["退货运费"]),
            step(text="个人原因退货时，运费由买家承担。", sources=[0])]
        row = run(Task("local", "csds", ("我不想要了，寄回去要自己付运费吗",), ""),
                  "agent", DeepSeek(client))
        return row

    def test_no_text_or_private_values_and_consistent_keys(self):
        row = self.collect()
        stage, = row["stages"]
        serialized = json.dumps(stage, ensure_ascii=False)
        for secret in ("退货运费", "个人原因", "寄回费用", "我不想要了", "alice"):
            self.assertNotIn(secret, serialized)
        key = evidence_key(Knowledge().search("退货运费")[0])
        self.assertEqual(stage["searches"][0]["hits"][0], key)
        self.assertEqual(stage["views"][0]["keys"], [])
        self.assertEqual([v["purpose"] for v in stage["views"]], ["decide", "decide"])
        self.assertIn(key, stage["views"][-1]["keys"])
        self.assertEqual(stage["final"]["cited"], [key])
        self.assertTrue({"checks", "drafts", "goals"}.isdisjoint(stage))
        self.assertEqual(evidence_key(dict(topic="物流", text="机密单号")), "record:物流")
        totals = stage_summary([row])
        self.assertEqual(totals["counts"]["direct_answers"], 1)
        self.assertEqual(totals["counts"]["with_need"], 1)
        self.assertNotIn("semantic_review", totals["model_costs"])
        self.assertEqual(sum(c["tokens"] for c in totals["model_costs"].values()), row["usage"]["tokens"])

    def test_attribution_requires_independent_marks_and_tracks_first_loss(self):
        base = self.collect()
        stage = base["stages"][0]
        key, = stage["final"]["cited"]
        mark = dict(case="a", turn=0, goal=0, digest=fingerprint(base), required=[key], complete=False)
        self.assertEqual(diagnose({"a": base}, [mark]), {"incomplete_after_answer": 1})
        stage["final"] = None
        self.assertEqual(diagnose({"a": base}, [dict(mark, digest=fingerprint(base))]), {"no_answer": 1})
        # 兼容历史缓存的草稿和放行记录。
        del stage["final"]
        stage["drafts"] = [dict(goal=0, cited=[key])]
        stage["checks"] = [dict(goal=0, accepted=True, used=[key])]
        for code in ("no_search", "not_retrieved", "not_visible", "no_draft", "not_cited",
                     "withheld", "incomplete_after_accept", "complete", "degraded"):
            row = deepcopy(base)
            stage = row["stages"][0]
            if code == "no_search":
                stage["searches"] = []
            if code == "not_retrieved":
                stage["searches"][0]["hits"] = []
            if code == "not_visible":
                stage["views"][-1]["keys"] = []
            if code == "no_draft":
                stage["drafts"] = []
            if code == "not_cited":
                stage["drafts"][0]["cited"] = []
            if code == "withheld":
                stage["checks"][0]["accepted"] = False
            if code == "degraded":
                stage["degraded"] = True
            mark = dict(case="a", turn=0, goal=0, digest=fingerprint(row), required=[key], complete=code == "complete")
            self.assertEqual(diagnose({"a": row}, [mark]), {code: 1})
            with self.assertRaises(ValueError):
                diagnose({"a": row}, [mark, mark])
            with self.assertRaises(ValueError):
                diagnose({"a": row}, [dict(mark, digest="wrong")])
