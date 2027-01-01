"""Paired evaluation harness tests use fake model responses and isolated simulation."""
import json
from unittest import TestCase
from unittest.mock import Mock

from experiments.paired_eval import run_arm, grade, PROTOCOL
from harness.knowledge import Knowledge
from harness.model import DeepSeek
from tests.model_stub import plan, answer, direct, scope


class PairedTests(TestCase):
    def test_same_readonly_case_uses_separate_evidence_paths(self):
        kb=Knowledge()
        case=dict(id="synthetic-case",anchor_order="00001",history=[],
                  question="只给我00001的状态",
                  facts=["SECRET_GOLD_ONLY"],tools=["get_order"])
        a,b=Mock(),Mock()
        a.chat.completions.create.side_effect=[
            plan(("get_order","00001"),output=scope("rows",["状态"])),
            answer("故意添加建议")]
        b.chat.completions.create.side_effect=[direct("已核实状态")]
        agent=run_arm(case,"agent",DeepSeek(a),kb)
        full=run_arm(case,"direct",DeepSeek(b),kb)
        self.assertFalse(agent["failed"])
        self.assertTrue(agent["no_business_writes"])
        self.assertNotIn("建议",agent["answer"])
        self.assertEqual(agent["usage"]["requests"],2)
        self.assertEqual(full["usage"]["requests"],1)
        messages=b.chat.completions.create.call_args.kwargs["messages"]
        payload=json.loads(messages[1]["content"])
        self.assertEqual(len(payload["店铺资料"]),len(kb.docs))
        self.assertTrue(full["no_business_writes"])
        self.assertNotIn("SECRET_GOLD_ONLY",str(a.chat.completions.create.call_args_list))
        self.assertNotIn("SECRET_GOLD_ONLY",str(messages))
        report={"protocol":PROTOCOL,"rows":[dict(id=case["id"],candidate="A",arm="agent",**agent),
                   dict(id=case["id"],candidate="B",arm="direct",**full)]}
        reviews=[dict(id=case["id"],candidate="A",complete=True,unsupported_promise=False,state_correct=True),
                 dict(id=case["id"],candidate="B",complete=False,unsupported_promise=False,state_correct=True)]
        stats=grade(report,reviews)
        self.assertEqual(stats["agent"]["all_correct"],1)
        self.assertEqual(stats["direct"]["all_correct"],0)
        self.assertEqual(stats["paired"]["agent_only"],1)
        with self.assertRaises(ValueError):grade(report,reviews[:1])
