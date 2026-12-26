"""以临时公开资料和模拟模型响应验证在线动作协议。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from experiments.answer_stages import capture_stages, stage_summary
from harness.knowledge import Knowledge
from harness.model import DeepSeek
from harness.service import Service
from harness.store import Store
from tests.test_dialogue import step


def message(text, *calls):
    tools = [c.choices[0].message.tool_calls[0] for c in calls]
    return NS(choices=[NS(message=NS(content=text, tool_calls=tools or None))],
              usage=NS(prompt_tokens=100, completion_tokens=40))


class ToolDialogueTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        (folder / "说明.md").write_text("# 观测预约\n凭蓝色卡片入场。\n# 画架借用\n每人限借两件。\n"
                                      "# 潮汐简报\n每隔17天发布。\n", encoding="utf8")
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        client = Mock()
        self.api = client.chat.completions.create
        self.svc = Service(self.db, DeepSeek(client), autonomous=True, learn=False, kb=Knowledge(folder))

    def chat(self, *steps, question="观测预约后怎么进场", **options):
        self.api.side_effect = steps
        return self.svc.chat("alice", "local", question, **options)

    def stages(self, r):
        return capture_stages(r, self.db.trace(r["id"])["trace"])

    def packet(self, n):
        return json.loads(self.api.call_args_list[n].kwargs["messages"][1]["content"])

    def test_plain_text_is_final_without_a_second_model(self):
        answer = "请出示蓝色卡片。"
        r = self.chat(step(search=["观测预约"], need="入场凭据"), message(answer))
        self.assertEqual(r["answer"], answer)
        self.assertEqual(r["sources"], [])  # 不伪造没有明确声明的引用
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(r["route"], ["router", "lookup", "converse"])
        self.assertEqual(self.packet(0)["facts"], [])
        self.assertEqual(self.packet(1)["inquiries"][0]["need"], ["入场凭据"])
        self.assertNotIn("观测", json.dumps(self.stages(r), ensure_ascii=False))

    def test_parallel_queries_have_individual_results_and_ignore_preamble(self):
        r = self.chat(message("不应发布的前言", step(search=["失物招领"]), step(search=["观测预约"]),
                              step(read=["订单"])), step(answer="请凭蓝色卡片入场。", sources=[1]),
                      question="10088，另问观测预约凭证")
        self.assertNotIn("前言", r["answer"])
        self.assertEqual(self.packet(1)["search_results"],
                         [dict(status="empty", ids=[]), dict(status="matched", ids=[1])])
        stage = self.stages(r)
        self.assertTrue(stage["actions"][0]["has_preamble"])
        counts = stage_summary([dict(stages=[stage])])["counts"]
        self.assertEqual(counts["lookup_tools"], 3)
        self.assertEqual(r["sources"], ["说明 · 观测预约"])

    def test_conflict_resumes_without_side_effects_or_silent_discard(self):
        def stop(label):
            if label == "识别需求":
                raise ConnectionError
        with self.assertRaises(ConnectionError):
            self.chat(step(search=["观测预约"], text="旧答复"), progress=stop, request_id="conflict")
        r = self.chat(step(search=["观测预约"]), message("凭蓝色卡片入场。"), request_id="conflict")
        self.assertTrue(self.packet(1)["can_lookup"])
        self.assertNotIn("旧答复", str(self.packet(1)))
        self.assertEqual(r["answer"], "凭蓝色卡片入场。")
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual([a["parsed"] for a in self.stages(r)["actions"] if "parsed" in a],
                         ["conflict", "lookup", "text"])

    def test_no_write_or_read_from_mixed_service_request(self):
        r = self.chat(message("", step(service="human"), step(search=["画架"])),
                      message("您需要哪种器材？"))
        self.assertFalse(self.db.tickets() or self.db.refunds() or self.db.trace(r["id"])["trace"])
        self.assertEqual(r["answer"], "您需要哪种器材？")
        self.assertNotIn("request_service", str(self.api.call_args_list[1].kwargs["tools"]))

    def test_three_lookup_batches_resumable_with_retained_evidence(self):
        def stop(label):
            if label == "查询证据" and self.api.call_count == 2:
                raise ConnectionError
        question = "需要什么凭证，简报何时更新？"
        with self.assertRaises(ConnectionError):
            self.chat(step(search=["观测预约"], need="凭证"),
                      step(search=["更新频率"], need="简报间隔", keep=[0]),
                      progress=stop, request_id="keep", question=question)
        text = "带蓝色卡片，每隔17天发布。"
        r = self.chat(step(search=["潮汐简报"], need="简报间隔"),
                      step(answer=text, sources=[0, 1]), request_id="keep", question=question)
        self.assertEqual(r["answer"], text)
        self.assertEqual(r["sources"], ["说明 · 观测预约", "说明 · 潮汐简报"])
        self.assertEqual(self.packet(2)["kept"], [0])
        self.assertEqual(self.packet(2)["inquiries"][-1]["need"], ["简报间隔"])
        self.assertFalse(self.packet(3)["can_lookup"])
        self.assertEqual(self.packet(3)["searched"], ["观测预约", "更新频率", "潮汐简报"])
        self.assertEqual(self.chat(request_id="keep", question=question), r)
        self.assertEqual(self.api.call_count, 4)
        counts = stage_summary([dict(stages=[self.stages(r)])])["counts"]
        self.assertEqual((counts["lookup_batches"], counts["direct_answers"]), (3, 1))
        self.assertEqual(counts["with_audit"], 0)

    def test_retained_evidence_survives_reranking(self):
        def search(q, **kwargs):
            return [dict(source=q + str(i), text="说明") for i in range(3)]
        with patch.object(self.svc.tools.kb, "search", side_effect=search):
            r = self.chat(step(search=["甲"]), step(search=["乙", "丙", "丁"], keep=[2]),
                          step(answer="说明", sources=[0]))
        self.assertEqual(len(self.packet(2)["facts"]), 6)
        self.assertEqual(r["sources"], ["甲2"])
        self.assertIn("乙0", str(self.packet(2)["facts"]))

    def test_model_can_recover_from_error_or_choose_another_field(self):
        with patch.object(self.svc.tools.kb, "search", side_effect=[
                OSError(), [dict(source="新资料", text="凭蓝色卡片")]]):
            r = self.chat(step(search=["凭证"]), step(search=["凭证"]),
                          step(answer="凭蓝色卡片。", sources=[0]))
        self.assertEqual(self.packet(1)["search_results"][0]["status"], "error")
        self.assertEqual(r["sources"], ["新资料"])
        self.assertEqual(self.api.call_count, 3)

    def test_followup_only_once(self):
        reply = "请提供订单号，我可以帮您核对订单状态。"
        r = self.chat(step(answer=reply, missing=["订单号"]), question="我的订单情况呢")
        self.assertEqual(r["answer"], reply)
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(self.api.call_count, 1)
        self.assertEqual(self.packet(0)["access"]["read_records"]["accepted_inputs"], ["订单号"])
        self.assertFalse(self.packet(0)["access"]["search_knowledge"]["personal_records"])
        self.assertFalse(self.db.trace(r["id"])["trace"])

    def test_partial_results_keep_model_wording(self):
        answer = "每人限借两件。资料未说明押金，请向活动方确认。"
        r = self.chat(step(search=["画架借用"]), step(search=["押金"], keep=[0], need="押金"),
                      step(answer=answer, sources=[0], missing=["押金"]))
        self.assertEqual(r["answer"], answer)
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(self.stages(r)["final"]["gaps"], 1)
        self.assertEqual(self.api.call_count, 3)

    def test_search_uses_model_terms_without_offline_rewriting(self):
        with patch("harness.knowledge.expand_query", side_effect=AssertionError):
            r = self.chat(step(search=["观测预约"]), step(answer="请携带蓝色卡片。", sources=[0]))
        self.assertFalse(r["degraded"])
        self.assertEqual(r["sources"], ["说明 · 观测预约"])

    def test_candidates_do_not_change_automatic_evidence(self):
        query = "活动中心室外观测预约确认手续"
        kb = self.svc.tools.kb
        self.assertFalse(kb.search(query))
        self.assertEqual(kb.candidates(query)[0]["source"], "说明 · 观测预约")
        self.assertFalse(kb.candidates("车辆通行"))
