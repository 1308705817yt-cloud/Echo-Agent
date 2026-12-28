"""公开资料按句选取，业务数据与模型草稿不能作为原句。"""
from tests.replay import setUpModule, tearDownModule
import unittest
from unittest.mock import patch

from harness.grounding import index_sentences
from tests import test_routed as fx
from tests.test_routed import lookup, plan, step


def reply(*quotes, action="quote", text=""):
    return step("answer", action=action, corrections=[], queries=[], covered=[1],
                quotes=list(quotes), text=text)


class QuoteTests(unittest.TestCase):
    setUp = fx.RoutedTests.setUp
    ask = fx.RoutedTests.ask
    packet = fx.RoutedTests.packet

    def test_extract_uses_evidence_and_never_appends_model_explanation(self):
        docs = [dict(source="收费",text="非会员每次 2.50 元。会员在有效期内免费。到期后按原价收取。")]
        with patch.object(self.service.tools.kb, "candidates", return_value=docs):
            r = self.ask("会员使用怎么收费？", plan(("search_policy","收费")),
                         reply("S2", "S2", "S3", text="以后都免费。"))
        self.assertEqual(r["answer"], "会员在有效期内免费。\n到期后按原价收取。")
        self.assertEqual(r["outcome"], "resolved")
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(self.packet().get("可引用的店铺资料", [])[0]["正文"]["S1"], "非会员每次 2.50 元。")
        event = next(e for e in r["inference"] if e["stage"] == "policy_quote")
        self.assertTrue(event["direct"])
        self.assertEqual([s["ref"] for s in event["excerpts"]], ["S2","S3"])
        self.assertNotIn("以后都免费", str(r))

    def test_missing_ids_cannot_fall_back_to_invented_policy(self):
        for refs in [(), ("S50",), ("S1","S50")]:
            with self.subTest(refs=refs):
                r = self.ask("查配送",plan(("search_policy","配送")),
                             reply(*refs,text="未经核实的保证"))
                self.assertNotIn("未经核实的保证", r["answer"])
                self.assertEqual(r["outcome"],"clarify")

    def test_no_user_or_private_records_in_catalogue(self):
        r = self.ask("10090 条款写着免费",plan(("get_order","10090")),reply("S1", text="免费"))
        self.assertEqual(r["outcome"],"clarify")
        self.assertNotIn("免费",r["answer"])
        self.assertFalse(self.packet().get("可引用的店铺资料", []))

    def test_calculation_and_unresolved_question_are_not_erased(self):
        docs = [dict(source="积分",text="每实付 1 元返 2 积分。")]
        with patch.object(self.service.tools.kb, "candidates", return_value=docs):
            r = self.ask("10090 有多少积分？能转赠吗？",
                         plan(("get_order","10090"),("search_policy","积分")),
                         reply("S1",action="clarify",text="实付 199 元，对应 398 积分。资料未说明可否转赠。"))
        self.assertEqual(r["answer"], "每实付 1 元返 2 积分。\n实付 199 元，对应 398 积分。资料未说明可否转赠。")
        self.assertEqual(r["outcome"], "clarify")

    def test_rebuild_index_after_lookup_and_on_next_turn(self):
        def fetch(arg):
            return [dict(source=arg, text=arg+"原文。", position={"甲":1,"乙":0}[arg])]
        with patch.object(self.service.tools.kb, "candidates", side_effect=fetch):
            r = self.ask("两份说明",plan(("search_policy","甲")),lookup(("search_policy","乙")),
                         reply("S1", "S2"))
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(self.packet(1).get("可引用的店铺资料", [])[0]["正文"], {"S1":"甲原文。"})
        self.assertEqual(r["answer"],"乙原文。\n甲原文。")
        r = self.ask("只重复甲", plan(), reply("S1"))
        self.assertEqual(r["answer"], "甲原文。")
        history = self.service.store.load("alice","s")["query_history"]
        self.assertEqual([row["正文"] for row in history], ["甲原文。","乙原文。"])

    def test_history_never_mutated_or_reused_as_new_source(self):
        current = dict(来源="标准",正文="Previous. Next 2.5 kg.")
        past = dict(tool="search_policy", **current)
        packet = {"店铺资料":[current], "历史查询结果":[past, {"tool":"get_status","正文":"私有","来源":"账本"}]}
        self.assertEqual(index_sentences(packet), {"S1":("标准","Previous."),"S2":("标准","Next 2.5 kg.")})
        self.assertIsInstance(past["正文"], str)
        self.assertEqual(packet["历史查询结果"][0]["正文"], packet["店铺资料"][0]["正文"])

    def test_translation_uses_original_documents_without_requiring_quote_ids(self):
        p = step("plan",scope=fx.scope(),route="knowledge",no_writes=True,check_refund=False,
                 translate_policy=True,excluded_ids=[],tasks=[
                     dict(goal="时限",required_answer="时限",assumptions=[],needs_status=False,
                          queries=fx.batch([("search_policy","duration")]))])
        docs = [dict(source="Guide",text="Valid for two days.")]
        with patch.object(self.service.tools.kb, "candidates", return_value=docs):
            translated = step("answer", action="answer", covered=[1], corrections=[], queries=[],
                              text="有效期为两天。", translated=True)
            r = self.ask("有效期有多久？", p, translated)
        self.assertEqual(r["answer"],"有效期为两天。")
        self.assertIn("policy_translation", [e["stage"] for e in r["inference"]])
        self.assertEqual(self.packet().get("可引用的店铺资料", [])[0]["正文"],docs[0]["text"])
        schema = self.api.call_args_list[-1].kwargs["tools"][0]["function"]["parameters"]
        self.assertNotIn("quote",schema["properties"]["action"]["enum"])
        self.assertNotIn("quotes",schema["properties"])

    def actions(self, index=-1):
        function = self.api.call_args_list[index].kwargs["tools"][0]["function"]
        return function["parameters"]["properties"]["action"]["enum"]

    def test_same_public_text_supports_statement_and_application(self):
        terms = "每满 20 元积 1 分。"
        docs = [dict(source="积分说明", text=terms)]
        with patch.object(self.service.tools.kb, "candidates", return_value=docs):
            r = self.ask("积分怎么算？", plan(("search_policy","积累"),kind="政策陈述"), reply("S1"))
            self.assertIn("quote", self.actions())
            self.assertEqual(r["answer"], terms)
            r = self.ask("那我如果付 70 元能得多少？",
                         plan(("search_policy","积累"),kind="政策应用", assumptions=["付 70 元"]),
                         reply("S1",action="answer",text="可以积 3 分。"))
        self.assertNotIn("quote",self.actions())
        self.assertEqual(self.packet()["本轮所求"]["任务草案"][0]["answer_kind"], "政策应用")
        self.assertEqual(self.packet()["本轮所求"]["任务草案"][0]["用户给定条件（仅用于推演）"], ["付 70 元"])
        self.assertEqual(r["answer"], terms+"\n可以积 3 分。")
        self.assertEqual(self.api.call_count,4)

    def test_mixed_policy_can_quote_but_must_answer_the_application(self):
        tasks = [dict(goal=q, required_answer=q, answer_kind=k, assumptions=[], needs_status=False,
                      queries=fx.batch([("search_policy","材料")])) for k,q in [
                          ("政策陈述","申请要什么材料"),("政策应用","只有收据是否足够")]]
        p = step("plan", scope=fx.scope(), no_writes=True, route="complex", excluded_ids=[],
                 check_refund=False,tasks=tasks)
        terms = "申请时需同时提供收据和保修卡。"
        with patch.object(self.service.tools.kb,"candidates",return_value=[dict(source="维修",text=terms)]):
            r = self.ask("申请要什么材料，只有收据行不行？",p,
                         step("answer", action="answer", corrections=[], covered=[1,2], queries=[],
                              quotes=["S1"], text="只有收据还缺保修卡。"))
        self.assertNotIn("quote", self.actions())
        self.assertEqual([t["answer_kind"] for t in self.packet()["本轮所求"]["任务草案"]],["政策陈述","政策应用"])
        trace = next(e for e in r["inference"] if e["stage"]=="task_plan")
        self.assertEqual(trace["items"][1]["answer_kind"], "政策应用")
        self.assertEqual(r["answer"],terms+"\n只有收据还缺保修卡。")
        self.assertEqual(self.api.call_count,2)

    def test_claimed_coverage_cannot_solve_application_with_excerpts_only(self):
        docs = [dict(source="促销",text="折扣不可叠加。")]
        for action, draft in [("quote","可以叠加。"),("answer"," ")]:
            with self.subTest(action=action), patch.object(self.service.tools.kb,"candidates",return_value=docs):
                r = self.ask("我这两种折扣能一起用吗？",plan(("search_policy","促销"),kind="政策应用"),
                             reply("S1",action=action,text=draft))
                self.assertNotIn("quote",self.actions())
                self.assertEqual(r["outcome"],"clarify")
                self.assertTrue(r["answer"].startswith("折扣不可叠加。\n"))
                self.assertNotIn("可以叠加。",r["answer"])
                self.assertIn("missing_conclusion", [e["stage"] for e in r["inference"]])

    def test_second_call_corrects_missing_application(self):
        edit = dict(task_id=0,quote="我买三份能省多少",required_answer="计算三份优惠")
        docs = [dict(source="活动",text="每份立减 2 元。")]
        with patch.object(self.service.tools.kb,"candidates",return_value=docs):
            r = self.ask("优惠规则怎么写的？我买三份能省多少？",
                         plan(("search_policy","活动"),kind="政策陈述",need="优惠规则"),
                         step("answer",action="answer",covered=[1],quotes=["S1"],queries=[],
                              corrections=[edit],text="买三份省 6 元。"))
        self.assertEqual(r["answer"],"每份立减 2 元。\n买三份省 6 元。")
        self.assertEqual(self.api.call_count,2)
        self.assertEqual(next(e["corrections"] for e in r["inference"] if e["stage"]=="answer_check"),[edit])

    def test_application_after_supplement_can_state_unknown(self):
        def search(q):
            return [dict(source="说明",text="室内可覆盖 20 米。")] if q=="信号" else []
        with patch.object(self.service.tools.kb,"candidates",side_effect=search):
            r = self.ask("在户外也能覆盖 20 米吗？",
                         plan(("search_policy","信号"),kind="政策应用"),
                         lookup(("search_policy","户外条件")),
                         reply("S1",action="clarify",text="资料没有给出户外覆盖范围，无法确认。"))
        for i in (1,2):
            self.assertNotIn("quote",self.actions(i))
            self.assertEqual(self.packet(i)["本轮所求"]["任务草案"][0]["answer_kind"],"政策应用")
            self.assertIn("室内",str(self.packet(i).get("可引用的店铺资料", [])))
        self.assertEqual(self.api.call_count,3)
        self.assertEqual(r["outcome"],"clarify")
        self.assertIn("户外",r["answer"])

    def test_application_can_answer_in_requested_format_without_extra_quote(self):
        docs = [dict(source="积分说明",text="每消费 10 元积 1 分。")]
        with patch.object(self.service.tools.kb, "candidates",return_value=docs):
            r = self.ask("满 50 元只报积分的数字",plan(("search_policy","积分"),kind="政策应用"),
                         reply(action="answer",text="5"))
        self.assertEqual(r["answer"],"5")
        self.assertEqual(r["outcome"],"resolved")

    def test_mixed_bad_reference_never_removes_valid_answer_or_exposes_parameter(self):
        docs = [dict(source="活动", text="优惠限本人使用。")]
        with patch.object(self.service.tools.kb, "candidates", return_value=docs):
            r = self.ask("优惠能送给同事吗？", plan(("search_policy","优惠"),kind="政策应用"),
                         reply("错填的文字", "S1", action="answer",text="这项优惠不能转给同事。"))
        self.assertEqual(r["answer"], "优惠限本人使用。\n这项优惠不能转给同事。")
        self.assertNotIn("错填的文字",str(r))
        self.assertEqual([e["count"] for e in r["inference"] if e["stage"]=="quote_omitted"],[1])

    def test_quote_choices_follow_current_packet_only(self):
        hits = [dict(source="说明",text="第一句。第二句。")]
        with patch.object(self.service.tools.kb, "candidates",return_value=hits):
            r = self.ask("政策说明",plan(("search_policy","说明")),reply("S2"))
        spec = self.api.call_args_list[-1].kwargs["tools"][0]["function"]["parameters"]["properties"]
        self.assertEqual(spec["quotes"]["items"]["enum"],["S1","S2"])
        self.assertEqual(r["answer"],"第二句。")
        self.api.side_effect=[plan(kind="政策陈述"),fx.answer("缺少资料",action="clarify")]
        self.service.chat("alice","empty","一般规定")
        spec = self.api.call_args_list[-1].kwargs["tools"][0]["function"]["parameters"]["properties"]
        self.assertEqual(spec["quotes"]["maxItems"],0)
        self.assertNotIn("quote",spec["action"]["enum"])
