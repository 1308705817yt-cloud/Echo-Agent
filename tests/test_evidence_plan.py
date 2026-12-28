"""使用真实调度、内存订单和模拟模型验证取证，不调用外部 API。"""
from tests.replay import setUpModule, tearDownModule
import os
import unittest
from unittest.mock import patch

from tests import test_routed as fixtures
from tests.test_routed import SUPPORT, records, answer, batch, lookup, plan, scope, step


class EvidencePlanTests(unittest.TestCase):
    setUp = fixtures.RoutedTests.setUp
    ask = fixtures.RoutedTests.ask
    packet = fixtures.RoutedTests.packet

    def calls(self, result):
        return self.service.store.trace(result["id"])["trace"]

    def searches(self, result):
        return [c["arguments"]["question"] for c in self.calls(result) if c["tool"] == "search_policy"]

    def test_public_numbers_and_units_never_trigger_private_read(self):
        values = ["10090 价格表", "X10090 规格", "12345元 满减", "政策" * 90 + " 运费"]
        with patch.object(self.service.tools.kb, "candidates", return_value=[]):
            r = self.ask("10090 价格表", plan(*[("search_policy", v) for v in values]), answer("待核实"))
        self.assertEqual(self.searches(r), values)
        self.assertEqual(records(self.packet()), [])
        self.assertEqual(self.packet()[SUPPORT]["任务取证记录"][0]["查询执行情况（返回不等于充分）"], {"search_policy 无结果":4})

    def test_partial_sanitization_and_validation_feedback(self):
        with patch.object(self.service.tools.kb, "candidates", return_value=[]) as search:
            r = self.ask("了解运费", plan(("search_policy", "运费\n13812345678\t 首重"),
                         ("search_policy", "13812345678"), ("search_policy", "运费 首重"),
                         ("get_order", "10088"), ("unknown", "key")), answer("请补充"))
        search.assert_called_once_with("运费 首重")
        feedback = self.packet()[SUPPORT]["任务取证记录"][0]["查询处理说明"]
        self.assertEqual(feedback["已清理检索词"], 1)
        self.assertEqual(feedback["重复查询"], 1)
        self.assertEqual(feedback["缺少可检索的公开词"], 1)
        self.assertEqual(feedback["订单号未提供或已排除"], 1)
        self.assertNotIn("13812345678", str([r, self.packet(), self.calls(r)]))

    def test_product_dependencies_scoped_per_task(self):
        tasks = [dict(goal="核实商品", required_answer="核实资料", assumptions=[], needs_status=False,
                      queries=batch([("get_order", oid), ("search_policy", text)]))
                 for oid,text in [("10090","{商品} 保修"),("10088","10088 包装")]]
        p = step("plan",scope=scope(),no_writes=True,route="complex",excluded_ids=[],check_refund=False,tasks=tasks)
        with patch.object(self.service.tools.kb, "candidates", return_value=[]):
            r = self.ask("10090 保修和 10088 包装", p, answer("核实",covered=[1,2]))
        self.assertEqual(self.searches(r), ["蓝牙耳机 保修","iPhone 17 包装"])
        self.assertEqual(self.api.call_count, 2)

    def test_lookup_single_order_recovers_earlier_public_directions(self):
        def search(arg):
            return [dict(source="说明",text=arg+"资料")]
        with patch.object(self.service.tools.kb, "candidates", side_effect=search):
            r = self.ask("10090 能保修多久",plan(("search_policy","10090 保修")),
                         lookup(("get_order","10090")),answer("已核实"))
        self.assertEqual(self.searches(r), ["10090 保修","蓝牙耳机 保修"])
        self.assertEqual(len(self.packet().get("可引用的店铺资料", [])), 2)
        self.assertEqual(records(self.packet())[0]["订单号"], "10090")
        self.assertEqual(self.api.call_count, 3)

    def test_supplement_names_one_of_two_already_read_products(self):
        r = self.ask("10090 和 10088",plan(("get_order","10090"),("get_order","10088")),
                     lookup(("get_order","10088"),("search_policy","{商品} 保修")),answer("已核实"))
        self.assertEqual(self.searches(r), ["iPhone 17 保修"])
        self.assertEqual(self.packet()["补查处理说明"]["重复查询"], 1)

    def test_denied_product_does_not_borrow_other_product(self):
        r = self.ask("10090 和 10091",plan(("get_order","10090"),("get_order","10091")),
                     lookup(("get_order","10091"),("search_policy","{商品} 保修")),answer("待核实"))
        self.assertEqual(self.searches(r), ["保修"])
        self.assertIn("未核实商品", str(self.packet()["补查处理说明"]))
        self.assertNotIn("旅行包", str(self.packet()))

    def test_supplement_without_product_can_still_search_general_terms(self):
        r = self.ask("问下发票",plan(),lookup(("search_policy","{商品} 发票")),answer("已核实"))
        self.assertEqual(self.searches(r), ["发票"])
        self.assertIn("商品指代不明确", str(self.packet()))

    def test_repeated_headings_expand_once_after_explicit_reads(self):
        def search(arg):
            if arg == "办理手续":
                return [dict(source="目录 · 基本要求",text="办理前提")]
            return [dict(source="目录 · " + title,text=title) for title in ["办理手续", "材料"]]
        with patch.object(self.service.tools.kb, "candidates", side_effect=search):
            r = self.ask("申请细节",plan(("search_policy","申请入口"),("search_policy","资料格式")),
                         answer("已核实"))
        self.assertEqual(self.searches(r), ["申请入口","资料格式","办理手续"])
        self.assertIn("办理前提", str(self.packet()))
        self.assertEqual(self.api.call_count, 2)

    def test_preserve_last_read_for_supplement(self):
        hits = [dict(source="目录 · "+title, text=title) for title in ["操作","细则"]]
        with patch.dict(os.environ, {"HARNESS_MAX_TOOLS":"3"}), \
                patch.object(self.service.tools.kb, "candidates", return_value=hits):
            r = self.ask("申请细节", plan(("search_policy","入口"),("search_policy","资料")),
                         lookup(("search_policy","状态要求")), answer("已核实"))
        self.assertEqual(self.searches(r), ["入口", "资料", "状态要求"])

    def test_oversized_batch_keeps_valid_queries_and_reports_deferred(self):
        with patch.object(self.service.tools.kb, "candidates", return_value=[]):
            r = self.ask("查资料",plan(*[("search_policy","条目"+str(i)) for i in range(11)]),
                         answer("已核实"))
        self.assertEqual(len(self.searches(r)), 10)
        self.assertIn("查询额度已用完", str(r["inference"]))
        self.assertFalse(self.packet()["可补查"])

    def test_exhausted_supplement_reports_duplicates(self):
        r = self.ask("查规则",plan(("search_policy","条件")),lookup(("search_policy","条件")))
        self.assertEqual(self.searches(r), ["条件"])
        self.assertIn("重复查询", str(r["inference"]))
        self.assertIn("无新增可执行查询", str(r["inference"]))
        self.assertEqual(self.api.call_count, 2)

    def test_cross_task_order_dependency_and_resume(self):
        specs = [dict(goal="核实", required_answer="核实依据", assumptions=[], needs_status=False,
                      queries=batch([q])) for q in [("search_policy","{商品} 说明"),("get_order","10090")]]
        p = step("plan",scope=scope(),no_writes=True,route="complex",excluded_ids=[],check_refund=False,tasks=specs)
        attempts = []
        def stop(label):
            if label == "调度查询与补查":
                attempts.append(label)
                if len(attempts) == 2:
                    raise ConnectionError
        with self.assertRaises(ConnectionError):
            self.ask("查10090的说明",p,request_id="association",progress=stop)
        r = self.ask("查10090的说明",answer("已核实",covered=[1,2]),request_id="association")
        self.assertEqual([c["tool"] for c in self.calls(r)], ["get_order","search_policy"])
        self.assertEqual(self.searches(r), ["蓝牙耳机 说明"])
        self.assertEqual(self.api.call_count, 2)

    def test_specific_topic_beats_incidental_repeated_titles(self):
        def search(arg):
            if arg == "Warranty coverage":
                return [dict(source="Guide · Prerequisite",text="Check purchase date")]
            hits = [dict(source="Guide · Orders",text="Orders"),
                    dict(source="Guide · Product overview",text="Overview")]
            if "terms" in arg:
                hits.append(dict(source="Guide · Warranty coverage",text="Coverage"))
            return hits
        with patch.object(self.service.tools.kb, "candidates", side_effect=search):
            r = self.ask("保修要求",plan(("search_policy","warranty terms"),
                         ("search_policy","warranty exclusion")),answer("已核实"))
        self.assertEqual(self.searches(r)[-1], "Warranty coverage")
        self.assertIn("Check purchase date", str(self.packet()))

    def test_already_searched_top_heading_no_further_expansion(self):
        hits = [dict(source="指南 · "+title,text=title) for title in ["售后说明","通用资料"]]
        with patch.object(self.service.tools.kb, "candidates", return_value=hits):
            r = self.ask("售后",plan(("search_policy","售后说明"),("search_policy","售后申请入口")),
                         answer("已核实"))
        self.assertEqual(len(self.searches(r)), 2)

    def test_shared_topic_can_find_context_despite_disjoint_headings(self):
        def fetch(q):
            name = {"warranty length":"Warranty coverage","warranty expiry":"Claim dates",
                    "Warranty coverage":"Eligibility"}[q]
            return [dict(source="Guide · " + name,text=name)]
        with patch.object(self.service.tools.kb,"candidates",side_effect=fetch):
            r = self.ask("质保期",plan(("search_policy","warranty length"),
                         ("search_policy","warranty expiry")),answer("已核实"))
        self.assertEqual(self.searches(r)[-1], "Warranty coverage")
        self.assertIn("Eligibility",str(self.packet()))

    def test_disjoint_topics_do_not_expand(self):
        with patch.object(self.service.tools.kb, "candidates", side_effect=lambda q: [
                dict(source="Guide · "+q,text=q)]):
            r = self.ask("不同主题",plan(("search_policy","returns"),("search_policy","repairs")),answer("已核实"))
        self.assertEqual(len(self.searches(r)),2)

    def test_related_title_available_after_supplement_without_fourth_model_request(self):
        def fetch(q):
            if q == "未命中":
                return []
            topic = "Conditions" if q == "Coverage terms" else "Coverage terms"
            return [dict(source="Guide · " + topic, text=topic)]
        with patch.dict(os.environ, {"HARNESS_MAX_TOOLS":"4"}), \
                patch.object(self.service.tools.kb, "candidates", side_effect=fetch):
            r = self.ask("核对适用范围", plan(("search_policy","未命中")),
                         lookup(("search_policy","coverage period"),("search_policy","coverage exclusions")),
                         answer("已核实"))
        self.assertEqual(self.searches(r), ["未命中","coverage period","coverage exclusions","Coverage terms"])
        self.assertEqual(self.api.call_count,3)
        self.assertIn("Conditions",str(self.packet().get("可引用的店铺资料", [])))
        self.assertIn("search_policy 已返回",self.packet()["补查执行情况（返回不等于充分）"])
