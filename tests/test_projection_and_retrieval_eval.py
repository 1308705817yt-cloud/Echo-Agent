"""Regression tests for deterministic order display and retrieval evaluation."""
import unittest

from tests import test_routed as fixture
from tests.model_stub import plan, answer, scope
from experiments.retrieval_eval import evaluate


class ProjectionTests(unittest.TestCase):
    setUp = fixture.RoutedTests.setUp
    ask = fixture.RoutedTests.ask
    packet = fixture.RoutedTests.packet

    def test_only_matching_ids(self):
        spec = scope("ids", filters=[dict(field="状态", op="eq", value="未发货")])
        r = self.ask("10089、10090只列未发货订单的单号",
            plan(("get_order","10089"), output=spec),
            answer("10090，另外建议退款。"))
        self.assertEqual(r["answer"], "10090")
        self.assertEqual(r["outcome"], "resolved")
        self.assertTrue(any(x.get("method")=="order_projection" for x in r["inference"]))

    def test_known_empty(self):
        spec = scope("ids", filters=[dict(field="状态", op="eq", value="未发货")])
        r = self.ask("10089只列未发货订单的单号",
            plan(("get_order","10089"), output=spec), answer("没有，可以办理退款。"))
        self.assertEqual(r["answer"], "未找到符合条件的订单。")
        self.assertEqual(r["outcome"], "resolved")

    def test_partial_not_empty(self):
        spec = scope("ids", filters=[dict(field="状态", op="eq", value="未发货")])
        r = self.ask("10089和10091，只列未发货订单的单号",
            plan(("get_order","10089"), output=spec), answer("没有。"))
        self.assertEqual(r["outcome"], "clarify")
        self.assertIn("无法确认", r["answer"])
        self.assertNotIn("未找到", r["answer"])
        self.assertNotIn("10091", r["answer"])

    def test_verified_match_and_partial(self):
        spec = scope("ids", filters=[dict(field="状态", op="eq", value="未发货")])
        r = self.ask("10090和10091，只列未发货订单的单号",
            plan(("get_order","10090"), output=spec), answer("10090、10091"))
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(r["answer"].splitlines()[0], "10090")
        self.assertNotIn("10091", r["answer"])

    def test_totals_never_show_intermediate_records(self):
        spec = scope("totals", aggregates=["实付合计"])
        r = self.ask("10090和10093只给实付合计",
            plan(("get_order","10090"), output=spec), answer("199+39=238，商品是耳机和茶杯。"))
        self.assertEqual(r["answer"], "实付合计：238.00元")

    def test_mixed_policy_still_uses_model(self):
        spec = scope("rows", ["商品"])
        r = self.ask("10090的商品和保修", plan(("get_order","10090"),("search_policy","保修"),output=spec),
            answer("蓝牙耳机，保修需要购买凭据。"))
        self.assertIn("保修", r["answer"])
        self.assertNotIn("order_projection", str(r["inference"]))


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_actual_top3_and_deduplicated_gold(self):
        cases=[dict(id="a",query="q",rewrite="r",sources=["one","two"]),
               dict(id="b",query="s",rewrite="t",sources=["three"])]
        def get(q):
            if q=="s": raise ValueError("synthetic missing")
            return [{"source": x} for x in ("one","one","noise","two")]
        stats=evaluate(cases, {"test": ("query", get)})["test"]
        self.assertEqual(stats["recall_at_3"], .25)
        self.assertEqual(stats["micro_recall_at_3"], 1/3)
        self.assertEqual(stats["failures"], 1)
        self.assertEqual(stats["complete_recall_rate"], 0)
