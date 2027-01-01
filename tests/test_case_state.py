"""两阶段模型的真实 SDK 请求结构、工具补查和数据边界。全部使用本地样本。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import unittest

from harness import order_query as oq
from harness.case_state import SUPPORT, reorganize
from harness.knowledge import Knowledge
from harness.retrieval import order_ids, query_key
from harness.state import ToolResult
from tests import test_routed as fx
from tests.model_stub import answer, lookup, plan, scope, step


class CaseTests(unittest.TestCase):
    setUp = fx.RoutedTests.setUp
    ask = fx.RoutedTests.ask
    packet = fx.RoutedTests.packet

    def test_candidates_across_punctuation_do_not_authorize(self):
        question = "核对10090、10091，和（10090）的状态"
        self.assertEqual(order_ids("单00003/10000，00003，123456，15912345678"), ["00003", "10000"])
        self.ask(question, plan(("get_order", "10090")), answer("已核实部分。"))
        for i in range(2):
            candidates, = [v for k, v in self.packet(i).items() if "候选编号" in k]
            self.assertEqual(candidates, ["10090", "10091"])
        data = self.packet()
        self.assertEqual(list(data["分单事实与历史快照"]), ["10090"])
        self.assertEqual(data["证据范围与缺口"]["未能核实的单号（不推断原因）"], ["10091"])
        self.assertNotIn("旅行包", str(data))

    def test_corrected_id_no_longer_offered(self):
        msg = step("plan", scope=scope(), no_writes=True, route="order", excluded_ids=["10089"],
                   tasks=[])
        self.ask("别看10089，只查10090", msg, answer("已核实。"))
        candidates, = [v for k, v in self.packet().items() if "候选编号" in k]
        self.assertEqual(candidates, ["10090"])
        self.assertEqual(list(self.packet()["分单事实与历史快照"]), ["10090"])

    def test_scope_and_rules_are_attached_to_correct_order(self):
        spec = scope("totals", aggregates=["实付合计"], limits=["只给合计"])
        r = self.ask("10090和10092的实付，只给合计", plan(("get_order", "10090"), output=spec,
                     need="汇总10090和10092的实付"), answer("699.00元"))
        self.assertEqual(self.api.call_count, 2)
        data = self.packet()
        self.assertFalse({"任务", "程序核验结果", "业务记录", "店铺资料"} & data.keys())
        self.assertEqual(data["本轮所求"]["用户限定原话"], ["只给合计"])
        draft, = data["本轮所求"]["任务草案"]
        self.assertEqual(draft["任务文字提到的单号"], ["10090", "10092"])
        for oid, part in data["分单事实与历史快照"].items():
            self.assertNotIn("服务端资格判断（整单试算，未办理）", part)
            self.assertEqual(part["本轮"][0]["订单号"], oid)
        self.assertEqual(data["已计算的部分"]["汇总"]["实付合计"], "699.00元")
        self.assertEqual(data[SUPPORT]["计算明细"], [])
        self.assertEqual([e["version"] for e in r["inference"] if e["stage"] == "case_state"], ["v1"])
        self.assertFalse(self.service.store.refunds())

    def test_lookup_rebuilds_state_and_fills_missing_dependencies(self):
        self.ask("查询10090的实付和物流", plan(("get_order", "10090")), answer("本轮已核实"))
        # 用户第二轮通过指代沿用前一单，第一次模型没有指定订单。
        self.api.reset_mock()
        r = self.ask("这单的实付和物流状态再核对一次", plan(output=scope("rows", ["实付", "物流状态"])),
                     lookup(("get_logistics", "10090")), answer("已核实"))
        self.assertEqual(self.api.call_count, 3)
        first, final = self.packet(1), self.packet(2)
        self.assertTrue(first["可补查"])
        self.assertTrue(final["可补查"])
        self.assertEqual(fx.records(first, "历史"), fx.records(final, "历史"))
        self.assertIn("get_order", final["已执行"])
        self.assertIn("get_logistics", final["已执行"])
        self.assertEqual(final[SUPPORT]["计算明细"][0]["实付"], "199.00元")
        self.assertEqual([e["supplement"] for e in r["inference"] if e["stage"] == "case_state"], [False, True])

    def test_logistics_scope_without_explicit_reads_avoids_unneeded_price(self):
        self.ask("10088物流到哪了", plan(branch="order", output=scope("rows", ["物流动态"])), answer("上海。"))
        self.assertEqual(self.packet()["已执行"], ["get_logistics"])
        self.assertNotIn("实付元", str(self.packet()))

    def test_each_model_request_assembles_conversation_once(self):
        from harness.dialogue import context
        with patch("harness.grounding.context", wraps=context) as assemble:
            self.ask("核对10088商品和物流", plan(("get_order", "10088")),
                     lookup(("get_logistics", "10088")), answer("已核实。"))
        self.assertEqual(assemble.call_count, 3)
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(len(fx.records(self.packet())), 2)

    def test_display_fields_do_not_consume_the_task_quota(self):
        fields = ["单号", "商品", "状态", "实付", "币种", "签收天数", "物流状态",
                  "承运商", "运单号", "物流动态", "预计送达"]
        result = self.ask("查看10088订单和配送明细", plan(("get_order", "10088"),
                          output=scope("rows", fields)), answer("已核实。"))
        self.assertFalse(result["degraded"])
        self.assertEqual(self.packet()[SUPPORT]["计算明细字段"], fields)
        self.assertCountEqual(self.packet()["已执行"], ["get_order", "get_logistics"])

    def test_source_capabilities_apply_to_plan_and_supplement(self):
        from experiments.external import EmptyKnowledge
        from harness.task_protocol import QUERIES

        reader = Mock(return_value={"商品": "置物架"})
        reader.visible_ids.return_value = {"00558"}
        from harness.store import Store
        from experiments.external import ResearchService
        store = Store(":memory:", empty=True)
        self.addCleanup(store.db.close)
        self.service = ResearchService(store, self.service.model, kb=self.service.tools.kb)
        self.service.tools.record_reader = reader
        self.service.tools.kb = EmptyKnowledge()
        self.ask("查询00558", plan(("get_status", "00558"), ("get_order", "00558"),
                 ("search_policy", "使用说明")), lookup(("get_status", "00558"), ("get_logistics", "00558")),
                 answer("已核实"))
        self.assertEqual(self.packet()["已执行"], ["get_order", "get_logistics"])
        self.assertIn("当前数据源未接入", str(self.packet()["补查处理说明"]))
        self.assertNotIn("未能核实的单号（不推断原因）", self.packet()["证据范围与缺口"])
        for i, call in enumerate(self.api.call_args_list):
            properties = call.kwargs["tools"][0]["function"]["parameters"]["properties"]
            if not i:
                properties = properties["tasks"]["items"]["properties"]
            names = properties["queries"]["items"]["properties"]["tool"]["enum"]
            self.assertEqual(names, ["get_order", "get_logistics"])
        self.assertIn("get_status", QUERIES["items"]["properties"]["tool"]["enum"])

    def test_order_denied_blocks_other_tools_for_that_order_only(self):
        r = self.ask("10091和10090的商品及物流", plan(("get_logistics", "10091"), ("get_logistics", "10090")),
                     lookup(("get_order", "10091"), ("get_order", "10090")), answer("已核实部分"))
        trace = self.service.store.trace(r["id"])["trace"]
        denied = [x for x in trace if x["arguments"].get("order_id") == "10091"]
        self.assertEqual(len(denied), 1)
        self.assertEqual(denied[0]["status"], "ACCESS_DENIED")
        self.assertEqual([x["tool"] for x in fx.records(self.packet())], ["get_logistics", "get_order"])
        self.assertNotIn("旅行包", str(self.api.call_args_list))

    def test_failed_tool_is_not_an_access_decision(self):
        reader = Mock(side_effect=[RuntimeError("private"), {"商品": "置物架"}])
        reader.visible_ids.return_value = {"00001"}
        from harness.store import Store
        from experiments.external import ResearchService
        store = Store(":memory:", empty=True)
        self.addCleanup(store.db.close)
        self.service = ResearchService(store, self.service.model, kb=self.service.tools.kb)
        self.service.tools.record_reader = reader
        r = self.ask("查询00001商品和物流", plan(("get_logistics", "00001")),
                     lookup(("get_order", "00001")), answer("已核实部分"))
        calls = self.service.store.trace(r["id"])["trace"]
        self.assertEqual([c["status"] for c in calls], ["TOOL_ERROR", "SUCCESS"])
        self.assertNotIn("private", str(self.api.call_args_list))

    def test_failed_detail_does_not_negate_verified_order(self):
        reader = Mock(side_effect=[{"商品":"桌子"}, RuntimeError()])
        reader.visible_ids.return_value = {"00032"}
        from harness.store import Store
        from experiments.external import ResearchService
        store = Store(":memory:", empty=True)
        self.addCleanup(store.db.close)
        self.service = ResearchService(store, self.service.model, kb=self.service.tools.kb)
        self.service.tools.record_reader = reader
        self.ask("00032商品和物流", plan(("get_order", "00032"), ("get_logistics", "00032")),
                 answer("桌子，物流待核实"))
        gaps = self.packet()["证据范围与缺口"]
        self.assertEqual(gaps["本轮未取得结果"][0]["tool"], "get_logistics")
        self.assertNotIn("未能核实的单号（不推断原因）", gaps)
        self.assertEqual(fx.records(self.packet())[0]["记录"]["商品"], "桌子")

    def test_merged_policy_snapshots_keep_versions_and_failed_lookups(self):
        item = dict(来源="A", 正文={"S1": "原条款。"})
        previous = dict(tool="search_policy", 查询时间=["yesterday"], **item)
        data = dict(问题="核实", 业务记录=[], 店铺资料=[item], 任务=[], 回答范围=scope(),
                    历史查询结果=[previous, {**previous, "正文":{"S2":"旧条款。"}},
                                  {**previous, "来源":"B"}, {"tool":"search_policy", "结果":"未命中"}])
        before = json.dumps(data)
        state = reorganize(data)
        self.assertEqual(json.dumps(data), before)
        docs = state["可引用的店铺资料"]
        self.assertEqual(len(docs), 3)
        self.assertEqual([x["时期"] for x in docs[0]["记录"]], ["本轮", "历史"])
        self.assertEqual(docs[0]["记录"][1]["查询时间"], ["yesterday"])
        self.assertEqual(state["其他历史查询"][0]["结果"], "未命中")


class PolicyTests(unittest.TestCase):
    def test_word_boundaries_and_deduplication(self):
        key = lambda phrase: query_key("search_policy", phrase)
        self.assertEqual(key("Item  Options"), key("item options"))
        self.assertNotEqual(key("AB C"), key("A BC"))

    def test_one_unrelated_heading_word_does_not_dominate_long_request(self):
        with TemporaryDirectory() as folder:
            manual = """# Bin collection
Large glass boxes can be collected outside the office in March.
# Box dates
Glass boxes arrive in March via the counter.
# New service
The office can hold large glass boxes for a month.
# Reference
Ask for details.
# Staff catalog
The uniform is green.
"""
            Path(folder, "shop.md").write_text(manual, encoding="utf-8")
            kb = Knowledge(Path(folder))
        hits = kb.candidates("reference for large glass boxes at the office in March")
        self.assertEqual({x["source"] for x in hits}, {"shop · Bin collection", "shop · Box dates", "shop · New service"})

    def test_recovers_cross_section_without_more_excerpts(self):
        with TemporaryDirectory() as folder:
            manual = """# Reserve collection locker
Reserve a collection locker at a store with storage.
# Collection locker sizes
Collection locker size list and details.
# Collection locker map
Collection locker location list and map.
# Shared limits
Reserve the locker only once.
# Cancellations
An unrelated section on cancellation.
"""
            Path(folder, "counter.md").write_text(manual, encoding="utf-8")
            kb = Knowledge(Path(folder))
        hits = kb.candidates("Reserve collection locker")
        self.assertEqual(len(hits), 3)
        self.assertEqual(hits[0]["source"], "counter · Reserve collection locker")
        self.assertIn("counter · Shared limits", [x["source"] for x in hits])
        self.assertEqual(kb.candidates("不相干"), [])


def compute(spec, rows, tool="get_logistics"):
    calls = [ToolResult(tool, {"order_id": oid}, row) for oid, row in rows.items()]
    return oq.execute(NS(evidence=NS(calls=calls),
                         execution=NS(scope=spec, tasks=[], checks=[], targets=list(rows))))


class CalculationTests(unittest.TestCase):
    def test_calendar_bounds_and_signed_difference(self):
        spec = scope("rows", ["提前天数"], [dict(field="送达时间", op="gte", value="2024-02-29"),
                     dict(field="送达时间", op="lt", value="2024-03-02")], sort="提前天数升序")
        self.assertEqual(oq.tools_for(spec), ["get_logistics"])
        rows = {name: {"实际送达时间": stamp, "预计送达时间": "2024-02-29"} for name, stamp in
                [("a", "2024-02-29 23:59:00"), ("b", "2024-03-01T10:30:00"), ("c", "2024-03-02"), ("d", "待定")]}
        result = compute(spec, rows)
        self.assertEqual(result["rows"], [{"单号":"b", "提前天数":"-1"}, {"单号":"a", "提前天数":"0"}])
        self.assertEqual(result["excluded"], ["c"])
        self.assertEqual(result["incomplete"], ["d"])
        spec["filters"][0]["value"] = "2023-02-29"
        self.assertFalse(oq.valid(spec))

    def test_extrema_after_filter_before_totals(self):
        spec = scope("ids", filters=[dict(field="下单时间", op="gte", value="2023-01-01")],
                     sort="实付最大值含并列", aggregates=["实付合计", "订单数"])
        self.assertEqual(oq.tools_for(spec), ["get_order"])
        rows = {name: {"下单时间": stamp, "支付总额": price, "币种":"BRL"} for name, stamp, price in
                [("a", "2022-12-31", 101), ("b", "2023-01-01", 6.8), ("c", "2023-01-02", "6.80"),
                 ("d", "2023-02-01", 1)]}
        result = compute(spec, rows, "get_order")
        self.assertEqual(result["matched"], ["b", "c"])
        self.assertEqual(result["totals"], {"实付合计":"13.60 BRL", "订单数":"2 笔"})
        rows["b"]["币种"] = "CNY"
        other = compute(spec, rows, "get_order")
        self.assertFalse(other["matched"])
        self.assertEqual(other["totals"], {})
        self.assertEqual(other["incomplete"], ["b", "c", "d"])

    def test_unknown_is_not_zero_matches(self):
        spec = scope("totals", filters=[dict(field="提前天数", op="gt", value="0")], aggregates=["订单数"])
        data = {"a":{"预计送达时间":"2023-01-01", "实际送达时间":"2023-01-02"}, "b":{"物流状态":"待交接"}}
        result = compute(spec, data)
        self.assertEqual(result["totals"], {})
        self.assertEqual(result["incomplete"], ["b"])
        self.assertTrue(result["issues"])
        del data["b"]
        self.assertEqual(compute(spec, data)["totals"], {"订单数":"0 笔"})
