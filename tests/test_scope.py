"""结构化计划只选择查询范围。业务数据、回执和过滤结果必须由服务端产生。"""
from tests.replay import setUpModule, tearDownModule
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from harness import order_query as oq
from harness.state import ToolResult
from tests import test_routed as fixture
from tests.test_routed import answer, plan, scope


class ScopeTests(unittest.TestCase):
    setUp = fixture.RoutedTests.setUp
    ask = fixture.RoutedTests.ask
    packet = fixture.RoutedTests.packet

    def test_filter_and_projection(self):
        spec = scope("rows", ["单号"], [
            dict(field="超过审核线",op="eq",value="是"),
            dict(field="符合状态时限",op="eq",value="是")], ["实付合计"])
        r = self.ask("筛一下10089、10092、10091，符合时限且超过审核线的只列编号和总额",
                     plan(("get_order","10089"),output=spec), answer("10089，3999元。10091无法核实。", action="clarify"))
        self.assertEqual(r["route"][-2:],["validate","answer"])
        self.assertEqual(self.api.call_count, 2)
        result = self.packet()
        self.assertEqual(result[fixture.SUPPORT]["计算明细"], [{"单号":"10089"}])
        self.assertIn("3999.00元",result["已计算的部分"]["汇总"]["实付合计"])
        self.assertEqual(result["证据范围与缺口"]["计算时未核实的部分"]["unavailable"], ["10091"])
        self.assertNotIn("旅行包",str(r))
        self.assertEqual(r["outcome"],"clarify")

    def test_equality_sets_and_independent_range_filters(self):
        filters = [dict(field="状态", op="eq", value=status) for status in ("已签收", "运输中")]
        filters.extend([dict(field="实付",op="gte",value="39"),dict(field="实付",op="lt",value="4000")])
        spec = scope("ids", ["商品", "实付"], filters, ["订单数"])
        r=self.ask("只列选中编号和数量 10088、10089、10090、10093",plan(("get_order","10088"),output=spec), answer("已核实"))
        result = self.packet()
        self.assertEqual(result[fixture.SUPPORT]["计算明细"], [{"单号":"10089"},{"单号":"10093"}])
        self.assertIn("2",result["已计算的部分"]["汇总"]["订单数"])

    def test_repeated_identifiers_are_a_set_not_simultaneous_equalities(self):
        filters=[dict(field="单号",op="eq",value=i) for i in ("10088","10090","10088")]
        spec=scope("rows",["商品"],filters)
        r=self.ask("10088，10090",plan(("get_order","10090"),output=spec), answer("已核实"))
        self.assertCountEqual(self.packet()["已计算的部分"]["符合本次计算条件的单号"], ["10088","10090"])

    def test_reasoning_does_not_trigger_unneeded_field_reads(self):
        spec=scope("reason",["审核进度","退款进度"])
        r=self.ask("10093的订单状态意味着什么",plan(("get_order","10093"),output=spec),
                   answer("已签收。"))
        self.assertEqual([x["tool"] for x in self.service.store.trace(r["id"])["trace"]],["get_order"])
        self.assertNotIn("已计算的部分",self.packet())

    def test_totals_without_details_and_memory(self):
        spec = scope("totals",aggregates=["订单数","平均每单实付"])
        r = self.ask("10090、10093 一共几笔，平均实付？", plan(("get_order","10090"),output=spec), answer("已核实"))
        self.assertEqual(self.packet()[fixture.SUPPORT]["计算明细"], [])
        self.assertIn("119.00元", self.packet()["已计算的部分"]["汇总"]["平均每单实付"])
        self.ask("再查10090状态",plan(("get_order","10090"),output=scope("rows",["状态"])),answer("已核实"))
        self.assertEqual({row["订单号"] for row in fixture.history(self.packet(-1))},{"10090","10093"})

    def test_missing_order_does_not_count_as_zero(self):
        r = self.ask("10091的总额",plan(("get_order","10091"),output=scope("totals",aggregates=["实付合计"])),answer("无法核实",action="clarify"))
        self.assertEqual(self.packet()["已计算的部分"]["汇总"], {})
        self.assertEqual(self.packet()["证据范围与缺口"]["计算时未核实的部分"]["unavailable"], ["10091"])

    def test_never_read_is_not_a_denial(self):
        with patch.dict(os.environ, {"HARNESS_MAX_TOOLS":"1"}):
            r = self.ask("10090、10093的实付合计",plan(("get_order","10090"),
                         output=scope("totals",aggregates=["实付合计"])),answer("无法核实",action="clarify"))
        self.assertEqual(self.packet()["证据范围与缺口"]["计算时未核实的部分"]["unread"], ["10093"])
        self.assertEqual(self.packet()["证据范围与缺口"]["计算时未核实的部分"]["unavailable"], [])

    def test_undeclared_tool_added_for_required_field(self):
        r = self.ask("10088承运商", plan(("get_order","10088"),output=scope("rows",["承运商"])),answer("顺丰速运"))
        self.assertEqual(self.packet()[fixture.SUPPORT]["计算明细"][0]["承运商"], "顺丰速运")
        self.assertNotIn("上海",r["answer"])
        self.assertEqual(r["route"][-1],"answer")

    def test_status_is_not_inferred_from_price(self):
        r = self.ask("核实10090的退款金额",plan(("get_order","10090"),output=scope("rows",["退款金额"])),answer("未核实",action="clarify"))
        self.assertEqual(self.packet()[fixture.SUPPORT]["计算明细"][0]["退款金额"], "未核实")
        self.assertNotIn("199",r["answer"])
        self.assertEqual(r["outcome"],"clarify")

    def test_invalid_numeric_predicate(self):
        for value in ("NaN","1e9999999999","1 OR 1=1","Infinity","1e-80"):
            f = dict(field="实付",op="gt",value=value)
            self.assertFalse(oq.valid(scope("rows",["商品"],[f])))

    def test_unknown_projection_rejected_before_read(self):
        r = self.ask("10088状态",plan(("get_order","10088"),output=scope("rows",["owner"])))
        self.assertEqual(r["outcome"],"blocked")
        self.assertEqual(self.service.store.trace(r["id"])["trace"],[])

    def test_auxiliary_policy_preserves_raw_docs_and_rows(self):
        spec=scope("rows",["商品"])
        r=self.ask("10090的商品和保修", plan(("get_order","10090"), ("search_policy","保修"),output=spec),
                   answer("蓝牙耳机，保修12个月。"))
        self.assertTrue(self.packet().get("可引用的店铺资料", []))
        self.assertEqual(self.packet()[fixture.SUPPORT]["计算明细"][0]["商品"], "蓝牙耳机")
        self.assertEqual(r["route"][-1], "answer")
        self.assertEqual(self.api.call_count, 2)

    def test_answer_resume_and_idempotence(self):
        def interrupt(label):
            if label=="程序化质检":
                raise ConnectionError
        q="10090的实付"
        with self.assertRaises(ConnectionError):
            self.ask(q,plan(("get_order","10090"),output=scope("rows",["实付"])),request_id="once",progress=interrupt)
        r=self.ask(q,answer("199.00元"),request_id="once")
        self.assertIn("199.00元",r["answer"])
        self.assertEqual(r,self.ask(q,request_id="once"))
        self.assertEqual(self.api.call_count,2)

    def test_revoked_before_answer(self):
        def revoke(label):
            if label=="程序化质检":
                with self.service.store.transaction() as db:
                    db.execute("UPDATE orders SET owner='bob' WHERE id='10090'")
        r=self.ask("10090的商品",plan(("get_order","10090"),output=scope("rows",["商品"])),progress=revoke)
        self.assertEqual(r["outcome"],"blocked")
        self.assertNotIn("耳机",r["answer"])

    def test_corrupt_selection_cannot_be_published(self):
        execute=oq.execute
        def corrupt(t):
            result=execute(t)
            result["rows"][0]["实付"]="1000000元"
            return result
        with patch.object(oq,"execute") as mock:
            mock.side_effect=lambda t: (corrupt(t) if mock.call_count==1 else execute(t))
            r=self.ask("10090实付",plan(("get_order","10090"),output=scope("rows",["实付"])))
        self.assertEqual(r["outcome"],"blocked")
        self.assertNotIn("1000000",r["answer"])

    def test_forged_write_rolls_back(self):
        self.ask("申请退款 10090")
        tools=self.service.tools
        original=tools._execute
        def wrong(p,tid,name,args):
            receipt=original(p,tid,name,args)
            if name=="request_refund":
                receipt["cents"]+=1
            return receipt
        with patch.object(tools,"_execute",side_effect=wrong), self.assertRaisesRegex(RuntimeError,"回执"):
            self.ask("确认退款 10090")
        self.assertEqual(self.service.store.rows("SELECT * FROM refunds"),[])
        self.assertEqual(self.api.call_count,0)


class QueryTests(unittest.TestCase):
    def test_transit_time_sorted_by_calendar_days(self):
        calls=[ToolResult("get_logistics",{"order_id":oid},
            {"交接承运商时间":"2025-11-01 23:50:00","实际送达时间":end})
            for oid,end in [("a","2025-11-09 12:00:00"),("b","2025-11-02 00:01:00")]]
        t=NS(evidence=NS(calls=calls),execution=NS(scope=scope("rows",["运输天数"],sort="运输天数升序"),
             tasks=[],checks=[],targets=["a","b"]))
        self.assertEqual(oq.execute(t)["rows"],[{"单号":"b","运输天数":"1"},{"单号":"a","运输天数":"8"}])

    def test_multi_currency_and_rounding(self):
        calls=[ToolResult("get_order",{"order_id":oid},{"支付总额":price,"币种":ccy,"件数":qty})
               for oid,price,ccy,qty in [("a","55.01","USD",1),("b","15.00","USD",3),("c","10","BRL",4)]]
        spec=scope("totals",aggregates=["实付合计","平均每件实付","平均每单实付"])
        t=NS(evidence=NS(calls=calls),execution=NS(scope=spec,tasks=[],checks=[],targets=["a","b","c"]))
        self.assertEqual(oq.execute(t)["totals"],{})
        spec["filters"]=[dict(field="实付",op="gte",value="10")]
        self.assertEqual(oq.execute(t)["matched"],[])
        spec["filters"].append(dict(field="币种",op="eq",value="USD"))
        self.assertEqual(oq.execute(t)["totals"],{"实付合计":"70.01 USD","平均每件实付":"17.50 USD","平均每单实付":"35.01 USD"})
