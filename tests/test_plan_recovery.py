"""模型结构错误、预算和订单答复的离线回归。"""
import json
import os
import unittest
from unittest.mock import patch

from tests import test_routed as fixture
from tests.model_stub import answer, lookup, plan, scope, step, without_write_flag


def payload(**changes):
    result = plan()
    fn = result.choices[0].message.tool_calls[0].function
    fn.arguments = json.dumps({**json.loads(fn.arguments), **changes})
    return result


class PlanRecoveryTests(unittest.TestCase):
    setUp = fixture.RoutedTests.setUp
    ask = fixture.RoutedTests.ask
    packet = fixture.RoutedTests.packet

    def schema(self, index):
        return self.api.call_args_list[index].kwargs["tools"][0]["function"]["parameters"]

    def test_minimal_plan_with_history_summary_uses_same_required_fields(self):
        def compact(**extra):
            task = dict(required_answer="查状态", answer_kind="事实与计算",
                        queries=[dict(tool="get_order", argument="10090")])
            msg = plan()
            msg.choices[0].message.tool_calls[0].function.arguments = json.dumps(
                dict(route="order", no_writes=True, translate_policy=False, tasks=[task], **extra))
            return msg
        with patch.dict(os.environ, HARNESS_SUMMARY_INTERVAL="1"):
            self.ask("核实 10090", compact(), answer("未发货"))
            r = self.ask("再看一下", compact(summary="用户查询 10090"), answer("未发货"))
        self.assertEqual(r["answer"], "未发货")
        self.assertEqual(self.api.call_count, 4)
        core = {"route", "tasks", "translate_policy"}
        self.assertEqual(set(self.schema(0)["required"]), core)
        self.assertEqual(set(self.schema(2)["required"]), core | {"summary"})
        self.assertEqual(self.packet()["本轮所求"]["任务草案"][0]["required_answer"], "查状态")
        self.assertFalse(self.packet()["允许转人工"])
        self.assertNotIn("handoff", self.schema(-1)["properties"]["action"]["enum"])
        self.assertEqual(self.packet()["本轮可用服务"], {})

    def test_visible_services_follow_permissions_without_mutating_other_turns(self):
        for branch, expected in (("operation", {"propose"}), ("support", {"handoff"}), ("order", {"handoff"})):
            self.ask("咨询 10090", plan(("get_order", "10090"), branch=branch),
                     answer("请补充需要核实的信息。", action="clarify"))
            fields = self.schema(-1)["properties"]
            self.assertEqual(set(fields["action"]["enum"]) & {"propose", "handoff"}, expected)
            self.assertEqual(set(self.packet()["本轮可用服务"]), expected)
            self.assertEqual("transaction" in fields, branch == "operation")
            self.assertEqual("quotes" in fields, branch != "operation")

    def test_user_choices_are_grounded_and_survive_supplement(self):
        p = plan(("get_order", "10090"), branch="operation")
        fn = p.choices[0].message.tool_calls[0].function
        raw = json.loads(fn.arguments)
        raw["tasks"][0]["customer_choices"] = ["第一行", "编造内容", "第一行", "P2", "[已隐藏]"]
        fn.arguments = json.dumps(raw)
        r = self.ask("10090 第一行的规格改一下，付款选 P2", p, lookup(("search_policy", "改规格")),
                     answer("要换成哪个规格？", action="clarify"))
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(self.api.call_count, 3)
        for i in (1, 2):
            task = self.packet(i)["本轮所求"]["任务草案"][0]
            self.assertEqual(task["客户办理选择原话（结合本轮问题复核）"], ["第一行", "P2"])
            self.assertNotIn("编造内容", str(self.packet(i)))
        self.assertNotIn("proposal", r)

    def test_support_route_does_not_override_refusal_or_create_tickets_itself(self):
        for denied, action in [(True, "handoff"), (False, "clarify")]:
            r = self.ask("咨询人工服务", plan(branch="support", no_writes=denied),
                         answer("待核实", action=action))
            self.assertEqual(r["outcome"], "clarify")
            self.assertFalse(self.service.store.tickets())
            self.assertNotIn("transaction", self.schema(-1)["properties"])
            if denied:
                self.assertTrue(any(x["stage"] == "service_blocked" for x in r["inference"]))
            else:
                self.assertIn("handoff", self.packet()["本轮可用服务"])

    def test_missing_restriction_preserves_reads_and_supplement_budget(self):
        draft = without_write_flag(plan(("get_order", "10088")))
        r = self.ask("10088 订单与物流", draft, lookup(("get_logistics", "10088")),
                     answer("运输中"))
        self.assertEqual(r["answer"], "运输中")
        self.assertEqual([e["stage"] for e in r["inference"] if e.get("request")],
                         ["plan", "answer", "answer"])
        self.assertTrue(self.packet(1)["可补查"])
        self.assertNotIn("handoff", self.schema(1)["properties"]["action"]["enum"])
        self.assertFalse(any(e["stage"] == "plan_validation" for e in r["inference"]))
        self.assertFalse(self.service.store.tickets())

    def test_missing_restriction_does_not_enable_unsolicited_ticket_or_proposal(self):
        for branch in ("order", "knowledge", "complex"):
            r = self.ask("想了解一下", without_write_flag(plan(branch=branch)),
                         answer("", action="handoff"))
            self.assertEqual(r["outcome"], "clarify")
            self.assertFalse(r["ticket"])
            self.assertFalse(self.packet()["允许转人工"])
            self.assertNotIn("transaction", self.schema(-1)["properties"])
        self.assertFalse(self.service.store.tickets())

    def test_missing_restriction_is_not_itself_a_request(self):
        for branch in ("operation", "support"):
            r = self.ask("具体要怎么做", without_write_flag(plan(branch=branch)),
                         answer("请补充具体需求。", action="clarify"))
            self.assertEqual(r["outcome"], "clarify")
            self.assertEqual(r["transaction_status"], "not_submitted")
            self.assertFalse(r["ticket"])
        self.assertFalse(self.service.store.rows("SELECT id FROM retail_quotes"))
        self.assertFalse(self.service.store.tickets())

    def test_missing_restriction_cannot_turn_a_text_receipt_into_a_transaction(self):
        draft = without_write_flag(plan(("get_order", "10090"), branch="operation"))
        r = self.ask("准备办理 10090", draft, answer("已受理，回复同意即可执行。"))
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(r["outcome"], "clarify")
        self.assertIn("未生成确认单", r["answer"])
        self.assertNotIn("已受理", r["answer"])
        self.assertEqual(r["transaction_status"], "not_submitted")
        self.assertFalse(self.service.store.rows("SELECT id FROM retail_quotes"))

    def test_unreadable_restriction_is_not_the_same_as_omission(self):
        for value in (None, 0, "false", [], {}):
            with self.subTest(value=value):
                bad = plan(branch="support", no_writes=value)
                r = self.ask("人工服务", bad, plan(branch="support"), answer("", action="handoff"))
                self.assertFalse(r["ticket"])
                self.assertTrue(any(e.get("reason") == "repair_restricted" for e in r["inference"]))
                self.assertIn("未创建人工工单", r["answer"])
        self.assertFalse(self.service.store.tickets())

    def test_repair_of_display_fields_preserves_but_never_expands_service_scope(self):
        for branch, repaired, expected in (
            ("operation", "operation", {"propose"}),
            ("support", "support", {"handoff"}),
            ("order", "order", set()),
            ("order", "support", set()),
            ("support", "operation", set()),
        ):
            with self.subTest(branch=branch, repaired=repaired):
                bad = without_write_flag(payload(route=branch, display_fields="bad"))
                r = self.ask("核实需求", bad, plan(branch=repaired), answer("请补充", action="clarify"))
                self.assertEqual(r["outcome"], "clarify")
                trace = r["inference"]
                event = next(e for e in trace if e["stage"] == "service_scope")
                self.assertEqual({event["action"]} if event["action"] else set(), expected)
                self.assertEqual(next(e["read_only"] for e in trace if e["stage"] == "plan_repaired"),
                                 not expected)
                self.assertFalse(r["ticket"])
                self.assertNotIn("proposal", r)

    def test_repair_is_redacted_and_preserves_lookup(self):
        bad = payload(tasks=[dict(required_answer="测试", answer_kind="sensitive-value", queries=[])])
        r = self.ask("10090 的状态", bad, plan(("get_order", "10090")), answer("未发货"))
        self.assertFalse(r["degraded"])
        self.assertEqual(r["answer"], "未发货")
        trace = r["inference"]
        self.assertEqual([e["stage"] for e in trace if e.get("request")], ["plan", "plan", "answer"])
        self.assertIn(dict(stage="plan_validation", field="$.tasks[0].answer_kind", reason="enum", retry=True), trace)
        self.assertIn("$.tasks[0].answer_kind", str(self.api.call_args_list[1]))
        self.assertNotIn("sensitive-value", str(self.api.call_args_list) + str(trace))
        self.assertTrue(self.packet()["可补查"])
        self.assertIn("lookup", self.schema(-1)["properties"]["action"]["enum"])

    def test_invalid_json_recovery_does_not_allow_handoff(self):
        bad = plan()
        bad.choices[0].message.tool_calls[0].function.arguments = "{"
        r = self.ask("帮我核实", bad, plan(), answer("答复", action="handoff"))
        self.assertFalse(self.packet()["允许转人工"])
        self.assertEqual(r["outcome"], "clarify")
        self.assertFalse(self.service.store.tickets())

    def test_repaired_plan_keeps_restrictions_during_extra_lookup(self):
        bad = payload(route="order", no_writes=True, excluded_ids=["10090"], filters="wrong")
        corrected = plan(("get_order", "10090"), ("get_order", "10089"))
        r = self.ask("10090 不查了，只查 10089", bad, corrected,
                     lookup(("get_logistics", "10089"), ("get_order", "10090")), answer("已核对"))
        self.assertFalse(self.packet()["允许转人工"])
        self.assertEqual(self.api.call_count, 4)
        self.assertEqual(r["outcome"], "resolved")
        self.assertFalse(r["degraded"])
        trace = self.service.store.trace(r["id"])["trace"]
        self.assertEqual([(q["tool"], q["arguments"]["order_id"]) for q in trace],
                         [("get_order", "10089"), ("get_logistics", "10089")])

    def test_stop_after_two_bad_plans_without_replaying_unknown_keys(self):
        bad = payload(**{"unknown-confidential-key": "private"})
        r = self.ask("查看 10090", bad, payload(display_fields=["private"]))
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(r["outcome"], "blocked")
        self.assertFalse(self.service.store.trace(r["id"])["trace"])
        errors = [e for e in r["inference"] if e["stage"] == "plan_validation"]
        self.assertEqual([(x["field"], x["reason"], x["retry"]) for x in errors],
                         [("$", "extra", True), ("$.display_fields[0]", "enum", False)])
        self.assertNotIn("unknown-confidential-key", str(self.api.call_args_list) + str(r))

    def test_invalid_exclusions_do_not_allow_speculative_reads(self):
        r = self.ask("查询 10089", payload(excluded_ids="10089"), plan(("get_order", "10089")))
        self.assertEqual(r["outcome"], "blocked")
        self.assertEqual(self.api.call_count, 1)
        self.assertFalse(self.service.store.trace(r["id"])["trace"])

    def test_incomplete_projection_keeps_checked_response(self):
        for spec in (scope("rows", ["商品"]), scope("ids")):
            with self.subTest(mode=spec["mode"]):
                reply = step("answer", action="answer", text="茶杯，已签收。", projection_complete=False)
                r = self.ask("10093 商品与签收状态", plan(("get_order", "10093"), output=spec), reply)
                self.assertEqual(r["answer"], "茶杯，已签收。")
                self.assertIn("projection_complete", self.schema(-1)["properties"])
                self.assertTrue(any(e.get("method") == "order_evidence" for e in r["inference"]))

    def test_complete_projection_and_filtered_ids_remain_deterministic(self):
        for spec, complete, expected in (
                (scope("rows", ["状态"]), True, "状态：已签收"),
                (scope("ids", filters=[dict(field="状态", op="eq", value="已签收")]), False, "10093")):
            with self.subTest(mode=spec["mode"]):
                reply = step("answer", action="answer", text="附加说明", projection_complete=complete)
                r = self.ask("10093 签收查询", plan(("get_order", "10093"), output=spec), reply)
                self.assertEqual(r["answer"], expected)
