"""业务政策取证、答复复核和交易授权独立验证。仅使用内存库和模型替身。"""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from harness import retail_policy as policy
from harness.knowledge import Knowledge
from harness.model import DeepSeek
from harness.retail_requests import FORMS
from harness.service import Service
from harness.store import Store
from tests.model_stub import answer, step
from tests.retail_helpers import customer, policy_plan as plan, search


def review(action, *refs, frequency="omit"):
    return dict(business=action, basis=list(refs), frequency=frequency)


def reply(*checks, text="已核对", **fields):
    return step("answer", action="answer", text=text, rule_checks=list(checks), covered=[1], **fields)


def deliver(text="已核对"):
    return step("review", verdict="deliver", reason="ok", text=text)


class RetailPolicyTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.owner, self.sid, self.oid, _ = customer(self.db)
        client = Mock()
        self.api = client.chat.completions.create
        self.service = Service(self.db, DeepSeek(client))

    def ask(self, question, *responses, key=None, progress=None):
        self.api.reset_mock()
        self.api.side_effect = responses
        return self.service.chat(self.owner, self.sid, question, request_id=key, progress=progress)

    def packet(self, i=-1):
        return json.loads(self.api.call_args_list[i].kwargs["messages"][1]["content"])

    def fields(self, i=-1):
        return self.api.call_args_list[i].kwargs["tools"][0]["function"]["parameters"]["properties"]

    def test_native_sections_are_bounded_and_match_transaction_states(self):
        self.assertEqual(set(policy.SECTIONS), set(FORMS))
        self.assertEqual(set(policy.LABELS), set(FORMS))
        expected = {"address": (None, None), "shipping": ("待处理", "待处理"),
                    "payment": ("待处理", "待处理"), "cancel": ("待处理", "已取消"),
                    "modify": ("待处理", "待处理（已修改商品）"),
                    "exchange": ("已送达", "已申请换货"), "return": ("已送达", "已申请退货")}
        for action, (before, after) in expected.items():
            with self.subTest(action=action):
                facts = policy.workbench(action)
                self.assertEqual((facts.get("所需状态"), facts.get("成功后状态")), (before, after))
                hits = policy.passages(self.service.tools.kb, action)
                self.assertLessEqual(len(hits), 3)
                self.assertEqual({x["source"].split(" · ")[1] for x in hits}, set(policy.SECTIONS[action]))
                self.assertEqual(policy.changes_status(FORMS[action]), before != after)

    def test_two_scopes_with_same_words_deduplicate_and_do_not_widen(self):
        r = self.ask("两个不同的地址如何更新",
                     plan(search("shipping"), search("address"), search("shipping", "other")),
                     reply(review("shipping", "W1"), review("address", "W2")))
        self.assertEqual(r["outcome"], "resolved")
        self.assertEqual(self.api.call_count, 2)
        self.assertNotIn("本轮业务核对", self.packet(0))
        self.assertNotIn("transaction", self.fields())
        self.assertEqual(self.packet()["已执行"], ["search_policy", "search_policy"])
        rules = self.packet()["本轮业务核对"]
        self.assertEqual(set(rules), {"shipping", "address"})
        self.assertNotIn("所需状态", rules["address"]["工作台"])
        self.assertEqual(rules["shipping"]["工作台"]["成功后状态"], "待处理")
        self.assertEqual({s.split(" · ")[1] for s in r["sources"]}, {"User", "Order", "Modify pending order"})
        self.assertNotIn("Generic action rules", str(self.packet()))
        self.assertTrue(any(t["stage"] == "policy_review" for t in r["inference"]))
        self.assertFalse(self.db.rows("SELECT * FROM retail_quotes"))

    def test_mismatched_scope_and_count_do_not_publish_first_draft(self):
        # R2 是两项业务共享的待处理订单条款，R3 仅限商品规格。
        for check, cause in [(review("shipping", "R3"), "wrong_source"),
                             (review("shipping", "W1", frequency="once"), "wrong_frequency"),
                             (review("modify", "W2", frequency="recheck"), "wrong_frequency")]:
            with self.subTest(check=check):
                r = self.ask("哪些修改受次数限制？", plan(search("shipping"), search("modify")),
                             reply(check, text="未通过的初稿"), reply(review("shipping", "W1", frequency="recheck"),
                             review("modify", "W2", frequency="once"), text="复核后的答复"))
                self.assertEqual(r["answer"], "复核后的答复")
                self.assertEqual(self.api.call_count, 3)
                self.assertEqual(self.packet()["上次依据核对"], cause)
                self.assertFalse(self.packet()["可补查"])
                self.assertFalse(self.packet()["允许转人工"])
                self.assertNotIn("未通过的初稿", str(self.packet()) + str(r))
                self.assertEqual(set(self.fields()["action"]["enum"]), {"answer", "clarify"})

    def test_scoped_checkpoint_keeps_order_and_shared_clause_without_second_read(self):
        def interrupt(label):
            if label == "调度查询与补查":
                raise TimeoutError
        question = "查两项业务的共同前提"
        with self.assertRaises(TimeoutError):
            self.ask(question, plan(search("shipping"), search("modify")), key="scoped", progress=interrupt)
        self.assertEqual(self.api.call_count, 1)
        r = self.ask(question, reply(review("shipping", "R2"), review("modify", "R2")), key="scoped")
        self.assertEqual(self.api.call_count, 1)
        self.assertEqual(r["outcome"], "resolved")
        self.assertEqual(self.packet()["已执行"], ["search_policy", "search_policy"])
        rules = self.packet()["本轮业务核对"]
        self.assertEqual(rules["shipping"]["适用条款"], ["R2"])
        self.assertEqual(rules["modify"]["适用条款"], ["R2","R3","R4"])
        self.assertEqual(len(self.packet()["可引用的店铺资料"]), 4)

    def test_supplement_rebuilds_basis_and_retains_recheck(self):
        question = "再核对另一项服务"
        second = step("answer", action="lookup", queries=[search("exchange")])
        r = self.ask(question, plan(search("payment")), second,
                     reply(review("exchange", "W1"), text="错误归属"), reply(review("exchange", "W2")))
        self.assertEqual(set(self.packet(1)["本轮业务核对"]), {"payment"})
        self.assertEqual(set(self.packet()["本轮业务核对"]), {"payment", "exchange"})
        self.assertEqual(self.api.call_count, 4)
        self.assertEqual(r["outcome"], "resolved")
        self.assertNotIn("错误归属", r["answer"])
        self.assertTrue(any(x["stage"]=="policy_recheck" for x in r["inference"]))

    def test_quote_must_match_scoped_business_even_with_valid_reference(self):
        # 取消与退货都检索到了，不能用退货编号为取消原句背书。
        r = self.ask("两种退款的区别", plan(search("return"), search("cancel"), translate=False),
                     reply(review("return", "W1"), quotes=["S1"]),
                     reply(review("cancel", "R1"), quotes=["S1"]))
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(self.packet()["上次依据核对"], "wrong_quote")
        self.assertIn("An order can only be cancelled", r["answer"])

    def test_display_limits_stay_separate_from_internal_evidence_and_other_turns(self):
        draft = plan(search("payment"))
        fn = draft.choices[0].message.tool_calls[0].function
        fn.arguments = json.dumps({**json.loads(fn.arguments), "limits": ["只要结论", "虚构限制"]})
        text = "不支持分开支付。"
        result = self.ask("能分开支付吗？只要结论", draft,
                          reply(review("payment", "R2"), text=text), deliver(text))
        self.assertEqual(result["answer"], text)
        self.assertEqual(self.packet()["本轮所求"]["用户限定原话"], ["只要结论"])
        self.assertEqual(list(self.fields(-2))[-2:], ["rule_checks", "text"])
        self.assertIn("description", self.fields(-2)["text"])
        self.ask("还有别的信息吗？", plan(), answer("请补充", action="clarify"))
        self.assertNotIn("rule_checks", self.fields())
        self.assertNotIn("description", self.fields()["text"])

    def test_failed_lookup_does_not_publish_unchecked_fallback(self):
        r = self.ask("核对适用条件", plan(search("cancel")),
                     step("answer", action="lookup", queries=[search("cancel")], text="未核对的说明"))
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(self.api.call_count, 2)
        self.assertNotIn("未核对的说明", r["answer"])

    def test_history_and_invalid_references_are_not_evidence_or_authority(self):
        self.ask("先查退货", plan(search("return")), reply(review("return", "W1")))
        r = self.ask("这次查付款", plan(search("payment"), forbid=False),
                     reply(review("payment", "private-value")), answer("不能建单", action="handoff"))
        self.assertEqual(set(self.packet()["本轮业务核对"]), {"payment"})
        self.assertNotIn("private-value", str(r) + str(self.packet()))
        self.assertEqual(r["outcome"], "clarify")
        self.assertFalse(self.db.tickets())
        self.assertFalse(self.db.rows("SELECT * FROM retail_quotes"))

    def test_invalid_business_cannot_enable_other_tools_or_expand_profile(self):
        r = self.ask("查询公开资料", plan(search("unknown"), search(["modify"]),
                     dict(tool="get_profile",argument="self",business="unknown"),
                     dict(tool="search_policy",argument="refund")),
                     answer("请补充需要咨询的业务",action="clarify"))
        self.assertEqual(self.packet()["已执行"], ["search_policy"])
        self.assertNotIn("本轮业务核对", self.packet())
        self.assertNotIn("rule_checks", self.fields())
        self.assertTrue(any(x.get("reasons",{}).get("业务范围无效")==3 for x in r["inference"]))

    def test_policy_label_cannot_replace_arguments_or_change_account_and_order_permissions(self):
        entries = [dict(tool="get_profile", argument=a, business="return") for a in ("self","other","")]
        entries.append(dict(tool="get_order", argument="99999", business="return"))
        r = self.ask("核对退款账户", plan(search("return"), *entries), reply(review("return", "R1")), deliver())
        self.assertEqual(self.packet(-2)["已执行"], ["search_policy", "get_profile"])
        self.assertEqual(self.packet()["客户与商品查询"][0]["参数"], "self")
        self.assertEqual(self.db.trace(r["id"])["trace"][-1]["arguments"], {"question":"self"})
        branches = self.fields(0)["tasks"]["items"]["properties"]["queries"]["items"]["oneOf"]
        self.assertEqual([b["properties"]["tool"]["enum"] for b in branches
                          if "business" in b["properties"]], [["search_policy"]])
        profile = next(b for b in branches if "get_profile" in b["properties"]["tool"]["enum"])
        self.assertEqual(profile["properties"]["argument"]["enum"], ["self"])

    def test_repeat_limit_is_checked_against_status_even_when_model_only_cites_policy(self):
        r = self.ask("商品选项可以修改几次？", plan(search("modify")),
                     reply(review("modify", "R2", frequency="once")))
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(r["outcome"], "resolved")
        self.assertEqual(next(x["frequency_sources"] for x in r["inference"]
                              if x["stage"]=="policy_review"), {"modify":"W1"})

    def test_custom_knowledge_receives_no_native_rules_or_schema(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        (folder/"private.md").write_text("# Modify items\nExample local documentation.", encoding="utf8")
        self.service.tools.kb = Knowledge(folder)
        self.ask("外部资料", plan(search("modify")), answer("无法核对", action="clarify"))
        query = self.fields(0)["tasks"]["items"]["properties"]["queries"]["items"]
        self.assertNotIn("business", query["properties"])
        self.assertNotIn("本轮业务核对", self.packet())
        self.assertNotIn("rule_checks", self.fields())
        self.assertEqual(self.packet()["已执行"], [])

    def test_recheck_does_not_recover_revoked_session(self):
        def responses(**kwargs):
            if self.api.call_count==1:
                return plan(search("modify"))
            with self.db.transaction() as conn:
                conn.execute("DELETE FROM retail_sessions WHERE sid=?", (self.sid,))
            return answer("未提供依据的解释")
        self.api.side_effect=responses
        r=self.service.chat(self.owner,self.sid,"核对办理条件")
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(r["outcome"], "blocked")

    def test_choice_evidence_and_proposal_are_independent(self):
        req = dict(action="cancel",order_id=self.oid,reason="ordered by mistake")
        r=self.ask("我误购了，申请取消 "+self.oid,
                   plan(search("cancel"),dict(tool="get_order",argument=self.oid),route="operation",forbid=False),
                   step("select_options", reason=dict(value=req["reason"], quote="误购了")),
                   step("answer",action="propose",transaction=req))
        self.assertEqual(r["outcome"], "confirm")
        self.assertNotIn("rule_checks", self.fields())
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(set(self.packet(1)), {"问题", "业务", "订单号", "字段选项"})
        self.assertEqual(self.packet()["客户选项原话核对"]["fields"]["reason"]["quote"], "误购了")
        self.assertFalse(self.db.refunds())

    def test_review_uses_current_order_and_no_extra_profile_reads(self):
        from harness.retail_data import details, refund_time
        original = details(self.db.db, self.owner, self.oid)
        method = original["支付方式"]
        channel = original["支付渠道"]
        text = refund_time(channel)
        result = self.ask("核对 " + self.oid + " 改付后的原款时效",
                          plan(search("payment"), dict(tool="get_order", argument=self.oid)),
                          reply(review("payment", "W1"), text="不可靠的额外说明"),
                          step("review", verdict="deliver", reason="attribution", text=text))
        data = self.packet()
        record = data["分单事实与历史快照"][self.oid]["本轮"][0]
        self.assertEqual(record["如取消或改付成功，原款退回"],
                         {"原支付方式": method, "原渠道": channel, "时效": text})
        self.assertNotIn("客户与商品查询", data)
        self.assertEqual(set(self.fields()), {"verdict", "reason", "queries", "text"})
        self.assertEqual(result["answer"], text)
        self.assertNotIn("不可靠的额外说明", str(result))
        self.assertEqual(len(self.db.trace(result["id"])["trace"]), 2)
        self.assertEqual([x["stage"] for x in result["inference"] if x.get("request")], ["plan", "answer", "review"])

    def test_review_checkpoint_resumes_without_reissuing_queries_or_draft(self):
        def interrupt(label):
            if label == "对照原话纠漏并回答":
                raise TimeoutError
        q = "核实 " + self.oid + " 是否可以改送货地点"
        with self.assertRaises(TimeoutError):
            self.ask(q, plan(search("shipping"), dict(tool="get_order", argument=self.oid)),
                     reply(review("shipping", "W1"), text="内部草稿"), key="resume-review", progress=interrupt)
        self.assertEqual(self.api.call_count, 2)
        result = self.ask(q, step("review", verdict="deliver", reason="scope", text="可以，订单待处理。"),
                          key="resume-review")
        self.assertEqual(self.api.call_count, 1)
        self.assertEqual(self.packet()["候选答复"], "内部草稿")
        self.assertEqual(result["answer"], "可以，订单待处理。")
        self.assertEqual(result, self.ask(q, key="resume-review"))
        self.assertEqual(self.api.call_count, 0)
        self.assertNotIn("内部草稿", str(self.db.trace(result["id"])))
        self.assertNotIn("内部草稿", str(self.db.load(self.owner, self.sid)))

    def test_review_rejects_service_actions_and_malformed_responses(self):
        for result in (step("review", verdict="deliver", reason="ok", text="通过", transaction={}),
                       step("review", verdict="deliver", reason="scope", text=""),
                       step("review", verdict="accept", reason="ok", text="替换原文"),
                       answer("执行", action="handoff")):
            with self.subTest(result=result):
                r = self.ask("检查账户", plan(search("return"), dict(tool="get_profile", argument="self")),
                             reply(review("return", "W1"), text="未审核内容"), result)
                self.assertEqual(r["outcome"], "clarify")
                self.assertTrue(r["degraded"])
                self.assertNotIn("未审核内容", str(r))
        self.assertFalse(self.db.tickets())
        self.assertFalse(self.db.rows("SELECT * FROM retail_quotes"))

    def test_review_discards_output_if_session_revoked_while_awaiting_model(self):
        def respond(**kwargs):
            if self.api.call_count == 1:
                return plan(search("payment"), dict(tool="get_profile", argument="self"))
            if self.api.call_count == 2:
                return reply(review("payment", "W1"), text="绝不能发布")
            with self.db.transaction() as db:
                db.execute("DELETE FROM retail_sessions WHERE sid=?", (self.sid,))
            return deliver()
        self.api.side_effect = respond
        r = self.service.chat(self.owner, self.sid, "查支付方式")
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(r["outcome"], "blocked")
        self.assertNotIn("绝不能发布", str(r))

    def test_multiple_supplements_keep_all_evidence_and_can_still_review(self):
        r = self.ask("核对 " + self.oid + " 的付款方案", plan(search("payment")),
                     step("answer", action="lookup", queries=[dict(tool="get_order", argument=self.oid)]),
                     step("answer", action="lookup", queries=[dict(tool="get_profile", argument="self")]),
                     reply(review("payment", "W1")),
                     step("review", verdict="clarify", reason="incomplete", text="请说明目标方案。"))
        self.assertEqual(self.api.call_count, 5)
        self.assertFalse(r["degraded"])
        self.assertEqual(r["outcome"], "clarify")
        self.assertEqual(r["answer"], "请说明目标方案。")
        self.assertEqual(self.packet(-2)["已执行"], ["search_policy", "get_order", "get_profile"])
        self.assertIn(self.oid, self.packet()["分单事实与历史快照"])
        self.assertIn("客户与商品查询", self.packet())
        self.assertEqual(len(self.db.trace(r["id"])["trace"]), 3)

    def test_snapshot_cancellation_timings_match_previews_for_each_channel(self):
        from harness.retail_actions import evaluate, Request
        from harness.retail_data import details
        table = policy.workbench("cancel")["原支付渠道对应时效"]
        self.assertEqual(table, policy.workbench("payment")["原支付渠道对应时效"])
        for other in set(FORMS) - {"cancel", "payment"}:
            self.assertNotIn("原支付渠道对应时效", policy.workbench(other))
        seen = set()
        for row in self.db.rows("SELECT owner,id FROM orders WHERE status='待处理' ORDER BY id"):
            owner, oid = row["owner"], row["id"]
            channel = details(self.db.db, owner, oid)["支付渠道"]
            seen.add(channel)
            req = Request(action="cancel", order_id=oid, reason="no longer needed")
            _, _, _, preview, _ = evaluate(self.db.db, owner, req)
            self.assertIn(table[channel], preview)
            self.assertEqual("即时" in table[channel], channel == "礼品卡")
        self.assertEqual(seen, set(table))
        self.assertFalse(self.db.refunds())

    def test_review_budget_exhausted_does_not_release_or_retry_draft(self):
        first = plan(search("cancel"), dict(tool="get_order", argument=self.oid))
        candidate = reply(review("cancel", "W1"), text="待审核原稿")
        candidate.usage.prompt_tokens = 32768
        r = self.ask(self.oid + " 取消的退款时间", first, candidate)
        self.assertEqual(self.api.call_count, 2)
        self.assertTrue(r["degraded"])
        self.assertEqual(r["outcome"], "clarify")
        self.assertNotIn("待审核原稿", str(r))
        self.assertTrue(any(e["stage"] == "fallback" and e["target"] == "review"
                            and e["error"] == "Blocked" for e in r["inference"]))
        self.assertFalse(self.db.rows("SELECT * FROM retail_quotes"))

    def test_permission_revoked_before_review_causes_no_further_request(self):
        def stop(label):
            if label == "对照原话纠漏并回答":
                with self.db.transaction() as db:
                    db.execute("DELETE FROM retail_sessions WHERE sid=?", (self.sid,))
        r = self.ask("核对 " + self.oid + " 的修改条件",
                     plan(search("modify"), dict(tool="get_order", argument=self.oid)),
                     reply(review("modify", "W1"), text="不公开"), progress=stop)
        self.assertEqual(r["outcome"], "blocked")
        self.assertNotIn("不公开", str(r))
        self.assertEqual(self.api.call_count, 2)

    def test_editor_can_request_missing_records_without_enabling_services(self):
        question = "核对 " + self.oid + " 其他付款方式"
        lookup = step("review", verdict="lookup", reason="incomplete", text="",
                      queries=[dict(tool="get_profile", argument="self")])
        r = self.ask(question, plan(search("payment"), dict(tool="get_order", argument=self.oid), forbid=False),
                     reply(review("payment", "W1"), text="待核实的条件"), lookup,
                     reply(review("payment", "W1"), text="依据账户作答"), deliver("查询完成"))
        self.assertEqual(r["answer"], "查询完成")
        self.assertEqual(self.api.call_count, 5)
        self.assertNotIn("handoff", self.fields(-2)["action"]["enum"])
        self.assertNotIn("transaction", self.fields(-2))
        self.assertIn("客户与商品查询", self.packet())
        self.assertNotIn("get_profile", self.fields()["queries"]["items"]["properties"]["tool"]["enum"])
        self.assertNotIn("待核实的条件", str(r))
        self.assertEqual([x["tool"] for x in self.db.trace(r["id"])["trace"]],
                         ["get_order", "search_policy", "get_profile"])

    def test_review_lookup_cannot_repeat_or_request_an_unauthorized_target(self):
        for tool, arg in (("get_order", self.oid), ("get_order", "99999"),
                          ("get_profile", "other"), ("create_ticket", "self")):
            with self.subTest(tool=tool, arg=arg):
                r = self.ask("核对 " + self.oid, plan(search("cancel"), dict(tool="get_order", argument=self.oid)),
                             reply(review("cancel", "W1"), text="未核对答复"),
                             step("review", verdict="lookup", reason="incomplete", text="",
                                  queries=[dict(tool=tool, argument=arg)]))
                self.assertEqual(len(self.db.trace(r["id"])["trace"]), 2)
                self.assertEqual(r["outcome"], "clarify")
                self.assertNotIn("未核对答复", str(r))
                self.assertEqual(self.api.call_count, 3)
        self.assertFalse(self.db.tickets())

    def test_multi_order_review_selects_fields_independently_of_draft(self):
        r = self.ask("检查 " + self.oid + " 和 99999",
                     plan(search("cancel"), dict(tool="get_order", argument=self.oid),
                          dict(tool="get_order", argument="99999")),
                     reply(review("cancel", "W1"), text="冗长草稿"),
                     step("review", verdict="deliver", reason="ok", columns=["结果"], text="部分无法核实"))
        self.assertEqual(r["answer"], "部分无法核实")
        self.assertIn("columns", self.fields())
        self.assertNotIn("冗长草稿", str(self.packet()) + str(r))

    def test_unanchored_or_conflicting_choice_cannot_generate_preview(self):
        q = "申请取消 " + self.oid + "，我误购了"
        for quote, chosen in (("编造的理由", "ordered by mistake"), (self.oid, "ordered by mistake"),
                              ("误购了", "no longer needed"), ("", "")):
            with self.subTest(quote=quote, chosen=chosen):
                r = self.ask(q, plan(search("cancel"), dict(tool="get_order", argument=self.oid),
                                    route="operation", forbid=False),
                             step("select_options", reason=dict(value=chosen, quote=quote)),
                             step("answer", action="propose", transaction=dict(
                                 action="cancel", order_id=self.oid, reason="ordered by mistake")))
                self.assertEqual(r["outcome"], "clarify")
                self.assertIn("取消原因", r["answer"])
                self.assertNotIn("编造的理由", str(r))
        self.assertFalse(self.db.rows("SELECT * FROM retail_quotes"))
