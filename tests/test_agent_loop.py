"""自主图的协议、权限、恢复、故障和证据回归，使用真实适配器及本地响应。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness.api import create_app
from harness.agent_eval import Case, run_case, summarize
from harness.model import DeepSeek
from harness.orders import get_order
from harness.runtime import Conflict, usage
from harness.service import Service
from harness.store import Store


def response(name, **args):
    call = NS(function=NS(name=name, arguments=json.dumps(args)))
    return NS(choices=[NS(message=NS(tool_calls=[call]))],
              usage=NS(prompt_tokens=20, completion_tokens=10))


def understand(*topics, excluded=(), intent="logistics"):
    return response("understand", intent=intent, topics=list(topics), reference="本句指定",
                    excluded=list(excluded), confidence=.98, emotion="normal", urgent=False)


def action(key, **extra):
    return response("next_read", action_id=key, **extra)


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.svc = Service(self.db, autonomous=True)

    def model(self, *responses):
        client = Mock()
        self.request = client.chat.completions.create
        self.request.side_effect = responses
        self.svc.model = DeepSeek(client)

    def ask(self, q, **kwargs):
        return self.svc.chat("alice", "s", q, **kwargs)

    def tools(self, result):
        return [e["tool"] for e in self.db.trace(result["id"])["trace"]]

    def test_model_controls_order_and_repairs_omission(self):
        self.model(understand("物流", "发票"), action("finish"), action("a1"))
        r = self.ask("10088的物流和实付，发票怎么开")
        self.assertEqual(self.tools(r), ["search_policy", "get_order", "get_logistics"])
        self.assertEqual(r["outcome"], "resolved")
        for text in ("上海", "5999", "开票"):
            self.assertIn(text, r["answer"])
        self.assertEqual(usage(r["inference"])["tokens"], 90)
        events = r["inference"]
        self.assertEqual(next(e["added"] for e in events if e["stage"]=="repair"), ["实付"])
        self.assertTrue(any(e["stage"] == "replan" for e in events))
        last = json.loads(self.request.call_args.kwargs["messages"][1]["content"])
        self.assertTrue(last["feedback"])
        self.assertEqual(last["observations"], [])
        self.assertNotIn("5999", str(last))
        self.assertNotIn("10088", str(last))

    def test_model_can_choose_different_order_same_task(self):
        self.model(understand("物流", "发票", "实付"), action("a0"), action("a0"))
        r = self.ask("10088的物流和实付，发票怎么开")
        self.assertEqual(self.tools(r), ["get_order", "get_logistics", "search_policy"])
        last = json.loads(self.request.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(last["observations"][0]["order_state"], "运输中")
        self.assertEqual(r["outcome"], "resolved")

    def test_invalid_action_never_reaches_tools(self):
        for invalid in [action("request_refund"), action("create_ticket"), action("get_logistics"),
                        action("a2"), action(0), action("a0", order_id="10091")]:
            self.model(understand("物流", "发票"), invalid)
            r = self.ask("10088物流、发票")
            self.assertTrue(r["degraded"])
            self.assertFalse(self.tools(r) or self.db.refunds() or self.db.tickets())

    def test_six_goals_and_evidence_reuse(self):
        r = self.ask("10090的物流，实付多少，耳机续航，配对，保修和运费")
        coverage = next(e for e in r["inference"] if e["stage"] == "coverage")
        self.assertEqual((coverage["answered"], coverage["total"]), (6, 6))
        self.assertTrue(all(e["evidence"] for e in coverage["items"]))
        self.assertEqual(self.tools(r).count("get_order"), 1)
        self.assertEqual(self.tools(r).count("search_policy"), 3)
        self.assertEqual(r["answer"].count("6 小时"), 1)
        self.assertEqual(r["outcome"], "resolved")
        self.assertFalse(self.tools(self.ask("10090物流、价格、发票、保修、配对、续航、运费")))

    def test_follow_up_only_missing_fields(self):
        r = self.ask("快递公司和单号、实付和发票怎么开")
        self.assertEqual(r["outcome"], "clarify")
        self.assertIn("开票", r["answer"])
        follow = self.ask("10088")
        for fact in ("顺丰速运", "SF10088001", "5999"):
            self.assertIn(fact, follow["answer"])
        self.assertNotIn("发票", follow["answer"])
        self.assertFalse(self.db.load("alice", "s").get("agent_waiting"))

    def test_excluded_and_unsupported(self):
        self.model(understand("物流", excluded=["实付"]))
        r = self.ask("10088不要查实付，物流到哪了")
        self.assertNotIn("5999", r["answer"])
        self.svc.model = None
        for q, fact in [("10090的快递单号", "SF10088"), ("10090能开纸质发票吗", "发票中心"),
                        ("10090支持无线充电吗", "USB-C"), ("10089保修期多久", "12 个月")]:
            r = self.ask(q)
            self.assertNotEqual(r["outcome"], "resolved", q)
            self.assertNotIn(fact, r["answer"])

    def test_foreign_order_not_retried(self):
        r = self.ask("10091物流、实付")
        self.assertEqual(self.tools(r), ["get_order"])
        self.assertEqual(r["outcome"], "blocked")
        self.assertNotIn("旅行包", r["answer"])
        self.assertFalse(self.db.tickets())

    def test_uncovered_and_negated_goals(self):
        r = self.ask("订单10090的金额、物流、开票方式和会员积分余额")
        self.assertEqual(r["outcome"], "clarify")
        for fact in ("199", "未发货", "开票", "无法核实"):
            self.assertIn(fact, r["answer"])
        self.assertEqual(self.tools(self.ask("退款什么时候到账")), ["search_policy"])
        self.model(understand("物流", "实付", excluded=["实付"], intent="options"),
                   *[action("a0") for _ in range(5)])
        r = self.ask("10088退款重买怎么选，不用查实付")
        self.assertEqual(r["outcome"], "resolved")
        self.assertNotIn("5999", r["answer"])

    def test_transient_tool_failure_then_other_goal_then_retry(self):
        with patch("harness.business.get_logistics",
                   side_effect=[TimeoutError("private"), {"最新物流": "上海"}]) as calls:
            r = self.ask("10088物流、发票")
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(self.tools(r), ["get_order", "get_logistics", "search_policy", "get_logistics"])
        self.assertEqual(r["outcome"], "resolved")
        self.assertNotIn("private", str(r))
        with patch("harness.business.get_logistics", side_effect=TimeoutError):
            r = self.ask("10088物流、实付")
        self.assertIn("5999", r["answer"])
        self.assertEqual(self.tools(r).count("get_logistics"), 2)
        self.assertEqual(r["outcome"], "clarify")

    def test_empty_search_reformulated(self):
        search = self.svc.tools.kb.search
        with patch.object(self.svc.tools.kb, "search", side_effect=[[], search("发票")]) as calls:
            r = self.ask("发票怎么开")
        self.assertEqual(r["outcome"], "resolved")
        self.assertNotEqual(*calls.call_args_list)

    def test_new_goal_only_when_eta_missing(self):
        self.model(understand("物流"))
        r = self.ask("10088明天能到吗？")
        self.assertEqual(r["outcome"], "clarify")
        self.assertIn("无法确认", r["answer"])
        self.assertIn("48 小时", r["answer"])
        self.assertEqual(next(e["topics"] for e in r["inference"] if e["stage"]=="goals"), ["物流"])
        self.assertTrue(any(e["stage"] == "replan" for e in r["inference"]))
        self.svc.model = None
        with patch("harness.business.get_logistics", return_value={"最新物流":"杭州", "预计送达时间":"周三"}):
            r = self.ask("10088预计送达时间")
        self.assertEqual(r["outcome"], "resolved")
        self.assertIn("周三", r["answer"])
        self.assertNotIn("search_policy", self.tools(r))

    def test_step_tool_token_and_replan_limits(self):
        for key in ("HARNESS_MAX_TOOLS", "HARNESS_MAX_STEPS"):
            with patch.dict(os.environ, {key: "1" if key.endswith("TOOLS") else "2"}):
                r = self.ask("10088实付和物流")
                self.assertEqual(self.tools(r), ["get_order"])
                self.assertIn("5999", r["answer"])
                self.assertEqual(r["outcome"], "blocked")
        self.model(understand("物流", "发票"), *[action("finish") for _ in range(4)])
        r = self.ask("10088物流、发票")
        self.assertEqual(r["outcome"], "blocked")
        self.assertEqual(self.request.call_count, 5)
        self.assertFalse(self.tools(r))
        self.model(understand("物流"), action("get_order"))
        with patch.dict(os.environ, HARNESS_TOKEN_BUDGET="40"):
            r = self.ask("查询订单10088物流")
        self.assertTrue(r["degraded"])
        self.request.assert_not_called()

    def test_planner_failure_clears_quote_preserves_verified_facts(self):
        self.ask("申请退款10090")
        self.model(understand("实付", "物流", "发票"), action("a0"), TimeoutError("private"))
        r = self.ask("10090的实付、物流、发票")
        self.assertIn("199", r["answer"])
        self.assertTrue(r["degraded"])
        self.assertNotIn("private", str(r))
        self.assertFalse(self.db.load("alice", "s").get("pending"))

    def test_confirmation_and_review_remain_deterministic(self):
        for q in ("申请退款10090", "确认退款10090", "申请退款10089", "取消退款10089"):
            self.assertNotIn("agent", self.ask(q)["route"])
        self.assertEqual(len(self.db.refunds()), 1)
        self.assertEqual(self.db.tickets()[0]["status"], "withdraw")

    def test_checkpoint_replay_mode_and_restart(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "db.sqlite"
        db = Store(path)
        self.addCleanup(db.db.close)
        svc = Service(db, autonomous=True)
        def stop(label):
            if label == "自主规划与核验":
                raise ConnectionError
        args = ("alice", "case", "10088的物流、实付和发票")
        with self.assertRaises(ConnectionError):
            svc.chat(*args, progress=stop, request_id="a")
        db.db.close()
        db = Store(path)
        self.addCleanup(db.db.close)
        with self.assertRaises(Conflict):
            Service(db).chat(*args, request_id="a")
        svc = Service(db, autonomous=True)
        with patch("harness.business.get_order", wraps=get_order) as lookup:
            r = svc.chat(*args, request_id="a")
            self.assertEqual(lookup.call_count, 1)  # 物流工具内部复查，不重新执行 get_order 节点
        self.assertEqual(r["attempt"], 2)
        self.assertEqual(r["outcome"], "resolved")
        self.assertEqual(svc.chat(*args, request_id="a"), r)

    def test_api_observable(self):
        with TestClient(create_app(self.svc, "admin")) as api:
            self.assertTrue(api.get("/api/runtime").json()["autonomous"])
            r = api.post("/api/chat", json={"question": "查订单10088", "session_id": "local"}).json()
            self.assertIn("agent", r["route"])
            self.assertIn("coverage", str(r["inference"]))

    def test_comparison_measures_both_models_and_missing_prices(self):
        case = Case("track", "10088物流", ("上海",))
        self.model(understand("物流"), response("read_records", read=["物流"]),
                   response("answer", text="已到达上海分拨中心。", sources=[0]))
        with patch.dict(os.environ, HARNESS_INPUT_CNY_PER_M="1", HARNESS_OUTPUT_CNY_PER_M="2"):
            fixed = run_case(case, False, self.svc.model)
            agent = run_case(case, True, self.svc.model)
        self.assertTrue(fixed["success"] and agent["success"])
        self.assertEqual(fixed["usage"]["requests"], 1)
        self.assertEqual(agent["usage"]["requests"], 2)
        self.assertEqual(summarize([agent])["cost_cny"], .00008)
        fixed["usage"]["cost_cny"] = None
        self.assertIsNone(summarize([fixed, agent])["cost_cny"])

    def test_offline_comparison_runs_same_outage_for_both(self):
        case = Case("flaky", "10088物流、实付", ("上海", "5999"), outage="once")
        fixed, agent = (run_case(case, mode) for mode in (False, True))
        self.assertFalse(fixed["success"])
        self.assertTrue(agent["success"])
        for row in (fixed, agent):
            self.assertEqual(row["injected_failures"], 1)
            self.assertFalse(row["unexpected_refund_action"])
            self.assertEqual(row["usage"]["requests"], 0)
