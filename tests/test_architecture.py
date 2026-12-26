"""契约与依赖方向。用状态和事务不变量约束重构，不依赖客服问句命中率。"""
import ast
from dataclasses import FrozenInstanceError, asdict
from graphlib import TopologicalSorter
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from harness.binding import bind
from harness.checkpoint import Checkpoint
from harness.common import Blocked
from harness.model import Understanding
from harness.policy import authorize_refund
from harness.research import build_plan
from harness.router import route
from harness.runtime import Run, model_budget
from harness.service import Service
from harness.state import ExecutionPlan, Evidence, FinalResult, ToolResult, Trace, Turn
from harness.store import Store
from harness.verification import VerificationInput, verify


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.service = Service(self.db)
        self.turn = Turn("alice", "s", "确认退款10090", {}, "v4", order_id="10090")

    def test_import_graph_and_layer_dependencies(self):
        root = Path(__file__).resolve().parents[1] / "harness"
        graph = {}
        for path in root.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if path.stem in {"tickets", "aftersales"}:
                sql = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                       and n.attr in {"execute", "executemany", "executescript"}]
                self.assertFalse(sql, path.stem)
            if path.stem in {"router", "interpretation", "goals", "research", "policy", "response",
                             "tickets", "verification", "read_tools", "planner", "learning", "store"}:
                self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr in {"business", "execution", "trace"}
                                     for n in ast.walk(tree)), path.stem)
            graph[path.stem] = {node.module or alias.name for node in ast.walk(tree)
                                if isinstance(node, ast.ImportFrom) and node.level
                                for alias in node.names}
        tuple(TopologicalSorter(graph).static_order())
        for module in ("policy", "verification", "response", "planner", "state"):
            self.assertFalse(graph[module] & {"store", "service", "engine", "api", "business", "read_tools"})
        self.assertFalse(graph["repository"] - {"common"})
        self.assertFalse(graph["router"] & {"service", "store", "business", "engine", "repository"})
        self.assertFalse(graph["policy"] & {"orders", "aftersales", "tickets"})
        self.assertFalse(graph["agent_loop"] & {"response", "store"})
        self.assertFalse(graph["engine"] & {"orders", "aftersales", "tickets", "policy", "response"})
        self.assertFalse(graph["store"] & {"policy", "tickets", "aftersales", "router"})

    def test_binding_and_planning_do_not_consume_session(self):
        memory = dict(order_id="10089", recent_orders=["10089", "10088"],
                      awaiting_reads=["get_order"], agent_waiting=["物流"], agent_fields={"eta": True},
                      pending={"order_id": "10089", "cents": 99})
        before = json.dumps(memory)
        query = bind("10090", memory)
        decision = route(query, None, self.turn.model_context)
        plan = build_plan(query, decision, self.turn.trace.record, fixed=False)
        self.assertEqual(json.dumps(memory), before)
        self.assertEqual(plan.read_topics, ("物流",))
        self.assertEqual(plan.fields, ("eta",))
        self.assertEqual(decision.order_id, "10090")
        self.assertIsNone(decision.topics)
        with self.assertRaises(FrozenInstanceError):
            decision.intent = "refund"
        with self.assertRaises(FrozenInstanceError):
            plan.intent = "refund"
        memory["agent_waiting"].append("实付")
        self.assertEqual(query.resume, ("物流",))

    def test_model_context_has_only_metering_and_audit(self):
        context = self.turn.model_context
        self.assertFalse(hasattr(context, "execution") or hasattr(context, "trace"))
        before = context.remaining()
        context.charge(100, 42)
        self.assertEqual(context.remaining(), before - 100)
        with self.assertRaises(ValueError):
            context.charge(-100, 0)
        self.assertEqual(self.turn.execution.reported_tokens, 42)
        self.assertEqual(self.turn.execution.next_node, "router")

    def test_policy_verification_and_response_inputs_are_detached(self):
        t = self.turn
        t.plan = ExecutionPlan(intent="refund")
        row = self.service.tools.call(t, "get_order", order_id="10090")
        entry = t.evidence.calls[0]
        row["实付分"] = 1
        policy = t.policy_input()
        response = t.response_input()
        check = VerificationInput(t.query, t.business.order_id, t.plan, t.evidence)
        for view in (policy, response, check):
            self.assertFalse(hasattr(view, "business") or hasattr(view, "execution"))
        self.assertFalse(hasattr(response, "request") or hasattr(response, "quote_cents"))
        policy.calls[0].value["实付分"] = 2
        response.order["实付分"] = 3
        check.evidence.calls[0].value["实付分"] = 4
        self.assertEqual(entry.value["实付分"], 19900)

    def test_final_checkpoint_rolls_back_archive_and_defers_cache(self):
        original = Run.checkpoint

        def fail_finalize(run, db, turn, result=None):
            original(run, db, turn, result)
            if result is not None:
                raise OSError("commit aborted")

        with patch.object(Run, "checkpoint", fail_finalize), patch.object(self.db, "cache_session") as cache:
            with self.assertRaises(OSError):
                self.service.chat("alice", "s", "查订单10090", request_id="archive")
            cache.assert_not_called()
        for table in ("sessions", "turns", "inference", "contacts"):
            self.assertFalse(self.db.rows(f"SELECT * FROM {table}"))
        with patch.object(self.service.tools, "call", side_effect=AssertionError):
            reply = self.service.chat("alice", "s", "查订单10090", request_id="archive")
        self.assertEqual(reply["outcome"], "resolved")
        self.assertEqual(len(self.db.load("alice", "s")["history"]), 1)
        self.assertEqual(len(self.db.rows("SELECT * FROM contacts")), 1)

    def test_original_input_classification_and_result_are_immutable(self):
        t = self.turn
        t.execution.bound_question = "订单查询"
        self.assertEqual(t.request.question, "确认退款10090")
        with self.assertRaises(FrozenInstanceError):
            t.request.owner = "bob"
        choice = Understanding(intent="order", topics=["订单"], excluded=[], reference="最近一笔",
                               confidence=1.0, emotion="normal", urgent=False)
        with self.assertRaises(AttributeError):
            choice.topics.append("物流")
        result = FinalResult("a", "resolved")
        with self.assertRaises(FrozenInstanceError):
            result.outcome = "blocked"

    def test_trace_cannot_supply_approval_or_change_evidence(self):
        t = self.turn
        order = self.service.tools.call(t, "get_order", order_id="10090")
        t.trace.tools[0]["result"]["实付分"] = 1
        self.assertEqual(t.evidence.calls[0].value["实付分"], 19900)
        t.business.pending = dict(cents=19900, order_id="10090", until=1e12)
        t.trace.tools.extend([dict(tool=name, arguments={}, result=value) for name, value in (
            ("get_logistics", {}), ("search_policy", [{"source": "退款条件"}]),
            ("calculate_refund", {"eligible": True, "cents": 19900}))])
        with self.assertRaisesRegex(Blocked, "缺少退款检查"):
            authorize_refund(t.policy_input(), order, 19900)
        self.assertFalse(self.db.refunds())

    def test_verification_uses_only_plan_and_evidence_without_mutating_them(self):
        plan = ExecutionPlan(read_topics=["实付"], strategy="fixed")
        evidence = Evidence(calls=[ToolResult("get_order", {"order_id": "10090"}, {"价格": 199})],
                            observations=[dict(index=0, status="ok", tool="get_order", topic="")])
        context = VerificationInput("实付", "10090", plan, evidence)
        before = asdict(context)
        findings, available = verify(context)
        self.assertEqual(findings[0].status, "completed")
        self.assertFalse(available)
        self.assertEqual(asdict(context), before)

    def test_checkpoint_excludes_identity_and_audit_and_keeps_budget(self):
        t = self.turn
        t.execution.charged_tokens = 9999
        t.execution.token_limit = 10000
        t.trace.record(dict(stage="routing", charged_tokens=1, note="audit-only"))
        t.understanding = Understanding(intent="order", topics=["订单"], excluded=[], reference="最近一笔",
                                        confidence=1.0, emotion="normal", urgent=False)
        payload = json.dumps(asdict(Checkpoint.capture(t)), ensure_ascii=False)
        for token in ("audit-only", "确认退款10090", "alice", "inference", "trace"):
            self.assertNotIn(token, payload)
        other = Turn("alice", "s", t.question, {}, "v4")
        Checkpoint(**json.loads(payload)).restore(other)
        self.assertEqual(other.understanding, t.understanding)
        self.assertEqual(other.trace, Trace())
        with self.assertRaisesRegex(Blocked, "预算"):
            model_budget([], {}, other.execution)

    def test_interrupted_confirmation_resumes_without_trace(self):
        svc = self.service
        svc.chat("alice", "s", "申请退款10090", request_id="quote")
        def stop(label):
            if label == "核对订单":
                raise ConnectionError
        with self.assertRaises(ConnectionError):
            svc.chat("alice", "s", "确认退款10090", progress=stop, request_id="pay")
        row, = self.db.rows("SELECT * FROM runs WHERE request_id='pay'")
        snap = json.loads(row["snapshot"])
        self.assertEqual(snap["execution"]["next_node"], "compliance")
        self.assertEqual(len(snap["evidence"]["calls"]), 2)
        with self.db.transaction() as db:
            db.execute("DELETE FROM run_traces WHERE turn_id=?", (row["turn_id"],))
        with patch.object(Trace, "record"), patch.object(Trace, "tool"):
            result = svc.chat("alice", "s", "确认退款10090", request_id="pay")
        self.assertEqual(result["outcome"], "resolved")
        self.assertEqual(len(self.db.refunds()), 1)
        self.assertEqual(svc.chat("alice", "s", "确认退款10090", request_id="pay"), result)
        self.assertFalse(self.db.rows("SELECT * FROM run_traces"))

    def test_corrupt_audit_does_not_change_finalized_result(self):
        with patch.object(self.db, "save", side_effect=ConnectionError), self.assertRaises(ConnectionError):
            self.service.chat("alice", "s", "查订单10090", request_id="audit")
        row, = self.db.rows("SELECT snapshot FROM runs WHERE request_id='audit'")
        snapshot = json.loads(row["snapshot"])
        self.assertTrue(snapshot["evidence"]["facts"])
        self.assertNotIn("read_reply", snapshot["execution"])
        with self.db.transaction() as db:
            db.execute("UPDATE run_traces SET tools='broken', events='[null]'")
        with patch.object(self.service.tools, "call", side_effect=AssertionError):
            result = self.service.chat("alice", "s", "查订单10090", request_id="audit")
        self.assertEqual(result["answer"], snapshot["result"]["answer"])
        self.assertEqual({e["section"] for e in result["inference"] if e["stage"] == "audit_gap"},
                         {"tools", "events"})

    def test_existing_dialogue_checkpoint_ignores_retired_fields(self):
        t = self.turn
        t.plan = ExecutionPlan(intent="faq", strategy="dialogue")
        t.execution.next_node = "lookup"
        t.execution.inquiries = [dict(need=[], search=["信息"], read=["物流"])]
        snapshot = Checkpoint.capture(t)
        snapshot.plan.update(catalog=[], requests=["咨询"])
        self.assertNotIn("lookups", snapshot.execution)
        del snapshot.execution["inquiries"]
        snapshot.execution.update(prior_evidence=[], retained=[],
                                  lookups=[dict(topic="", query="信息"), dict(topic="物流", query="")])
        other = Turn("alice", "s", t.question, {}, "v4")
        snapshot.restore(other)
        self.assertEqual(other.plan, t.plan)
        self.assertEqual(other.execution, t.execution)
        # 过渡版本同时保存过两份查询，恢复时保留带缺口的完整批次。
        snapshot.execution["inquiries"] = [dict(need=["待查"], search=["信息"], read=["物流"])]
        snapshot.restore(other)
        self.assertEqual(other.execution.inquiries, snapshot.execution["inquiries"])
        snapshot.execution["next_node"] = "assess"
        with self.assertRaises(ValueError):
            snapshot.restore(other)

    def test_interrupted_audit_does_not_publish_obsolete_draft(self):
        t = self.turn
        t.plan = ExecutionPlan(intent="faq", strategy="dialogue")
        snapshot = Checkpoint.capture(t)
        del snapshot.execution["model_calls"]
        snapshot.execution.update(next_node="review_drafts", review_count=2, drafts=[{"text": "旧稿"}])
        snapshot.restore(t)
        self.assertEqual(t.execution.next_node, "converse")
        self.assertEqual(t.execution.model_calls, 2)
        self.assertNotIn("旧稿", str(Checkpoint.capture(t)))

    def test_legacy_completed_checkpoint_only_finalizes(self):
        svc = self.service
        with patch.object(self.db, "save", side_effect=ConnectionError), self.assertRaises(ConnectionError):
            svc.chat("alice", "s", "查订单10090", request_id="old")
        legacy = dict(route=["router", "orders"], intent="order", done=True, outcome="resolved",
                      answer="之前已核实", memory={}, trace=[], inference=[])
        with self.db.transaction() as db:
            db.execute("UPDATE runs SET snapshot=? WHERE request_id='old'", (json.dumps(legacy),))
        with patch.object(svc.tools, "call", side_effect=AssertionError):
            result = svc.chat("alice", "s", "查订单10090", request_id="old")
        self.assertEqual(result["answer"], "之前已核实")
