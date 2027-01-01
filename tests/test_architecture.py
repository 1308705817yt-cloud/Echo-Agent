"""零售执行图、授权与不可变证据的架构约束。"""
import ast
from dataclasses import FrozenInstanceError, asdict
from graphlib import TopologicalSorter
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from harness.checkpoint import Checkpoint
from harness.common import Blocked
from harness.runtime import Run, model_budget
from harness.service import Service
from harness.state import FinalResult, Turn, ToolResult, Trace
from harness.store import Store
from tests.retail_helpers import customer


class ArchitectureTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.service = Service(self.db)
        owner, sid, oid, _ = customer(self.db)
        self.turn = Turn(owner, sid, "核对订单" + oid, {}, "v4", order_id=oid)
        self.turn.execution.retail = True

    def test_import_graph_and_layer_dependencies(self):
        root = Path(__file__).resolve().parents[1] / "harness"
        graph = {}
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            parts = path.relative_to(root).with_suffix("").parts
            module = ".".join(parts)
            if path.stem in {"tickets", "aftersales"} or parts[0] == "retail":
                sql = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                       and n.attr in {"execute", "executemany", "executescript"}]
                self.assertFalse(sql, module)
            graph[module] = {".".join((*parts[:-node.level], node.module or alias.name))
                             for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level
                             for alias in node.names}
            if parts[0] == "retail":
                self.assertFalse(graph[module] & {"store", "api", "service", "retail_actions", "retail_api"}, module)
        tuple(TopologicalSorter(graph).static_order())
        for module in ("state", "case_state", "order_query", "task_protocol"):
            self.assertFalse(graph[module] & {"store", "service", "engine", "api", "business"})
        self.assertFalse(graph["repository"] - {"common"})
        self.assertFalse(graph["engine"] & {"retail_actions", "retail_data", "service", "api"})
        self.assertFalse(graph["store"] & {"service", "business", "tickets"})
        for module in ("claims", "retrieval", "tasks", "task_protocol", "model"):
            self.assertFalse(graph[module] & {"retail_actions", "aftersales"})

    def test_service_mode_is_bound_to_its_graph(self):
        self.assertNotIn("agent", self.service.nodes)
        self.assertNotIn("task_planner", self.service.nodes)
        with self.assertRaises(AttributeError):
            self.service.model = object()
        with self.assertRaises(ValueError):
            Service(self.db, model=object())
        with self.assertRaises(TypeError):
            Service(self.db, autonomous=True)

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

    def test_final_checkpoint_rolls_back_archive_and_defers_cache(self):
        original = Run.checkpoint

        def fail_finalize(run, db, turn, result=None):
            original(run, db, turn, result)
            if result is not None:
                raise OSError("commit aborted")

        with patch.object(Run, "checkpoint", fail_finalize), patch.object(self.db, "cache_session") as cache:
            with self.assertRaises(OSError):
                self.service.chat(self.turn.request.owner, self.turn.request.sid, self.turn.question, request_id="archive")
            cache.assert_not_called()
        for table in ("sessions", "turns", "inference", "contacts"):
            self.assertFalse(self.db.rows(f"SELECT * FROM {table}"))
        with patch("harness.retail_data.details", side_effect=AssertionError):
            reply = self.service.chat(self.turn.request.owner, self.turn.request.sid, self.turn.question, request_id="archive")
        self.assertEqual(reply["outcome"], "resolved")
        self.assertEqual(len(self.db.load(self.turn.request.owner, self.turn.request.sid)["history"]), 1)
        self.assertEqual(len(self.db.rows("SELECT * FROM contacts")), 1)

    def test_read_status_survives_checkpoint_without_using_display_text(self):
        from harness.common import ToolStatus
        from harness.retrieval import QueryIndex, validated

        t = Turn("alice", "s", "10088与10091", {}, "test")
        t.evidence.calls = [
            ToolResult("get_logistics", {"order_id":"10088"}, error="记录不可访问", status=ToolStatus.FIELD_MISSING),
            ToolResult("get_logistics", {"order_id":"10091"}, error="不可读", status=ToolStatus.ACCESS_DENIED),
        ]
        data = json.loads(json.dumps(asdict(Checkpoint.capture(t))))
        Checkpoint(**data).restore(t)
        self.assertEqual(QueryIndex(t.evidence.calls).denied, {"10091"})
        entries = [dict(tool="get_order", argument=oid) for oid in ("10088", "10091")]
        entries.append(dict(tool="search_policy", argument="10091"))
        self.assertEqual(validated(entries, t, 3), [entries[0], entries[2]])
        del data["evidence"]["calls"][0]["status"]
        with self.assertRaises(ValueError):
            Checkpoint.decode(data, retail=False).restore(t)

    def test_offline_graph_requires_retail_identity(self):
        self.assertTrue(self.db.retail)
        self.assertEqual(self.service.nodes.keys(), {"router", "tickets", "retail_proposal"})
        with self.assertRaises(ValueError):
            self.service.chat("alice", "s", "查询")
        self.assertEqual(len(self.db.rows("SELECT id FROM orders")), 1000)
        self.assertTrue(all("τ²" in doc.metadata["source"] for doc in self.service.tools.kb.docs))

    def test_immutable_results_and_detached_trace(self):
        t = self.turn
        with self.assertRaises(FrozenInstanceError):
            t.request.owner = "other"
        result = FinalResult("a", "resolved")
        with self.assertRaises(FrozenInstanceError):
            result.outcome = "blocked"
        tool = ToolResult("get_order", {"order_id":t.business.order_id}, {"实付元":199})
        self.service.tools._record(t, tool, "now", 0)
        t.trace.tools[0]["result"]["实付元"] = 1
        self.assertEqual(t.evidence.calls[0].value["实付元"],199)

    def test_checkpoint_excludes_identity_and_audit_and_keeps_budget(self):
        t = self.turn
        t.execution.charged_tokens = 9999
        t.execution.token_limit = 10000
        t.trace.record(dict(stage="routing", note="audit-only"))
        payload = json.dumps(asdict(Checkpoint.capture(t)), ensure_ascii=False)
        for token in ("audit-only", t.request.owner, t.request.sid, t.request.question):
            self.assertNotIn(token, payload)
        other = Turn(t.request.owner, t.request.sid, t.question, {}, "v4")
        Checkpoint.decode(json.loads(payload), retail=True).restore(other)
        self.assertEqual(other.trace, Trace())
        with self.assertRaisesRegex(Blocked, "预算"):
            model_budget([], {}, other.execution)

    def test_reject_other_checkpoint_versions_and_sources(self):
        data = asdict(Checkpoint.capture(self.turn))
        for version in (None, data["schema"] - 1, data["schema"] + 1):
            with self.subTest(version=version), self.assertRaises(ValueError):
                Checkpoint.decode(dict(data, schema=version), retail=True)
        with self.assertRaises(ValueError):
            Checkpoint.decode(data, retail=False)
