"""用零售会话验证断点、重试、交易原子性和预算。"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from fakeredis import FakeRedis

from harness.api import create_app
from harness.model import DeepSeek
from harness.runtime import Conflict, Run, usage
from harness.service import Service
from harness.store import Store
from tests.retail_helpers import customer
from tests.model_stub import answer, plan, step, without_write_flag


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "db" / "case.sqlite"
        self.client = Mock()
        self.api = self.client.chat.completions.create
        self.restart()
        self.owner, self.sid, self.oid, self.token = customer(self.db)
        self.q = "取消订单" + self.oid
        self.draft = step("answer", action="propose", transaction=dict(
            action="cancel", order_id=self.oid, reason="ordered by mistake"))
        self.plan = plan(("get_order", self.oid), branch="operation")

    def restart(self):
        self.db = Store(self.path)
        self.addCleanup(self.db.db.close)
        self.svc = Service(self.db, DeepSeek(self.client))

    def ask(self, key="first", progress=None):
        return self.svc.chat(self.owner, self.sid, self.q, progress, request_id=key)

    def test_missing_restriction_allows_only_a_preview_until_explicit_ui_confirmation(self):
        self.api.side_effect = [without_write_flag(self.plan), self.draft]
        api = TestClient(create_app(self.svc))
        self.addCleanup(api.close)
        api.headers["X-Customer-Token"] = self.token
        body = dict(session_id=self.sid, question="我下错单了，" + self.q, request_id="preview")
        result = api.post("/api/chat", json=body).json()
        self.assertEqual(result["transaction_status"], "awaiting_confirmation")
        self.assertEqual(result, api.post("/api/chat", json=body).json())
        self.assertEqual(self.api.call_count, 2)
        self.assertFalse(self.db.refunds())
        self.assertFalse(self.db.rows("SELECT id FROM retail_events"))
        self.assertEqual(self.db.rows("SELECT state FROM retail_quotes"), [{"state": "pending"}])
        self.assertEqual(api.get("/api/retail/orders/" + self.oid).json()["状态"], "待处理")
        url = "/api/retail/proposals/" + result["proposal"]["id"] + "/confirm"
        self.assertEqual(api.post(url, json={"accepted": "true"}).status_code, 422)
        receipt = api.post(url, json={"accepted": True})
        self.assertEqual(receipt.status_code, 200)
        self.assertEqual(receipt.json(), api.post(url, json={"accepted": True}).json())
        self.assertEqual(len(self.db.refunds()), 1)
        self.assertEqual(len(self.db.rows("SELECT id FROM retail_events")), 1)

    def test_missing_restriction_allows_verified_ticket_once_across_restart(self):
        self.api.side_effect = [without_write_flag(plan(branch="support")), answer("", action="handoff")]
        self.q = "请把我的配送问题登记给人工客服"
        def interrupt(label):
            if label == "对照原话纠漏并回答":
                raise TimeoutError
        with self.assertRaises(TimeoutError):
            self.ask(progress=interrupt)
        self.assertFalse(self.db.tickets())
        self.db.db.close()
        self.restart()
        r = self.ask()
        self.assertEqual(r["outcome"], "handoff")
        self.assertEqual(self.ask(), r)
        self.assertEqual(self.api.call_count, 2)
        self.assertEqual(self.db.rows("SELECT id, owner, sid FROM tickets"),
                         [dict(id=r["ticket"], owner=self.owner, sid=self.sid)])
        self.assertFalse(self.db.rows("SELECT id FROM retail_quotes"))

    def test_session_revocation_after_answer_blocks_both_submission_nodes(self):
        def revoke(label):
            if label == "对照原话纠漏并回答":
                with self.db.transaction() as db:
                    db.execute("DELETE FROM retail_sessions WHERE sid=?", (self.sid,))
        for branch in ("operation", "support"):
            with self.subTest(branch=branch):
                self.owner, self.sid, self.oid, self.token = customer(self.db)
                if branch == "operation":
                    self.api.side_effect = [without_write_flag(self.plan), self.draft]
                else:
                    self.q = "请转人工"
                    self.api.side_effect = [without_write_flag(plan(branch="support")),
                                            answer("失效会话答复", action="handoff")]
                r = self.ask(key=branch, progress=revoke)
                self.assertNotIn("失效会话答复", r["answer"])
                self.assertEqual(r["transaction_status"], "not_submitted")
                self.assertFalse(r["ticket"])
                self.assertFalse(self.db.rows("SELECT id FROM retail_quotes"))
                self.assertFalse(self.db.tickets())
                self.assertFalse(self.db.refunds())

    def test_proposal_survives_restart_without_second_model_call_or_write(self):
        self.api.side_effect = [self.plan, self.draft]
        def stop(label):
            if label == "核对办理明细":
                raise ConnectionError("private detail")
        with self.assertRaises(ConnectionError):
            self.ask(progress=stop)
        self.db.db.close()
        self.restart()
        result = self.ask()
        self.assertEqual(result,self.ask())
        self.assertEqual(result["attempt"],2)
        self.assertEqual(self.api.call_count,2)
        self.assertEqual(result["transaction_status"],"awaiting_confirmation")
        self.assertNotIn("private detail",str(self.db.trace(result["id"])))
        self.assertEqual(self.db.stats()["recovery"]["recovered"],1)
        self.assertEqual(self.db.rows("SELECT id FROM retail_quotes"),[{"id":result["proposal"]["id"]}])
        self.assertFalse(self.db.refunds())

    def test_proposal_and_checkpoint_roll_back_together(self):
        self.api.side_effect = [self.plan,self.draft]
        original = Run.checkpoint
        def interrupt(run, db, turn, result=None):
            original(run, db, turn, result)
            if turn.execution.retail_quote:
                raise OSError("模拟落盘异常")
        with patch.object(Run,"checkpoint",interrupt), self.assertRaises(OSError):
            self.ask()
        self.assertFalse(self.db.rows("SELECT id FROM retail_quotes"))
        self.assertEqual(self.ask()["outcome"],"confirm")
        self.assertEqual(self.api.call_count,2)
        self.assertFalse(self.db.refunds())

    def test_ticket_receipt_and_checkpoint_roll_back_together(self):
        self.api.side_effect = [plan(),answer("",action="handoff")]
        with patch("harness.quality.AfterSalesRepository.customer_case",return_value=None), self.assertRaises(RuntimeError):
            self.ask()
        self.assertFalse(self.db.tickets())
        result = self.ask()
        self.assertEqual(result["outcome"],"handoff")
        self.assertEqual(result,self.ask())
        self.assertEqual(len(self.db.tickets()),1)
        self.assertEqual(self.api.call_count,2)

    def test_newer_request_invalidates_unfinished_execution(self):
        self.api.side_effect = [self.plan,plan(),answer("已核实")]
        with self.assertRaises(TimeoutError):
            self.ask(progress=Mock(side_effect=TimeoutError))
        self.ask("other")
        with self.assertRaises(Conflict):
            self.ask()
        self.assertFalse(self.db.rows("SELECT id FROM retail_quotes"))

    def test_reject_corrupt_checkpoint_without_replaying_model(self):
        self.api.side_effect = [self.plan]
        with self.assertRaises(TimeoutError):
            self.ask(progress=Mock(side_effect=TimeoutError))
        with self.db.transaction() as db:
            db.execute("UPDATE runs SET snapshot=?", (json.dumps({"schema":2,"execution":{"next_node":"compliance"}}),))
        with self.assertRaises(Conflict):
            self.ask()
        self.assertEqual(self.api.call_count,1)

    def test_missing_audit_never_discards_checkpoint_evidence(self):
        self.api.side_effect = [self.plan, self.draft]
        def stop(label):
            if label == "调度查询与补查":
                raise TimeoutError
        with self.assertRaises(TimeoutError):
            self.ask(progress=stop)
        with self.db.transaction() as db:
            db.execute("DELETE FROM run_traces")
        with patch("harness.retail_data.read",side_effect=AssertionError):
            r = self.ask()
        self.assertEqual(r["outcome"],"confirm")
        self.assertTrue(any(e["stage"]=="audit_gap" for e in r["inference"]))
        self.assertFalse(self.db.refunds())

    def test_request_key_scoped_to_identity_session_and_question(self):
        self.db.cache = FakeRedis()
        api = self.enterContext(TestClient(create_app(Service(self.db), "admin")))
        body = dict(session_id=self.sid, request_id="id1", question=self.oid)
        self.assertEqual(api.post("/api/chat", json=body).status_code,401)
        api.headers["X-Customer-Token"] = self.token
        result = api.post("/api/chat", json=body).json()
        self.assertIn(self.oid,result["answer"])
        self.assertTrue(self.db.cache.dbsize())
        self.assertEqual(api.post("/api/chat", json=body).json(),result)
        self.assertEqual(api.post("/api/chat", json=body|dict(question="其他")).status_code,409)
        _, sid, _, token = customer(self.db)
        api.headers["X-Customer-Token"] = token
        self.assertEqual(api.post("/api/chat",json=body).status_code,403)
        self.assertEqual(api.get("/api/turns/"+result["id"]+"?session_id="+sid).status_code,404)
        self.assertEqual(api.get("/api/refunds").status_code,403)
        self.assertFalse(any("continuous" in path or "improvement" in path for path in api.get("/openapi.json").json()["paths"]))

    def test_tool_step_token_and_cost_limits(self):
        self.api.side_effect = [plan(("get_order",self.oid),("get_profile","self")),answer("已核实"),self.plan]
        with patch.dict(os.environ, HARNESS_MAX_TOOLS="1"):
            self.assertEqual(len(self.db.trace(self.ask()["id"])["trace"]),1)
        with patch.dict(os.environ, HARNESS_MAX_STEPS="1"):
            self.assertEqual(self.ask("short")["outcome"],"blocked")
        with patch.dict(os.environ, HARNESS_TOKEN_BUDGET="40"):
            self.assertTrue(self.ask("budget")["degraded"])
        self.assertEqual(self.api.call_count,3)
        self.assertFalse(self.db.refunds() or self.db.tickets())
        with patch.dict(os.environ, HARNESS_INPUT_CNY_PER_M="1", HARNESS_OUTPUT_CNY_PER_M="2"):
            self.assertEqual(usage([dict(request=True,input_tokens=100,output_tokens=30)])["cost_cny"],.00016)
            self.assertIsNone(usage([dict(request=True)])["cost_cny"])


    def test_stream_trace_feedback_and_logout(self):
        api = self.enterContext(TestClient(create_app(Service(self.db), "staff")))
        self.assertIn('/retail.js', api.get('/').text)
        self.assertEqual(api.get('/retail.js').status_code, 200)
        api.headers["X-Customer-Token"] = self.token
        body = dict(session_id=self.sid, question=self.oid, request_id="stream")
        response = api.post("/api/stream", json=body)
        self.assertEqual(response.status_code, 200)
        events = [event.splitlines() for event in response.text.strip().split("\n\n")]
        self.assertEqual(events[-1][0], "event: done")
        result = json.loads(events[-1][1].removeprefix("data: "))
        text = "".join(json.loads(data.removeprefix("data: ")) for name, data in events if name == "event: delta")
        self.assertIn(self.oid, text)
        self.assertEqual(text, result["answer"])
        self.assertEqual(api.post("/api/chat", json=body).json(), result)
        url = "/api/turns/" + result["id"]
        self.assertEqual(api.get(url, params={"session_id": self.sid}).status_code, 200)
        feedback = dict(session_id=self.sid, helpful=True)
        self.assertEqual(api.post(url + "/feedback", json=feedback).status_code, 200)
        self.assertEqual(api.post("/api/retail/logout").status_code, 200)
        self.assertEqual(api.post("/api/stream", json=body).status_code, 401)

    def test_restored_proposal_still_requires_permission(self):
        self.api.side_effect = [self.plan, self.draft]
        def stop(label):
            if label == "对照原话纠漏并回答":
                raise TimeoutError
        with self.assertRaises(TimeoutError):
            self.ask(progress=stop)
        with self.db.transaction() as db:
            data = json.loads(db.execute("SELECT snapshot FROM runs").fetchone()[0])
            self.assertEqual(data["execution"]["next_node"], "retail_proposal")
            data["execution"]["allow_proposal"] = False
            db.execute("UPDATE runs SET snapshot=?", (json.dumps(data),))
        self.assertEqual(self.ask()["outcome"], "clarify")
        self.assertFalse(self.db.rows("SELECT id FROM retail_quotes"))
        self.assertFalse(self.db.refunds())
