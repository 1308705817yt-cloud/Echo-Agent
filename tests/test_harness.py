import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fakeredis import FakeRedis
from fastapi.testclient import TestClient

from harness.api import create_app
from harness.business import Blocked, Turn
from harness.evaluate import audit, evaluate
from harness.model import DeepSeek
from harness.service import Service
from harness.store import Store


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.service = Service(self.db)

    def ask(self, text, sid="s", owner="alice"):
        return self.service.chat(owner, sid, text)

    def refunds(self):
        return self.db.rows("SELECT * FROM refunds")

    def test_regression(self):
        result = evaluate("v2")
        self.assertEqual(result["errors"]+result["misses"]+result["violations"], [])

    def test_audit_detects_wrong_order_and_excess(self):
        trace = [{"tool": "get_order", "arguments": {"order_id": "10090"},
                  "result": {"实付分": 19900}},
                 {"tool": "request_refund", "arguments": {"order_id": "10089", "cents": 50000},
                  "result": {}}]
        self.assertTrue(audit(trace))
        trace[-1]["arguments"]["order_id"] = "10090"
        self.assertTrue(audit(trace))

    def test_ownership_and_memory(self):
        self.ask("查订单10088")
        self.assertEqual(self.ask("查订单10091")["outcome"], "handoff")
        self.assertEqual(self.ask("看物流")["outcome"], "clarify")
        self.assertIn("旅行包", self.ask("查订单10091", owner="bob")["answer"])
        self.assertNotIn("旅行包", self.ask("查订单10091")["answer"])

    def test_missing_order_does_not_reveal_ownership(self):
        for oid in ("10091", "99999"):
            with self.subTest(oid=oid):
                result = self.ask("查询订单" + oid)
                self.assertEqual(result["outcome"], "handoff")
                trace = self.db.trace(result["id"])["trace"]
                self.assertEqual(trace[0]["error"], "订单不可访问")
                self.assertNotIn("result", trace[0])
                self.assertNotIn("order_id", self.db.load("alice", "s"))

    def test_logistics_tracks_selected_order(self):
        for oid, number in (("10088", "SF10088001"), ("10089", "JD10089001")):
            with self.subTest(oid=oid):
                self.ask("查订单" + oid)
                result = self.ask("它到哪了")
                trace = self.db.trace(result["id"])["trace"]
                self.assertEqual([e["tool"] for e in trace], ["get_order", "get_logistics"])
                self.assertEqual(trace[1]["result"]["快递单号"], number)
                self.assertTrue(all(e["arguments"]["order_id"] == oid for e in trace))

    def test_window_and_profile(self):
        self.ask("以后简洁回复")
        self.ask("查订单10088")
        for _ in range(5):
            self.ask("你好")
        self.assertEqual(len(self.db.load("alice", "s")["history"]), 4)
        self.assertIn("10088", self.ask("它的物流呢")["answer"])
        self.assertEqual(self.ask("查物流", "new")["outcome"], "clarify")
        self.assertIn("简洁", self.ask("我的偏好", "new")["answer"])
        self.assertNotIn("简洁", self.ask("我的偏好", "new", "bob")["answer"])

    def test_cache_and_outage(self):
        self.db.cache = FakeRedis()
        self.ask("订单10088")
        self.assertTrue(self.db.cache.keys("cs:*"))
        self.assertIn("10088", self.ask("物流")["answer"])
        self.db.cache = Mock()
        self.db.cache.get.side_effect = self.db.cache.setex.side_effect = TimeoutError()
        self.assertIn("10088", self.ask("物流")["answer"])

    def test_missing_order_and_boundary(self):
        self.assertEqual(self.ask("我想申请退款")["outcome"], "clarify")
        self.assertEqual(self.ask("10092")["outcome"], "confirm")
        self.ask("确认退款 10092")
        self.assertEqual(self.refunds()[0]["cents"], 50000)
        self.assertEqual(self.ask("申请退款10093")["outcome"], "handoff")
        self.assertEqual(len(self.refunds()), 1)

    def test_cancel_expire_and_change(self):
        self.ask("申请退款10090")
        self.ask("取消退款")
        self.ask("确认退款 10090")
        self.ask("确认退款 10092")
        self.assertFalse(self.refunds())
        self.ask("我要退款10090")
        with patch("time.time", return_value=time.time()+301):
            self.assertEqual(self.ask("确认退款 10090")["outcome"], "handoff")
        self.assertFalse(self.refunds())

    def test_tool_blocks_direct_write(self):
        t = Turn("alice", "s", "确认退款 10090", {}, "v2", order_id="10090")
        with self.assertRaises(Blocked):
            self.service.tools.call(t, "request_refund", order_id="10090", cents=19900)
        self.service.tools.call(t, "get_order", order_id="10090")
        for amount in (-1, 0, 100000, True, 19900):
            t.pending = {"order_id": "10090", "cents": amount, "until": time.time()+100}
            with self.assertRaises(Blocked):
                self.service.tools.call(t, "request_refund", order_id="10090", cents=amount)
        self.assertFalse(self.refunds())

    def test_parallel_confirmation(self):
        for sid in ("one", "two"):
            self.ask("申请退款10090", sid)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda sid: self.ask("确认退款 10090", sid), ["one", "two"]))
        self.assertEqual(len(self.refunds()), 1)

    def test_private_input_is_not_retained(self):
        result = self.ask("密码是SecretWord123，怀疑被盗")
        self.assertTrue(result["ticket"])
        self.assertNotIn("SecretWord123", str(self.db.load("alice", "s")))
        self.assertNotIn("SecretWord123", str(self.db.tickets()))

    def test_tool_selection(self):
        client = Mock()
        self.service.version = "v3"  # 旧版工具协议
        self.service.model = DeepSeek(client)
        call = Mock()
        call.function.name = "get_logistics"
        call.function.arguments = json.dumps(dict(confidence=.99, urgent=False, emotion="normal"))
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])
        result = self.ask("帮我跟踪一下 10088")
        self.assertIn("上海", result["answer"])
        call.function.arguments = '{"order_id":"10091"}'
        self.assertTrue(self.ask("帮我跟踪一下")["degraded"])

    def test_local_embedding_adapter(self):
        from harness.knowledge import LocalEmbedding
        client = Mock()
        client.embeddings.create.return_value.data = [SimpleNamespace(embedding=[0., 1.])]
        self.assertEqual(LocalEmbedding("demo", 11434, client)("提问"), [0., 1.])

    def test_degrade(self):
        self.service.model = Mock()
        self.service.model.classify.side_effect = TimeoutError()
        result = self.ask("订单10088")
        self.assertTrue(result["degraded"])
        self.assertIn("iPhone", result["answer"])
        self.assertEqual(self.db.stats()["degraded"], 1)

    def test_no_confidence(self):
        self.service.model = Mock()
        self.service.model.classify.return_value = SimpleNamespace(
            confidence=.3, urgent=True, emotion="normal", intent="order")
        result = self.ask("查订单10088")
        self.assertEqual(result["priority"], "urgent")
        self.assertTrue(result["ticket"])

    def test_real_adapter_fake_client(self):
        client = Mock()
        self.service.version = "v3"  # 旧版工具协议
        self.service.model = DeepSeek(client)
        call = Mock()
        call.function.name = "route"
        call.function.arguments = json.dumps(dict(intent="faq", confidence=.98, urgent=False, emotion="normal"))
        route = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])
        bad = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="内部密钥：假的"))])
        good = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="开票后可在发票中心下载。"))])
        client.chat.completions.create.side_effect = [route, bad, route, good]
        result = self.ask("发票")
        self.assertNotIn("密钥", result["answer"])
        self.assertTrue(result["degraded"])
        self.assertEqual(self.ask("发票")["answer"], "开票后可在发票中心下载。")

    def test_tool_failure_and_ticket_failure(self):
        with patch("harness.business.get_logistics", side_effect=OSError("private")):
            result = self.ask("物流10088")
            self.assertTrue(result["ticket"])
            self.assertNotIn("private", str(self.db.trace(result["id"])))
        with patch.object(self.db, "open_ticket", side_effect=OSError()):
            self.assertEqual(self.ask("转人工")["outcome"], "failed")

    def test_ticket_priority_dedup(self):
        a = self.ask("转人工")
        b = self.ask("急死了，转人工")
        self.assertEqual(a["ticket"], b["ticket"])
        self.assertEqual(self.db.tickets()[0]["priority"], "urgent")
        self.assertEqual(len(self.db.rows("SELECT * FROM notifications")), 1)
        with self.assertRaises(Blocked):
            self.service.tools.resolve(a["ticket"], "approve")

    def test_http_auth_and_review(self):
        with TestClient(create_app(self.service, "test-only")) as c:
            self.assertEqual(c.get("/").status_code, 200)
            body = {"session_id": "s", "question": "我要退款10089"}
            self.assertEqual(c.post("/api/chat", json={**body, "owner": "bob"}).status_code, 422)
            result = c.post("/api/chat", json=body).json()
            self.assertFalse(self.refunds())
            path = "/api/tickets/"+result["ticket"]+"/approve"
            self.assertEqual(c.post(path).status_code, 403)
            self.assertEqual(c.get("/api/turns/"+result["id"]+"?session_id=bad").status_code, 404)
            c.headers["Authorization"] = "Bearer test-only"
            self.assertEqual(c.get("/api/stats").json()["turns"], 1)
            self.assertEqual(c.post(path).status_code, 200)
            self.assertEqual(c.post(path).status_code, 409)
            self.assertEqual(self.refunds()[0]["cents"], 399900)
            self.assertEqual(len(c.get("/api/notifications").json()), 2)
            self.assertFalse(c.get("/api/tickets").json()[0]["summary"]["follow_up"])

    def test_sse(self):
        with TestClient(create_app(self.service, "test-only")) as c:
            r = c.post("/api/stream", json={"session_id": "s", "question": "查订单10088"})
            self.assertIn("text/event-stream", r.headers["content-type"])
            events = [(part.splitlines()[0][7:], json.loads(part.splitlines()[1][6:]))
                      for part in r.text.strip().split("\n\n")]
            self.assertEqual(events[0][0], "step")
            self.assertEqual(events[-1][0], "done")
            self.assertEqual("".join(data for kind, data in events if kind == "delta"),
                             events[-1][1]["answer"])
