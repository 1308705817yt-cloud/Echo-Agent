"""真实使用中的追问必须只读。所有测试都使用独立数据库。"""
import unittest
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace as NS
from fastapi.testclient import TestClient

from harness.api import create_app
from harness.aftersales import transition
from harness.model import DeepSeek
from harness.orders import Blocked

from harness.service import Service
from harness.store import Store


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.db = Store(":memory:")
        self.addCleanup(self.db.db.close)
        self.service = Service(self.db)

    def ask(self, text, sid="s", owner="alice"):
        return self.service.chat(owner, sid, text)

    def test_refusal_and_followup(self):
        case = self.ask("订单10089申请退款")["ticket"]
        self.service.tools.resolve(case, "reject")
        for text in ["订单10089的退款进度怎么样了？", "我的工单"+case+"处理得怎么样了？", "给我的钱现在到哪了"]:
            r = self.ask(text)
            self.assertIn("拒绝", r["answer"])
            self.assertEqual(len(self.db.tickets()), 1)
            self.assertFalse(r["ticket"])

    def test_negative_request(self):
        r = self.ask("我不需要人工，帮我查订单10088")
        self.assertIn("iPhone", r["answer"])
        self.assertFalse(self.db.tickets())

    def test_no_evidence(self):
        for text in ["耳机能防水吗？", "蓝牙耳机支持主动降噪吗？", "耳机充电需要多久？"]:
            with self.subTest(text=text):
                r = self.ask(text)
                self.assertNotEqual(r["outcome"], "resolved")
                self.assertNotIn("播放", r["answer"])
                self.assertFalse(r["sources"])
        self.assertEqual(self.db.stats()["automation_rate"], 0)

    def test_policy_scope_and_duration(self):
        for q in ("能不能开专票", "能给我邮寄纸质发票吗", "耳机充满要多长时间"):
            self.assertEqual(self.ask(q)["outcome"], "handoff")
        self.assertIn("6 小时", self.ask("耳机充满后听音乐能用多久")["answer"])
        self.assertIn("开票", self.ask("电子发票怎么开")["answer"])

    def test_refuse_missing_or_unverifiable_quote(self):
        self.service.model = Mock()
        self.service.model.classify.return_value = NS(intent="faq", confidence=.95, urgent=False, emotion="normal")
        for response, degraded in [((None, None), False), (ValueError(), True)]:
            self.service.model.answer.side_effect = [response]
            result = self.ask("怎么开发票")
            self.assertEqual(result["outcome"], "handoff")
            self.assertFalse(result["sources"])
            self.assertEqual(result["degraded"], degraded)
            self.assertNotIn("发票中心", result["answer"])

    def test_implicit_exchange_preserves_context(self):
        self.ask("查订单10088")
        model = self.service.model = Mock()
        model.classify.return_value = NS(intent="exchange", confidence=.95, urgent=False, emotion="normal")
        model.answer.side_effect = lambda q, hits, turn: (hits[0]["text"], hits[0])
        result = self.ask("发错尺码了")
        query = model.answer.call_args.args[0]
        self.assertIn("换货", query)
        self.assertNotIn("10088", query)
        self.assertIn("10088", result["answer"])
        self.assertIn("换货", result["answer"])
        self.assertTrue(result["sources"])

    def test_correction_is_not_a_second_question(self):
        self.ask("查订单10092")
        reply = self.ask("我刚才说错了，查物流10088")
        self.assertIn("上海", reply["answer"])
        self.assertNotIn("research", reply["route"])
        self.assertFalse(reply["ticket"])

    def test_ticket_followup(self):
        case = self.ask("我要转人工")["ticket"]
        self.assertIn(case, self.ask("现在谁在处理我的工单？")["answer"])
        self.assertEqual(len(self.db.tickets()), 1)
        self.assertNotIn(case, self.ask("查工单"+case, owner="bob")["answer"])

    def test_concurrent_review_deduplication(self):
        with ThreadPoolExecutor(2) as pool:
            ids = list(pool.map(lambda sid: self.ask("订单10089申请退款", sid)["ticket"], ["x","y"]))
        self.assertEqual(ids[0], ids[1])
        self.assertEqual(len(self.db.tickets()), 1)
        self.assertEqual(len(self.db.rows("SELECT * FROM notifications")), 1)

    def test_modified_order_blocks_approval(self):
        case = self.ask("订单10089申请退款")["ticket"]
        with self.db.transaction() as db:
            db.execute("UPDATE orders SET cents=cents+100 WHERE id='10089'")
        with self.assertRaises(Blocked):
            self.service.tools.resolve(case, "approve")
        self.assertFalse(self.db.refunds())
        self.assertEqual(self.db.tickets()[0]["status"], "open")

    def test_rejected_note_and_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"store.sqlite"
            first = Store(path)
            svc = Service(first)
            ticket = svc.chat("alice","before","订单10089申请退款")["ticket"]
            svc.tools.resolve(ticket, "reject", "请补充商品照片")
            first.db.close()
            second = Store(path)
            try:
                result = Service(second).chat("alice","after","查询订单10089退款进度")
                self.assertIn("请补充商品照片", result["answer"])
                self.assertEqual(len(second.tickets()), 1)
            finally:
                second.db.close()

    def test_receipt_replay_and_failure_recovery(self):
        self.ask("申请退款10090")
        self.ask("确认退款 10090")
        self.assertIn("处理中", self.ask("我的退款到哪了")["answer"])
        with TestClient(create_app(self.service, "test")) as api:
            url = "/api/refunds/10090/"
            self.assertEqual(api.post(url+"settle", json={"version":0}).status_code,403)
            api.headers["Authorization"] = "Bearer test"
            for action, version, code in [("fail",0,200), ("retry",1,200), ("fail",0,409),
                                          ("settle",2,200), ("settle",2,409), ("retry",3,409)]:
                self.assertEqual(api.post(url+action,json={"version":version}).status_code,code)
            self.assertEqual([x["status"] for x in api.get("/api/refunds").json()[0]["history"]],
                             ["processing","failed","processing","settled"])
        self.assertIn("已到账", self.ask("订单10090退款进度","other")["answer"])
        self.assertNotIn("已到账", self.ask("订单10090退款进度","other","bob")["answer"])
        self.assertEqual(len(self.db.refunds()), 1)

    def test_two_receipts_only_one_wins(self):
        case = self.ask("订单10089申请退款")["ticket"]
        self.service.tools.resolve(case, "approve")
        def compete(action):
            try:
                transition(self.db, "10089", action, 0)
                return True
            except Blocked:
                return False
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sum(pool.map(compete, ["settle", "fail"])), 1)
        self.assertEqual(len(self.db.refunds()[0]["history"]), 2)

    def test_rollback_if_event_write_fails(self):
        case = self.ask("订单10089申请退款")["ticket"]
        with self.db.transaction() as db:
            db.execute("""CREATE TRIGGER abort_event BEFORE INSERT ON refund_events
                        BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError):
            self.service.tools.resolve(case, "approve")
        self.assertFalse(self.db.refunds())
        self.assertEqual(self.db.tickets()[0]["status"], "open")

    def test_read_only_loop(self):
        client = Mock()
        self.service.version = "v3"  # 旧版工具协议
        self.service.model = DeepSeek(client)
        def tool(name, index):
            return NS(id=str(index), function=NS(name=name, arguments='{"part":%d}' % index))
        def response(*calls):
            return NS(choices=[NS(message=NS(tool_calls=calls))],
                      usage=NS(prompt_tokens=10,completion_tokens=2))
        rounds = []
        def run(**kwargs):
            rounds.append(list(kwargs["messages"]))
            return replies.pop(0)
        replies = [response(NS(function=NS(name="get_logistics", arguments=
                   '{"confidence":0.97,"emotion":"normal","urgent":false}'))),
                   response(tool("get_logistics",0)), response(tool("search_policy",1)), response()]
        client.chat.completions.create.side_effect = run
        result = self.ask("订单10088到哪了，退货运费谁承担？")
        self.assertIn("上海",result["answer"])
        self.assertIn("买家承担",result["answer"])
        self.assertFalse(result["degraded"])
        self.assertEqual(rounds[2][-1]["tool_call_id"],"0")
        self.assertEqual(rounds[3][-1]["tool_call_id"],"1")
        self.assertEqual(sum(x.get("input_tokens",0) for x in result["inference"]),40)

    def test_unsafe_or_repeated_tool_has_bounded_fallback(self):
        for name in ("request_refund", "get_logistics"):
            model = self.service.model = Mock()
            model.classify.return_value = NS(intent="logistics", confidence=.9, urgent=False, emotion="normal")
            model.complete.return_value = NS(tool_calls=[NS(id="same",function=NS(name=name,arguments='{"part":0}'))])
            result = self.ask("订单10088到哪了，退货运费谁承担？")
            self.assertTrue(result["degraded"])
            self.assertIn("上海",result["answer"])
            self.assertLessEqual(model.complete.call_count,2)
            self.assertFalse(self.db.refunds())
            self.assertEqual(sum(x["tool"]=="get_order" for x in self.db.trace(result["id"])["trace"]),1)

    def test_fallback_is_not_model_success(self):
        from harness.evaluate import evaluate
        model = Mock()
        model.classify.side_effect = TimeoutError("simulated outage")
        result = evaluate("v2", model)
        self.assertEqual(result["errors"], [])
        self.assertGreater(result["degraded"], 0)
        self.assertEqual(result["model"]["valid_predictions"], 0)
        self.assertFalse(result["passed"])

    def test_foreign_status_is_read_only(self):
        self.ask("申请退款 10089")
        result = self.ask("查询订单10089退款进度", "another", "bob")
        self.assertEqual(result["outcome"], "not_found")
        self.assertEqual(len(self.db.tickets()), 1)
        self.assertNotIn("iPad", result["answer"])

    def test_migration_keeps_existing_refund(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"legacy.sqlite"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE refunds(order_id TEXT PRIMARY KEY, owner TEXT, cents INTEGER, source TEXT, created REAL)")
            db.execute("INSERT INTO refunds VALUES('10090','alice',19900,'old',1)")
            db.commit()
            db.close()
            for _ in range(2):
                store = Store(path)
                try:
                    self.assertEqual(len(store.refunds()[0]["history"]), 1)
                    self.assertIn("处理中", Service(store).chat("alice", "s", "查订单10090")["answer"])
                finally:
                    store.db.close()

    def test_real_sdk_read_loop_against_local_fixture(self):
        """用本地 HTTP 服务验证 SDK 序列化和 tool_call_id 配对，不需要任何密钥文件。"""
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from openai import OpenAI

        requests = []
        replies = [("get_order", {"confidence": .95, "urgent": False, "emotion": "normal"}),
                   ("get_logistics", {"part": 0}), ("search_policy", {"part": 1}), None]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append(data)
                reply = replies[len(requests)-1]
                message = {"role": "assistant", "content": "不可向用户展示的自由文本"}
                if reply:
                    name, args = reply
                    message.update(content=None, tool_calls=[{"id": f"call-{len(requests)}",
                        "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}])
                payload = json.dumps({"id": "test", "object": "chat.completion", "created": 1,
                    "model": "fixture", "choices": [{"index": 0, "message": message,
                    "finish_reason": "tool_calls" if reply else "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with OpenAI(api_key="fixture-only", max_retries=0, timeout=3,
                            base_url=f"http://127.0.0.1:{server.server_port}/v1") as client:
                    self.service.version = "v3"  # 旧版工具协议
                    self.service.model = DeepSeek(client)
                    result = self.ask("订单10088到哪了，退货运费谁承担？")
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(len(requests), 4)
        self.assertFalse(result["degraded"])
        self.assertNotIn("自由文本", result["answer"])
        self.assertIn("上海", result["answer"])
        self.assertEqual([m["tool_call_id"] for m in requests[-1]["messages"]
                          if m["role"] == "tool"], ["call-2", "call-3"])

    def test_uncertain_order_question_only_returns_verified_facts(self):
        result = self.ask("10088 这笔麻烦瞅一眼")
        self.assertEqual(result["outcome"], "clarify")
        self.assertIn("上海", result["answer"])
        self.assertIn("5999", result["answer"])
        self.assertEqual(self.db.stats()["automation_rate"], 0)
        self.assertFalse(self.db.tickets())
        self.assertNotIn("旅行包", self.ask("10091 这笔麻烦瞅一眼")["answer"])
        self.assertFalse(self.db.refunds())

    def test_review_and_settlement_visible_in_api(self):
        with TestClient(create_app(self.service, "test")) as api:
            hdr = {"Authorization":"Bearer test"}
            case = self.ask("申请退款 10089")["ticket"]
            res = api.post(f"/api/tickets/{case}/approve", headers=hdr, json={"note":"已核实"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(api.post("/api/refunds/10089/settle", headers=hdr,
                                      json={"version":0}).status_code, 200)
            result = self.ask("查工单 " + case, sid="fresh")
            self.assertIn("已核实", result["answer"])
            self.assertIn("已到账", result["answer"])
            self.assertIn("已到账", self.ask("查订单10089")["answer"])
