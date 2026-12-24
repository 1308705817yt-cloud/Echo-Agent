import asyncio
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from fastapi.testclient import TestClient

from harness import aftersales, operations, sandbox
from harness.api import create_app
from harness.followup import assign
from harness.orders import Blocked
from harness.service import Service
from harness.store import Store


class UpgradeTests(TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.service = Service(self.store)

    def ask(self, question, sid="s"):
        return self.service.chat("alice",sid,question)

    def test_only_explicit_application_can_be_approved(self):
        for q in ["10089 别给我申请退款，我只是想问问价格", "10089 我没申请退款，怎么回事？",
                  "10089 我不确定要不要申请退款，先问问", "10089 可以申请退款吗",
                  "10089 申请退款壹佰元", "10089 想申请退款一百", "10089 申请退款¥10.20",
                  "10089申请退款，另外怎么开发票？", "我没有要求退款，只想知道退货运费谁承担"]:
            with self.subTest(question=q):
                r = self.ask(q)
                if r["ticket"]:
                    with self.assertRaises(Blocked):
                        self.service.tools.resolve(r["ticket"],"approve")
                self.assertNotIn("pending",self.store.load("alice","s"))
        self.assertFalse(self.store.refunds())

    def test_bare_order_cannot_authorize_review(self):
        self.ask("申请退款")
        self.assertEqual(self.ask("10089")["outcome"],"clarify")
        self.assertFalse(self.store.tickets())

    def test_legacy_review_needs_new_consent(self):
        ticket = self.ask("申请退款10089")["ticket"]
        with self.store.transaction() as db:
            db.execute("UPDATE tickets SET summary=? WHERE id=?", ('{"cents":399900}',ticket))
        with self.assertRaises(Blocked):
            self.service.tools.resolve(ticket,"approve")
        self.service.tools.resolve(ticket,"reject")

    def test_withdraw_has_single_winner_and_preserves_ownership(self):
        ticket = self.ask("申请退款10089")["ticket"]
        self.assertFalse(aftersales.withdraw(self.store,"bob","10089"))

        def approve():
            try:
                self.service.tools.resolve(ticket,"approve")
                return True
            except Blocked:
                return False
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(approve)
            b = pool.submit(aftersales.withdraw,self.store,"alice","10089")
            self.assertNotEqual(a.result(),b.result())
            self.assertEqual(bool(self.store.refunds()),a.result())

    def test_unsupported_part_does_not_mark_resolved(self):
        r = self.ask("订单10090的耳机防水吗，发票怎么开？")
        self.assertIn("开票",r["answer"])
        self.assertEqual(r["outcome"],"handoff")
        self.assertEqual(self.store.stats()["automation_rate"],0)

    def test_compare_followup_and_product_scope(self):
        self.assertEqual(self.ask("要等还是退款重新买？")["outcome"],"clarify")
        self.assertIn("无法承诺",self.ask("10090")["answer"])
        self.assertNotIn("12 个月",self.ask("订单10089保修多久")["answer"])
        self.assertEqual(self.ask("订单10090能防水吗")["outcome"],"handoff")
        self.assertIn("12 个月",self.ask("订单10090保修多久")["answer"])
        self.assertFalse(self.store.refunds())

    def test_partial_with_policy_and_multi_topic(self):
        r = self.ask("10090 申请退款一百元，怎么开发票？")
        self.assertIn("开票",r["answer"])
        self.assertIn("核对指定",r["answer"])
        self.assertNotIn("pending",self.store.load("alice","s"))
        r = self.ask("10090 退款什么时候到账，发票怎么开？")
        self.assertIn("工作日",r["answer"])
        self.assertIn("开票",r["answer"])

    def test_only_standalone_confirmation_can_write(self):
        self.ask("10090申请退款，另外怎么开发票？")
        self.ask("确认退款10090，顺便查下发票")
        self.assertFalse(self.store.refunds())
        self.ask("10090申请退款，另外怎么开发票？")
        self.ask("确认退款10090")
        self.assertEqual(len(self.store.refunds()),1)

    def test_cross_day_escalation_no_reset_and_single_notification(self):
        ticket = self.ask("申请退款10089")["ticket"]
        now = time.time()
        operations.claim(self.store,ticket,now)
        self.assertEqual(operations.scan(self.store,now+96*60)["raised"],1)
        assign(self.store,ticket,"售后专员",now+100*60)
        self.assertEqual(operations.scan(self.store,now+86400)["raised"],1)
        self.assertEqual(operations.scan(self.store,now+86500)["raised"],0)
        report = operations.dashboard(self.store,now+86500)
        self.assertEqual(report["resolution_overdue"],1)
        self.assertEqual(report["working"][0]["team"],"售后专员")
        self.assertEqual(len(self.store.rows("SELECT * FROM notifications WHERE action='escalate'")),1)
        self.ask("取消退款 10089")
        self.assertIn("撤销",self.ask("10089退款进度")["answer"])
        self.assertFalse(self.store.rows("SELECT * FROM work_alerts WHERE cleared IS NULL"))
        with self.assertRaises(Blocked):
            self.service.tools.resolve(ticket,"approve")

    def test_observed_duration_changes_recommendation(self):
        for i in range(5):
            key = self.ask("转人工",str(i))["ticket"]
            operations.claim(self.store,key, time.time()-450)
            self.service.tools.resolve(key,"close")
        self.assertEqual(operations.dashboard(self.store)["capacity"]["minutes"],8)

    def test_feedback_auth_upsert_and_staff_access(self):
        r = self.ask("查订单10090")
        with TestClient(create_app(self.service,"test")) as api:
            path = "/api/turns/"+r["id"]+"/feedback"
            self.assertEqual(api.post(path,json={"session_id":"other","helpful":True}).status_code,404)
            for flag in (True,False):
                self.assertEqual(api.post(path,json={"session_id":"s","helpful":flag}).status_code,200)
            self.assertEqual(api.get("/api/operations/sandbox").status_code,403)
            key = self.ask("转人工")["ticket"]
            url = "/api/tickets/"+key+"/assign/主管"
            self.assertEqual(api.post(url).status_code,403)
            api.headers["Authorization"]="Bearer test"
            self.assertEqual(api.post(url).status_code,409)
            operations.claim(self.store,key)
            self.assertEqual(api.post(url).status_code,200)
            self.assertEqual(api.get("/api/operations/sandbox?agents=9").status_code,422)
            self.assertEqual(api.get("/api/operations/sandbox").json()["orders"],10000)
            quality = api.get("/api/stats").json()["quality"]
            self.assertEqual((quality["samples"],quality["helpful"]),(1,0))
            self.assertEqual(quality["review"][0]["id"],r["id"])

    def test_conservation_and_out_of_sample_forecast(self):
        jobs = sandbox.workload(42,30)
        base = sandbox.run(jobs,1,False,False)
        adaptive = sandbox.run(jobs,1,True,True)
        self.assertGreater(base["backlog"],0)
        self.assertEqual(base["arrived"],adaptive["arrived"])
        for group in (base,adaptive):
            pending = 0
            for d in group["days"]:
                pending += d["arrivals"]-d["handled"]
                self.assertEqual(pending,d["backlog"])
        alt = sandbox.run([*jobs[:5],[]],1,True,True)
        self.assertEqual(alt["days"][5]["forecast"],adaptive["days"][5]["forecast"])
        self.assertEqual(alt["days"][:5],adaptive["days"][:5])

    def test_isolated_seed(self):
        sandbox.seed_orders(self.store,123)
        counts = self.store.rows("""SELECT COUNT(*) n, COUNT(DISTINCT owner) users,
            COUNT(DISTINCT product) products FROM orders WHERE id>='20000'""")[0]
        self.assertEqual(counts,dict(n=10000,users=1000,products=100))
        with TemporaryDirectory() as tmp:
            store = Store(Path(tmp)/"file.sqlite")
            try:
                with self.assertRaises(ValueError):
                    sandbox.seed_orders(store,42)
            finally:
                store.db.close()

    def test_mcp_no_writes_or_foreign_orders(self):
        from harness import mcp_orders as m
        self.assertEqual(len(asyncio.run(m.server.list_tools())),8)
        with TemporaryDirectory() as tmp:
            path = str(Path(tmp)/"case.sqlite")
            with mock.patch.dict(os.environ, {"HARNESS_DB":path}):
                for tool in [m.lookup_order,m.query_logistics,m.query_refund_status,m.calculate_refund]:
                    self.assertEqual(tool("10091"),{"错误":"订单不可访问"})
                self.assertTrue(m.calculate_refund("10090")["eligible"])
                self.assertIn("上海",m.query_logistics("10088")["最新物流"])
                self.assertTrue(m.search_policy("怎么开发票"))
                self.assertEqual(m.query_ticket(""),{})
                self.assertNotIn("queue",m.analyze_workload())
                self.assertIn("recommendation",m.forecast_sla_risk(1))
                store = Store(path)
                try:
                    self.assertFalse(store.tickets() or store.refunds())
                finally:
                    store.db.close()
