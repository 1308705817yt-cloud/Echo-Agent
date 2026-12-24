import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock

from fastapi.testclient import TestClient

from harness import decisions, learning, operations, sandbox
from harness.api import create_app
from harness.contrast import holdout
from harness.lab import walkthrough
from harness.service import Service
from harness.store import Store


class AutonomyTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.service = Service(self.store)

    def ask(self, question, sid="s"):
        return self.service.chat("alice", sid, question)

    def test_keep_pending_while_reading_another_order(self):
        self.ask("申请退款10090")
        original = self.store.load("alice","s")["pending"]
        self.ask("查订单10088")
        self.ask("发票怎么开")
        self.assertEqual(self.store.load("alice","s")["pending"], original)
        self.assertIn("199", self.ask("上一笔多少钱")["answer"])
        self.assertIn("已提交", self.ask("确认退款10090")["answer"])
        self.assertNotIn("pending", self.store.load("alice","s"))
        self.assertEqual([r["order_id"] for r in self.store.refunds()], ["10090"])

    def test_negative_and_pleasantries(self):
        self.ask("申请退款10090")
        self.assertIn("未发货", self.ask("不退了，我只想查物流")["answer"])
        self.assertNotIn("pending", self.store.load("alice","s"))
        reply = self.ask("不是要投诉，查订单10088的物流，谢谢您")
        self.assertIn("上海", reply["answer"])
        self.assertNotIn("research",reply["route"])
        self.assertEqual(self.ask("别转人工，耳机能防水吗")["outcome"],"clarify")
        self.assertFalse(self.store.tickets())
        self.assertEqual(self.ask("别转人工，我的账号被盗了")["intent"], "security")

    def test_replan_after_wrong_evidence_no_rule_split(self):
        model = self.service.model = Mock()
        parts = ["10088物流怎么样", "我总共掏了多少银子"]
        model.classify.return_value = NS(intent="logistics", confidence=.96, urgent=False,
                                         emotion="normal", parts=parts)
        def tool(name, i, step):
            return NS(id=str(step), function=NS(name=name, arguments=json.dumps({"part":i})))
        def decide(messages, *args, **kwargs):
            replies = [m for m in messages if m["role"]=="tool"]
            if not replies:
                return NS(tool_calls=[tool("get_order",0,1)])
            if len(replies)==1:
                self.assertFalse(json.loads(replies[-1]["content"])["supported"])
                return NS(tool_calls=[tool("get_logistics",0,2), tool("get_order",1,3)])
            return NS(tool_calls=[])
        model.complete.side_effect = decide
        result = self.ask("".join(parts))
        self.assertFalse(result["degraded"])
        self.assertIn("上海",result["answer"])
        self.assertIn("5999",result["answer"])
        self.assertEqual([e["tool"] for e in self.store.trace(result["id"])["trace"]],
                         ["get_order","get_logistics"])

    def test_negative_feedback_is_reversible_and_no_leak(self):
        for sid in ["one","two"]:
            turn = self.ask("电子发票怎么开",sid)
            self.store.rate("alice",sid,turn["id"],False)
        self.assertEqual(self.store.stats()["business"]["gaps"][0]["sessions"],2)
        self.assertEqual(self.ask("发票怎么开","three")["outcome"],"clarify")
        self.assertEqual(self.service.chat("bob","other","发票怎么开")["outcome"],"resolved")
        self.store.rate("alice","two",turn["id"],True)
        self.assertEqual(self.ask("发票怎么开","four")["outcome"],"resolved")
        self.assertFalse(self.store.stats()["business"]["gaps"])

    def test_verified_first_contact_and_manual_audit(self):
        a = self.ask("查订单10088")
        self.store.rate("alice","s",a["id"],True)
        self.ask("查订单10088","other")
        b = self.ask("发票怎么开","third")
        self.store.rate("alice","third",b["id"],True)
        self.assertIsNone(self.store.stats()["business"]["fcr"])
        mature = learning.metrics(self.store, time.time()+learning.WEEK+1)
        self.assertEqual((mature["fcr"], mature["repeat_rate"]), (.5,.5))
        key = self.ask("投诉快递延误")["ticket"]
        self.service.tools.resolve(key, "close", "某客户的私有信息")
        with TestClient(create_app(self.service,"staff")) as api:
            path = "/api/assessments/"+key
            values = {"unnecessary":True,"hint":"carrier"}
            for p in [path, "/api/economics/"+a["id"]]:
                self.assertEqual(api.post(p,json=values).status_code,403)
            self.assertEqual(api.get("/api/operations/walkthrough").status_code,403)
            api.headers["Authorization"] = "Bearer staff"
            self.assertEqual(api.post(path,json=values).status_code,200)
            for cost in [1800,1100]:
                self.assertEqual(api.post("/api/economics/"+a["id"],
                                 json=dict(cost_cents=cost,benefit_cents=2000)).status_code,200)
        data = self.store.stats()["business"]
        self.assertEqual(data["actual_cents"]["net"],900)
        self.assertEqual(data["unnecessary_rate"],1)
        self.ask("投诉物流延误","new")
        latest = self.store.tickets()[0]["summary"]
        self.assertIn("承运方",latest["advice"])
        self.assertNotIn("私有信息", str(latest))

    def test_decision_lifecycle(self):
        r = walkthrough()
        self.assertEqual(len(r["decision"]["review"]),2)
        self.assertEqual(r["decision"]["findings"][0]["recent"]["count"],6)
        self.assertIn("投诉", r["guide"])
        self.assertIn("承运方", r["advice"])
        self.assertIn("guided",r["replay"])
        self.assertFalse(self.store.tickets())
        findings = r["decision"]["findings"]
        self.assertEqual(decisions.optimize(findings,0,budget=0)[0]["cost"],0)
        self.assertEqual(decisions.optimize(findings,0,slots=1)[0]["actions"][0]["metric"],"complaint")

    def test_coverage_repairs_or_abstains(self):
        r = self.ask("10088到哪了再问下发票怎么开")
        self.assertIn("上海", r["answer"])
        self.assertIn("开票", r["answer"])
        self.assertNotEqual(self.ask("我想开票也想了解播放时长")["outcome"],"resolved")

    def test_support_only_review(self):
        now = time.time()
        with self.store.transaction() as db:
            decisions.patrol(db,now,4)
            decisions.patrol(db,now+1,4)
            decisions.patrol(db,now+decisions.DAY,0)
            records = decisions.timeline(db,now+decisions.DAY)
        self.assertEqual(len(records),1)
        self.assertEqual(records[0]["plans"][0]["actions"][0]["metric"],"support")
        self.assertEqual(records[0]["review"][0]["post"]["n"],0)

    def test_patrol_dedup_and_low_sample_review(self):
        for i in range(12):
            self.ask("查订单10088",str(i))
        with self.store.transaction() as db:
            db.execute("UPDATE turns SET created=created-?", (2*decisions.DAY,))
        for i in range(6):
            self.ask("投诉物流延误","bad"+str(i))
        now = time.time()
        for stamp in (now,now+30,now+decisions.DAY):
            operations.scan(self.store,stamp)
        timeline = decisions.timeline(self.store.db,now+decisions.DAY)
        self.assertEqual(len(timeline),1)
        self.assertIsNone(timeline[0]["review"][0]["delta"])

    def test_reinforcement_and_conservation(self):
        jobs = [[sandbox.Job(operations.Task(str(i),"normal",0,"",""),10)
                 for i in range(100)]]
        a = sandbox.run(jobs,6,True,True)
        self.assertGreater(a["support_hours"],0)
        self.assertLessEqual(a["days"][0]["peak"],6)
        self.assertEqual(a["handled"]+a["backlog"],100)
        self.assertLessEqual(a["days"][0]["low"],a["days"][0]["forecast"])
        self.assertEqual(a["objective"],a["cost"]+100*(a["late"]+a["backlog"]))

    def test_blind_input_excludes_regression_and_duplicates(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"input.jsonl"
            row = dict(history=[], question="查订单 10090", facts=["199"],tools=["get_order"])
            path.write_text(json.dumps(row),encoding="utf-8")
            with self.assertRaises(ValueError):
                holdout(path)
            row["question"] = "测试未见的模糊表达"
            path.write_text(json.dumps(row),encoding="utf-8")
            self.assertEqual(holdout(path)[0],[row])
            path.write_text((json.dumps(row)+"\n")*2,encoding="utf-8")
            with self.assertRaises(ValueError):
                holdout(path)
