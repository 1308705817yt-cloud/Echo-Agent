"""默认工作台端到端检查，无网络，独立零售副本。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness import alerts, operations, olist_monitor, retail_data as data, retail_api
from harness.api import create_app
from harness.common import Blocked
from harness.knowledge import Knowledge
from harness.model import DeepSeek
from harness.patrol_agent import Investigator
from harness.retail_actions import propose, confirm, Request, Address
from harness.retail_validation import audit
from harness.service import Service
from harness.store import Store
from tests.model_stub import SUPPORT, plan, lookup, answer, step, scope
from types import SimpleNamespace


class RetailTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.db = self.store.db
        self.addCleanup(self.db.close)

    def orders(self,status):
        return self.store.rows("""SELECT o.id,o.owner,u.email FROM orders o JOIN retail_users u ON u.id=o.owner
                                WHERE o.status=? ORDER BY o.id""", (status))

    def login(self,row):
        return retail_api.authenticate(self.store,retail_api.Identity(email=row["email"]))

    def request(self,row,kind,**kw):
        return Request(action=kind,order_id=row["id"],**kw)

    def submit(self,row,req):
        q=propose(self.store,row["owner"],"s",req)
        return confirm(self.store,row["owner"],"s",q["id"],True)

    def test_full_snapshot_and_no_legacy_seed(self):
        self.assertTrue(self.store.retail)
        self.assertEqual(len(self.store.rows("SELECT id FROM retail_users")),500)
        self.assertEqual(len(self.store.rows("SELECT code FROM retail_skus")),591)
        self.assertEqual(len(self.store.rows("SELECT DISTINCT product FROM retail_skus")),50)
        self.assertEqual(len(self.store.rows("SELECT * FROM orders")),1000)
        self.assertFalse(self.store.rows("SELECT * FROM orders WHERE owner IN ('alice','bob')"))
        self.assertEqual(audit()["failures"],[])
        kb=Knowledge()
        self.assertIn("Return delivered order",[d.metadata["title"] for d in kb.docs])
        self.assertTrue(kb.candidates("Cancel pending order"))
        self.assertTrue(all("τ²" in doc.metadata["source"] for doc in kb.docs))

    def test_auth_and_ownership(self):
        a=self.orders("待处理")[0]
        b=next(r for r in self.orders("待处理") if a["owner"]!=r["owner"])
        with self.assertRaises(Blocked):
            data.order_for(self.db,b["owner"],a["id"])
        with self.assertRaises(Blocked):
            propose(self.store,b["owner"],"s",self.request(a,"cancel",reason="ordered by mistake"))
        user,_=data.customer(self.db,a["owner"])
        self.assertEqual(data.identify(self.db,email=user["email"]),a["owner"])
        with self.assertRaises(Blocked):
            data.identify(self.db,email=a["owner"])
        row=self.db.execute("SELECT name,zip,id FROM retail_users GROUP BY name,zip HAVING COUNT(*)=1").fetchone()
        self.assertEqual(data.identify(self.db,name=row["name"],zip_code=row["zip"]),row["id"])
        with self.assertRaises(Blocked):
            data.identify(self.db,name=row["name"],zip_code="bad")

    def test_cancel_checks_preview_ownership_expiry_replay_and_concurrency(self):
        row=self.orders("待处理")[0]
        owner,key=row["owner"],row["id"]
        with self.assertRaises(Blocked):
            propose(self.store,owner,"s",self.request(row,"cancel",reason="其他"))
        req=self.request(row,"cancel",reason="no longer needed")
        first=propose(self.store,owner,"s",req)
        with self.assertRaises(Blocked):
            confirm(self.store,owner,"another",first["id"],True)
        with patch("harness.retail_actions.time.time",return_value=first["expires"]+1):
            with self.assertRaises(Blocked):
                confirm(self.store,owner,"s",first["id"],True)
        q=propose(self.store,owner,"s",req)
        with self.assertRaises(Blocked):
            confirm(self.store,owner,"s",first["id"],True)
        self.assertFalse(self.store.refunds())
        self.assertIn(key,q["preview"])
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(lambda _:confirm(self.store,owner,"s",q["id"],True),range(2)))
        self.assertEqual(results[0],results[1])
        self.assertEqual(len(self.store.rows("SELECT * FROM retail_events")),1)
        self.assertEqual(len(self.store.refunds()),1)
        self.assertEqual(data.details(self.db,owner,key)["实付元"],0)
        self.assertEqual(data.order_for(self.db,owner,key)[1]["status"],"cancelled")

    def test_gift_card_refund_is_immediate_and_restores_balance_once(self):
        row=next(r for r in self.orders("待处理") if data.details(self.db,r["owner"],r["id"])["支付渠道"]=="礼品卡")
        def balance():
            user,_=data.customer(self.db,row["owner"])
            key=data.details(self.db,row["owner"],row["id"])["支付方式"]
            return data.cents(data.methods(user)[key]["balance"])
        old=balance()
        r=self.submit(row,self.request(row,"cancel",reason="ordered by mistake"))
        self.assertEqual(balance()-old,r["refund"])
        self.assertEqual(self.store.refunds()[0]["status"],"settled")

    def test_address_scopes_and_stale_draft(self):
        row=self.orders("待处理")[0]
        owner=row["owner"]
        original=data.order_for(self.db,owner,row["id"])[1]["address"]
        address=Address.model_validate(dict(original,address1="测试路 9 号"))
        stale=propose(self.store,owner,"other",self.request(row,"cancel",reason="no longer needed"))
        self.submit(row,Request(action="address",address=address))
        self.assertEqual(data.customer(self.db,owner)[0]["address"]["address1"],"测试路 9 号")
        self.assertEqual(data.order_for(self.db,owner,row["id"])[1]["address"],original)
        with self.assertRaises(Blocked):
            confirm(self.store,owner,"other",stale["id"],True)
        self.submit(row,self.request(row,"shipping",address=address))
        self.assertEqual(data.order_for(self.db,owner,row["id"])[1]["address"]["address1"],"测试路 9 号")

    def test_payment_change_and_insufficient_gift_balance(self):
        valid=insufficient=False
        for row in self.orders("待处理"):
            d=data.details(self.db,row["owner"],row["id"])
            for code,m in data.methods(data.customer(self.db,row["owner"])[0]).items():
                if code==d["支付方式"]:
                    continue
                req=self.request(row,"payment",payment=code)
                if m["source"]=="gift_card" and m["balance"]<d["实付元"]:
                    with self.assertRaises(Blocked):
                        propose(self.store,row["owner"],"s",req)
                    insufficient=True
                elif not valid:
                    self.submit(row,req)
                    new=data.details(self.db,row["owner"],row["id"])
                    self.assertEqual(new["实付元"],d["实付元"])
                    self.assertEqual(new["支付方式"],code)
                    self.assertEqual(new["原始状态"],"pending")
                    valid=True
                    break
            if valid and insufficient:
                return
        self.fail("快照缺少有效的支付或余额不足场景")

    def test_modification_exchange_and_incompatible_product(self):
        for kind,status,expected in [("modify","待处理","pending (items modifed)"),
                                     ("exchange","已送达","exchange requested")]:
            for row in self.orders(status):
                d=data.details(self.db,row["owner"],row["id"])
                code=d["明细"][0]["规格号"]
                alt=next((v for v in data.variants(self.db,code,100)
                          if v["可选"] and v["规格号"]!=code and v["单价元"]<d["明细"][0]["单价元"]),None)
                if alt:
                    break
            self.assertIsNotNone(alt)
            req=self.request(row,kind,lines=[1],payment=d["支付方式"],replacements=[alt["规格号"]])
            wrong=self.db.execute("SELECT code FROM retail_skus WHERE name!=? LIMIT 1",(d["明细"][0]["商品"],)).fetchone()[0]
            for other in [wrong,code]:
                with self.assertRaises(Blocked):
                    propose(self.store,row["owner"],"s",req.model_copy(update={"replacements":[other]}))
            result=self.submit(row,req)
            self.assertIn("退回",result["message"])
            self.assertEqual(data.order_for(self.db,row["owner"],row["id"])[1]["status"],expected)
            with self.assertRaises(Blocked):
                self.submit(row,req)

    def test_return_refuses_wrong_method_and_duplicate_line(self):
        for row in self.orders("已送达"):
            d=data.details(self.db,row["owner"],row["id"])
            other=next((code for code,m in data.methods(data.customer(self.db,row["owner"])[0]).items()
                        if code!=d["支付方式"] and m["source"]!="gift_card"),None)
            if other:
                break
        self.assertIsNotNone(other)
        for lines,pay in [([1,1],d["支付方式"]),([1],other),([0],d["支付方式"])]:
            with self.assertRaises(Blocked):
                self.submit(row,self.request(row,"return",lines=lines,payment=pay))
        receipt=self.submit(row,self.request(row,"return",lines=[1],payment=d["支付方式"]))
        self.assertEqual(receipt["email"],"simulated")
        self.assertFalse(self.store.refunds())
        self.assertEqual(data.order_for(self.db,row["owner"],row["id"])[1]["status"],"return requested")

    def test_transaction_rolls_back_and_persists_after_restart(self):
        row=self.orders("待处理")[0]
        self.db.execute("""CREATE TRIGGER abort_event BEFORE INSERT ON retail_events
             BEGIN SELECT RAISE(ABORT,'injected'); END""")
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError):
            self.submit(row,self.request(row,"cancel",reason="no longer needed"))
        self.assertFalse(self.store.refunds())
        self.assertEqual(data.order_for(self.db,row["owner"],row["id"])[1]["status"],"pending")
        self.db.execute("DROP TRIGGER abort_event")
        self.submit(row,self.request(row,"cancel",reason="no longer needed"))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"case.sqlite"
            with closing(sqlite3.connect(path)) as other:
                self.db.backup(other)
            with closing(Store(path).db) as db:
                self.assertEqual(data.order_for(db,row["owner"],row["id"])[1]["status"],"cancelled")
                self.assertEqual(db.execute("SELECT COUNT(*) FROM orders").fetchone()[0],1000)

    def test_agent_keeps_case_state_supplement_and_cannot_commit(self):
        row=self.orders("待处理")[0]
        oid=row["id"]
        sid=self.login(row)["session_id"]
        client=Mock()
        service=Service(self.store,DeepSeek(client))
        calls=client.chat.completions.create
        calls.side_effect=[plan(("list_orders","self")),lookup(("get_order",oid),("get_profile","self")),
                           answer("已核验")]
        first=service.chat(row["owner"],sid,"查询我的订单和支付方式")
        self.assertEqual(first["answer"],"已核验")
        packet=json.loads(calls.call_args.kwargs["messages"][1]["content"])
        self.assertIn(oid,packet["分单事实与历史快照"])
        self.assertEqual(len(packet["客户与商品查询"]),2)
        self.assertNotIn(row["email"],json.dumps(packet))
        self.assertEqual(calls.call_count,3)
        calls.side_effect=[plan(("get_order",oid),branch="operation"),
            step("answer",action="propose",transaction=dict(action="cancel",order_id=oid,
                 reason="ordered by mistake",lines=[],payment="",replacements=[]))]
        q="下错单了，取消订单"+oid
        result=service.chat(row["owner"],sid,q,request_id="r1")
        self.assertEqual(result["outcome"],"confirm")
        self.assertEqual(result["transaction_status"], "awaiting_confirmation")
        self.assertIn(result["proposal"]["preview"],result["answer"])
        self.assertIn("确认执行",result["answer"])
        self.assertEqual(service.chat(row["owner"],sid,q,request_id="r1")["proposal"],result["proposal"])
        self.assertEqual(calls.call_count,5)
        self.assertFalse(self.store.refunds())
        self.assertEqual(self.store.rows("SELECT COUNT(*) n FROM retail_quotes")[0]["n"],1)

    def test_model_text_cannot_issue_a_transaction_receipt(self):
        row = self.orders("待处理")[0]
        sid = self.login(row)["session_id"]
        client = Mock()
        client.chat.completions.create.side_effect = [
            plan(("get_order", row["id"]), branch="operation"), answer("已完成办理。")]
        service = Service(self.store, DeepSeek(client))
        result = service.chat(row["owner"], sid, "办理订单" + row["id"])
        self.assertNotIn("已完成办理", result["answer"])
        self.assertEqual(result["outcome"], "clarify")
        wire = client.chat.completions.create.call_args.kwargs["tools"][0]["function"]["parameters"]
        self.assertEqual(set(wire["properties"]["action"]["enum"]), {"propose", "lookup", "clarify"})
        self.assertEqual(result["transaction_status"], "not_submitted")
        self.assertNotIn("proposal", result)
        self.assertFalse(self.store.rows("SELECT 1 FROM retail_events"))
        self.assertEqual(data.details(self.db, row["owner"], row["id"])["状态"], "待处理")

    def test_invalid_plan_cannot_gain_permission_to_create_a_quote(self):
        row = self.orders("待处理")[0]
        oid = row["id"]
        client = Mock()
        service = Service(self.store, DeepSeek(client))
        calls = client.chat.completions.create
        for branch, forbidden in [("order", False), ("operation", True), ("operation", None)]:
            with self.subTest(branch=branch, forbidden=forbidden):
                sid = self.login(row)["session_id"]
                bad = plan(("get_order", oid), branch=branch, no_writes=forbidden, output=scope("bad"))
                calls.side_effect = [bad, plan(("get_order", oid), branch="operation"),
                    step("answer", action="propose", transaction=dict(action="cancel",
                        order_id=oid, reason="ordered by mistake"))]
                result = service.chat(row["owner"], sid, "核实订单 " + oid)
                self.assertEqual(result["transaction_status"], "not_submitted")
                self.assertNotIn("transaction", calls.call_args.kwargs["tools"][0]["function"]["parameters"]["properties"])
        self.assertFalse(self.store.rows("SELECT id FROM retail_quotes"))

    def test_retail_projection_uses_only_public_payment_and_parcel_fields(self):
        row = self.orders("已送达")[0]
        oid, owner = row["id"], row["owner"]
        sid = self.login(row)["session_id"]
        client = Mock()
        calls = client.chat.completions.create
        fields = ["支付方式", "支付渠道", "运单号尾号", "包裹数"]
        calls.side_effect = [plan(("get_order", oid), output=scope("rows", fields)),
                             step("answer", action="answer", text="已查询", projection_complete=True)]
        r = Service(self.store, DeepSeek(client)).chat(owner, sid, "查一下支付和包裹 " + oid)
        packet = json.loads(calls.call_args.kwargs["messages"][1]["content"])
        self.assertCountEqual(packet["已执行"], ["get_order", "get_logistics"])
        details = data.details(self.db, owner, oid, private=True)
        projected = packet[SUPPORT]["计算明细"][0]
        self.assertEqual(projected["支付方式"], details["支付方式"])
        self.assertEqual(projected["支付渠道"], details["支付渠道"])
        self.assertEqual(projected["包裹数"], str(data.read(self.db, owner, "get_logistics", oid)["包裹数"]))
        self.assertEqual(projected["运单号尾号"], "、".join(n[-4:] for n in details["运单号"]))
        for value in details["运单号"]:
            self.assertNotIn(value, str(packet) + r["answer"])
        self.assertNotIn("收货地址", str(projected))

    def test_offline_projection_shows_amount_without_private_fields(self):
        row = self.orders("待处理")[0]
        sid = self.login(row)["session_id"]
        service = Service(self.store)
        result = service.chat(row["owner"], sid, "查询订单 " + row["id"])
        details = data.details(self.db, row["owner"], row["id"])
        self.assertIn(f"¥{details['实付元']:.2f}", result["answer"])
        self.assertNotIn(row["email"], result["answer"])
        self.assertEqual(result["transaction_status"], "not_submitted")

    def test_clarification_keeps_text_and_discards_even_complete_transaction(self):
        row = self.orders("待处理")[0]
        oid, owner = row["id"], row["owner"]
        client = Mock()
        service = Service(self.store, DeepSeek(client))
        calls = client.chat.completions.create
        for translate in (True, False):
            with self.subTest(translate=translate):
                sid = self.login(row)["session_id"]
                calls.side_effect = [plan(("list_orders","self")), answer("已列出您的订单。")]
                service.chat(owner, sid, "查一下我的订单")
                p = plan(("get_order",oid), ("search_policy","cancel pending order"), branch="operation")
                fn = p.choices[0].message.tool_calls[0].function
                fn.arguments = json.dumps({**json.loads(fn.arguments), "translate_policy":translate})
                text = f"请确认一下，您取消 {oid} 的原因是不再需要，还是下错单？"
                tx = dict(action="cancel", order_id=oid, reason="ordered by mistake",
                          lines=[], payment="", replacements=[])
                calls.side_effect = [p, step("answer", action="clarify", text=text, transaction=tx)]
                result = service.chat(owner, sid, "帮我取消吧")
                self.assertEqual((result["answer"],result["outcome"],result["degraded"]), (text,"clarify",False))
                self.assertNotIn("proposal", result)
                self.assertNotIn("ordered by mistake", str(result))
                self.assertEqual([c["tool"] for c in self.store.trace(result["id"])["trace"]],
                                 ["get_order","search_policy"])
                schema = calls.call_args.kwargs["tools"][0]["function"]["parameters"]
                self.assertNotIn("transaction", schema["required"])
                self.assertNotIn("corrections", schema["required"])
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))
        self.assertEqual(data.order_for(self.db,owner,oid)[1]["status"],"pending")

    def test_read_only_answers_and_lookups_ignore_unrelated_fields(self):
        row = self.orders("已送达")[0]
        sid = self.login(row)["session_id"]
        client = Mock()
        service = Service(self.store, DeepSeek(client))
        calls = client.chat.completions.create
        text = "请问您要退回哪些商品？"
        calls.side_effect = [
            plan(("get_order",row["id"]), branch="operation"),
            step("answer",action="lookup",queries=[dict(tool="search_policy",argument="return delivered order")],
                 transaction=None,covered=None,corrections=["bad"]),
            step("answer",action="clarify",text=text,transaction={"action":"return"},quotes=None,
                 covered=[1,{},None],corrections=[{}],queries=None,other="internal-only"),
            plan(("get_order",row["id"])),
            step("answer",action="answer",text="订单已送达。",translated=True,transaction="unused",
                 covered="1",corrections=None,extra="internal-only")]
        r = service.chat(row["owner"],sid,"退货 "+row["id"])
        self.assertEqual((r["answer"],r["outcome"],r["degraded"]),(text,"clarify",False))
        self.assertEqual(calls.call_count,3)
        self.assertEqual([c["tool"] for c in self.store.trace(r["id"])["trace"]],["get_order","search_policy"])
        self.assertNotIn("internal-only",str(r))
        r = service.chat(row["owner"],sid,"先只查订单状态 "+row["id"])
        self.assertEqual((r["answer"],r["outcome"],r["degraded"]),("订单已送达。","resolved",False))
        self.assertNotIn("internal-only",str(r))
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))
        self.assertFalse(self.store.tickets())

    def test_proposal_needs_authorization_and_business_fields_only(self):
        row = self.orders("待处理")[0]
        sid = self.login(row)["session_id"]
        client = Mock()
        service = Service(self.store, DeepSeek(client))
        calls = client.chat.completions.create
        tx = dict(action="cancel",order_id=row["id"],reason="no longer needed")
        for no_writes, change in [(True,{}), (False,{"reason":""}), (False,{"action":"address"}),
                                  (False,{"accepted":True}), (False,{"order_id":"invalid"})]:
            calls.side_effect = [plan(("get_order",row["id"]),branch="operation",no_writes=no_writes),
                                 step("answer",action="propose",transaction={**tx,**change})]
            result = service.chat(row["owner"],sid,"取消 "+row["id"])
            self.assertNotIn("proposal",result)
            self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))
        calls.side_effect = [plan(("get_order",row["id"]),branch="operation"),
                             step("answer",action="propose",transaction=tx,covered=None)]
        r = service.chat(row["owner"],sid,"不再需要了，取消 "+row["id"])
        self.assertEqual(r["outcome"],"confirm")
        self.assertIn("不再需要",r["proposal"]["preview"])
        self.assertEqual(self.store.rows("SELECT state FROM retail_quotes"),[{"state":"pending"}])
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))
        self.assertEqual(data.order_for(self.db,row["owner"],row["id"])[1]["status"],"pending")

    def test_chat_draft_keeps_only_its_own_fields_and_never_expands_a_partial_cancel(self):
        client = Mock()
        service = Service(self.store, DeepSeek(client))
        def draft(row, **payload):
            sid = self.login(row)["session_id"]
            client.chat.completions.create.side_effect = [
                plan(("get_order",row["id"]),branch="operation"),
                step("answer",action="propose",transaction=dict(order_id=row["id"],**payload))]
            return service.chat(row["owner"],sid,"核对并生成确认单 "+row["id"])

        row = next(r for r in self.orders("待处理") if data.details(self.db,r["owner"],r["id"])["件数"]>1)
        cancel = dict(action="cancel",reason="ordered by mistake",payment="P99",replacements=["S9999"])
        r = draft(row,lines=[1],**cancel)
        self.assertIn("整笔订单",r["answer"])
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))
        order = data.details(self.db,row["owner"],row["id"])
        r = draft(row,lines=list(range(1,order["件数"]+1)),**cancel)
        self.assertEqual(r["outcome"],"confirm")
        self.assertIn(order["支付方式"],r["proposal"]["preview"])
        self.assertNotIn("P99",r["answer"])
        row = self.orders("已送达")[0]
        payment = data.details(self.db,row["owner"],row["id"])["支付方式"]
        r = draft(row,action="return",lines=[1],payment=payment,reason="错误标签",replacements=["S9999"])
        self.assertEqual(r["outcome"],"confirm")
        requests = [json.loads(q["request"]) for q in self.store.rows("SELECT request FROM retail_quotes ORDER BY rowid")]
        self.assertEqual(requests[0], dict(action="cancel", order_id=order["单号"], reason="ordered by mistake"))
        self.assertEqual(requests[1], dict(action="return", order_id=row["id"], payment=payment, lines=[1]))
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))

    def test_local_workbench_can_pick_customer_but_still_needs_customer_session(self):
        with patch.dict(os.environ, HARNESS_ADMIN_TOKEN=""):
            app=create_app(Service(self.store),local_test=True)
        url="http://127.0.0.1:8765"
        with TestClient(app,base_url=url,client=("127.0.0.1",50000)) as api:
            api.headers["Sec-Fetch-Site"]="same-origin"
            self.assertTrue(api.get("/api/runtime").json()["local_test"])
            self.assertEqual(api.get("/api/operations").status_code,403)
            api.headers["X-Harness-Local"]="1"
            self.assertEqual(api.get("/api/operations/alerts").status_code,200)
            self.assertEqual(api.post("/api/operations/scan",headers={"Origin":url}).status_code,200)
            samples=api.get("/api/retail/customers?samples=true").json()
            self.assertEqual(len(samples),3)
            self.assertEqual(api.get("/api/retail/me").status_code,401)
            for c in samples:
                self.assertIn("待处理",c["statuses"])
                self.assertIn("已送达",c["statuses"])
                auth=api.post("/api/retail/auth",json={"email":c["email"]}).json()
                credentials={"X-Customer-Token":auth["token"]}
                self.assertEqual(api.get("/api/retail/me",headers=credentials).json()["email"],c["email"])
                self.assertEqual(api.post("/api/retail/logout",headers=credentials).status_code,200)
                self.assertEqual(api.get("/api/retail/me",headers=credentials).status_code,401)
            self.assertFalse(self.store.rows("SELECT * FROM retail_events"))

    def test_local_access_is_opt_in_loopback_same_origin_and_respects_configured_token(self):
        headers={"Sec-Fetch-Site":"same-origin","X-Harness-Local":"1"}
        url="http://127.0.0.1:8765"
        endpoint="/api/retail/customers?samples=true"
        service=Service(self.store)
        for enabled,token,client,extra in (
            (False,"","127.0.0.1",{}), (True,"configured","127.0.0.1",{}),
            (True,"","192.0.2.1",{}), (True,"","127.0.0.1",{"Sec-Fetch-Site":"cross-site"}),
            (True,"","127.0.0.1",{"Origin":"http://127.0.0.1:8766"}),
        ):
            with self.subTest(enabled=enabled,client=client,extra=extra), patch.dict(os.environ,HARNESS_ADMIN_TOKEN=token):
                app=create_app(service,local_test=enabled)
                api=TestClient(app,base_url=url,client=(client,50000),headers={**headers,**extra})
                self.addCleanup(api.close)
                self.assertFalse(api.get("/api/runtime").json()["local_test"])
                self.assertEqual(api.get(endpoint).status_code,403)
                self.assertEqual(api.post("/api/operations/scan").status_code,403)
                if token:
                    self.assertEqual(api.get(endpoint,headers={"Authorization":"Bearer "+token}).status_code,200)

    def test_api_requires_session_auth_and_explicit_approval(self):
        row=self.orders("待处理")[0]
        with TestClient(create_app(Service(self.store),"staff")) as api:
            self.assertEqual(api.get("/api/retail/me").status_code,401)
            self.assertEqual(api.get("/api/retail/customers").status_code,403)
            self.assertEqual(api.get("/api/retail/events").status_code,403)
            self.assertEqual(api.post("/api/chat",json=dict(session_id="bad",question="查询")).status_code,401)
            auth=api.post("/api/retail/auth",json={"email":row["email"]}).json()
            api.headers["x-customer-token"]=auth["token"]
            self.assertEqual(api.post("/api/chat",json=dict(session_id="bad",question="查询")).status_code,403)
            self.assertEqual(len(api.get("/api/retail/products").json()),50)
            self.assertEqual(api.get("/api/retail/orders/"+row["id"]).status_code,200)
            url="/api/retail/proposals"
            quote=api.post(url,json=dict(order_id=row["id"],action="cancel",reason="ordered by mistake")).json()
            url+="/"+quote["id"]+"/confirm"
            self.assertEqual(api.post(url,json={"accepted":"true"}).status_code,422)
            self.assertEqual(api.post(url,json={"accepted":False}).status_code,200)
            self.assertEqual(api.post(url,json={"accepted":True}).status_code,409)
            self.assertFalse(self.store.refunds())

    def test_olist_scans_read_only_and_never_counts_historical_savings(self):
        kb=Knowledge()
        initial=olist_monitor.DATABASE.stat().st_mtime_ns
        for _ in range(2):
            self.assertEqual(operations.scan(self.store,kb=kb)["errors"],{})
        stats=olist_monitor.snapshot()
        self.assertEqual(stats["orders"],99441)
        self.assertEqual(stats["deliveries"],96470)
        self.assertGreater(len(stats["signals"]),0)
        page=alerts.page(self.store)
        self.assertEqual(page["total"],len(stats["signals"]))
        self.assertTrue(all(x["category"]=="olist" for x in page["items"]))
        model=Mock(unavailable=False)
        model.ask.side_effect=[SimpleNamespace(content=json.dumps(dict(sufficient=False,tool="region"))),
            SimpleNamespace(content=json.dumps(dict(sufficient=True,reason="待核实",suggestion="核对时效",references=["region"])))]
        agent=Investigator(Service(self.store,model),daily_limit=2)
        self.assertTrue(agent.run_one())
        r=next(x for x in alerts.page(self.store)["items"] if x["investigation"]=="complete")
        self.assertLessEqual(len(r["analysis"]["evidence"]["region"]),5)
        self.assertNotIn("order_id",str(model.ask.call_args_list))
        for action in ("confirm","execute"):
            r={**r,**alerts.act(self.store,r["id"],action,r["version"],"甲","复核历史")}
        operations.scan(self.store,kb=kb)
        observation=next(x for x in alerts.page(self.store)["items"] if x["id"]==r["id"])["evaluation"]
        self.assertIn("历史",observation["note"])
        self.assertNotIn("saved",observation)
        self.assertEqual(initial,olist_monitor.DATABASE.stat().st_mtime_ns)
        self.assertFalse(self.store.refunds())

    def test_missing_olist_does_not_damage_retail_session(self):
        kb=Knowledge()
        with patch.object(olist_monitor,"DATABASE",Path("/missing-olist")):
            errors=operations.scan(self.store,kb=kb)["errors"]
            self.assertEqual(set(errors),{"olist"})
            self.assertTrue(self.login(self.orders("待处理")[0])["session_id"])
        self.assertEqual(operations.scan(self.store,kb=kb)["errors"],{})
