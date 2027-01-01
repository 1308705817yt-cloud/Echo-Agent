"""外部数据的读权限、隔离、字段映射与工作流。全程使用模拟 SDK。"""
from argparse import Namespace
from contextlib import closing, redirect_stdout
from datetime import date
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from experiments import external, external_orders as orders, tau_retail as tau
from harness.common import Blocked
from harness.model import DeepSeek
from harness.sources import MappedSource
from tests.model_stub import plan, answer, lookup, records


class SampleIsolation(unittest.TestCase):
    def test_question_index_and_normalized_duplicates(self):
        from experiments.holdout import holdout

        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.jsonl"
            def check(*questions):
                rows = [dict(history=[], question=q, facts=["字段"], tools=["查询"]) for q in questions]
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
                return holdout(path)[0]

            self.assertEqual(len(check("合成测试甲")), 1)
            with self.assertRaisesRegex(ValueError, "重复"):
                check("合成测试甲 12", "合成测试甲！34")
            with self.assertRaisesRegex(ValueError, "重复"):
                check("查订单 12345")


class Sources(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.manifest = self.folder/"config.json"

    def setup_data(self, name, data, **config):
        if data is not None:
            (self.folder/name).write_text(data, encoding="utf-8")
        self.manifest.write_text(json.dumps(dict(file=name, **config)), encoding="utf-8")

    def test_customer_projection_amount_and_isolation(self):
        self.setup_data("demo.csv", "ref,user,desc,cents,route,secret\nX1,A,电池,1250,已交付,hidden\nX2,B,其他,10,x,y",
                        kind="orders", id="ref", owner="user", fields={"商品":"desc"},
                        amount=dict(currency="EUR", scale=100, field="cents"), shipping={"物流状态":"route"})
        with self.assertRaises(ValueError):
            MappedSource(self.manifest)
        src = MappedSource(self.manifest, owner="A")
        self.assertEqual(src.aliases, {"X1":"00001"})
        self.assertEqual(src("alice","get_order","00001"), {"商品":"电池","币种":"EUR","支付总额":"12.5"})
        self.assertEqual(src("alice","get_logistics","00001"), {"物流状态":"已交付"})
        for owner, oid in [("bob","00001"), ("alice","00002")]:
            with self.assertRaises(Blocked):
                src(owner,"get_order",oid)
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [plan(("get_order","00001")),answer("支付12.5欧元")]
        result = external.consult(src, "查订单00001", DeepSeek(client))
        self.assertEqual(result["records"],["get_order:00001"])
        self.assertNotIn("hidden", str(create.call_args_list))
        self.assertNotIn("服务端资格判断", create.call_args_list[1].kwargs["messages"][1]["content"])

    def test_missing_shipping_still_allows_supplemental_order_query(self):
        self.setup_data("products.csv", "ref,user,item\nA1,C,置物架\nA2,D,书柜",
                        kind="orders", id="ref", owner="user", fields={"商品": "item"})
        src = MappedSource(self.manifest, owner="C")
        client = Mock()
        create = client.chat.completions.create
        create.side_effect = [plan(("get_logistics", "00001")), lookup(("get_order", "00001")),
                              answer("置物架，物流暂时无法核实。")]
        result = external.consult(src, "00001物流和商品", DeepSeek(client))
        self.assertEqual(result["records"], ["get_order:00001"])
        self.assertEqual(result["errors"], ["get_logistics"])
        self.assertEqual(create.call_count, 3)
        first = json.loads(create.call_args_list[1].kwargs["messages"][1]["content"])
        self.assertNotIn("未能核实的单号（不推断原因）", first["证据范围与缺口"])
        self.assertTrue(first["可补查"])
        data = json.loads(create.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(records(data)[0]["记录"], {"商品": "置物架"})
        gaps = data["证据范围与缺口"]
        self.assertNotIn("未能核实的单号（不推断原因）", gaps)
        self.assertEqual(gaps["本轮未取得结果"][0]["结果"], "字段缺失")
        self.assertNotIn("书柜", str(create.call_args_list))

    def test_nested_date_and_visibility(self):
        doc = {"data":[{"name":"换修政策","term":{"text":"原政策"},"from":"2021-01-01","end":"2023-05-01"},
                       {"name":"换修政策","term":{"text":"新政策"},"from":"2023-05-01","end":None}]}
        self.setup_data("policies.json", json.dumps(doc), kind="documents", public=True, rows="data",
                        title="name", text="term.text", valid_from="from", valid_until="end")
        with self.assertRaises(ValueError):
            MappedSource(self.manifest)
        src = MappedSource(self.manifest, as_of=date(2023,5,1))
        self.assertEqual(src.documents,[("换修政策","新政策")])
        self.assertEqual(src.knowledge().candidates("换修政策")[0]["text"],"新政策")

    def test_generic_private_records_and_logs(self):
        self.setup_data("cases.jsonl", '{"user":"a","item":"设备巡检","result":"客户专有记录","token":"private"}\n',
                        kind="records", owner="user", title="item", fields={"判定":"result"})
        src = MappedSource(self.manifest,owner="a")
        self.assertNotIn("private", str(src.documents))
        with self.assertRaises(ValueError):
            MappedSource(self.manifest,owner="b")
        args = Namespace(command="mapped", config=self.manifest, owner="a", as_of=None, question="设备巡检",
                         knowledge=None, live=False)
        with redirect_stdout(io.StringIO()):
            for _ in range(2):
                external.logged(args,self.folder/"logs")
        logs = list((self.folder/"logs").glob("*.jsonl"))
        self.assertEqual(len(logs),2)
        for f in logs:
            text = f.read_text(encoding="utf-8")
            self.assertNotIn("客户专有记录",text)
            self.assertEqual(json.loads(text.splitlines()[-1])["result"]["hits"],1)

    def test_sqlite_and_other_documents(self):
        with closing(sqlite3.connect(self.folder/"test.db")) as db:
            db.execute("CREATE TABLE rules(header, body)")
            db.execute("INSERT INTO rules VALUES ('维护', '每年一次')")
            db.commit()
        self.setup_data("test.db",None,kind="documents",table="rules",public=True,title="header",text="body")
        self.assertEqual(MappedSource(self.manifest).documents,[("维护","每年一次")])
        for suffix, body in [("md","## 维护\n每年一次"),("txt","每年一次"),("tsv","title\ttext\n维护\t每年一次")]:
            self.setup_data("guide."+suffix, body, kind="documents", public=True)
            self.assertEqual(MappedSource(self.manifest).documents[0][1],"每年一次")

    def test_deny_public_orders_and_missing_fields(self):
        self.setup_data("one.json",'[{"id":"a"}]',kind="orders", public=True, id="id", fields={})
        with self.assertRaises(ValueError):
            MappedSource(self.manifest)
        self.setup_data("one.json",None,kind="documents", public=True)
        with self.assertRaises(ValueError):
            MappedSource(self.manifest)

    def test_official_benchmark_held_back(self):
        with self.assertRaises(ValueError):
            list(tau.tasks("tau-zh",split="test"))


@unittest.skipUnless(orders.DATABASE.is_file(), "未安装外部数据集")
class ExternalTests(unittest.TestCase):
    def test_data_and_splits(self):
        summary = external.check()
        self.assertEqual(summary["orders"],{"tau-en":1000, "tau-zh":1000, "olist":99441})
        train = list(tau.tasks("tau-zh"))
        self.assertEqual(len(train),28)
        self.assertFalse(set(t["canonical"] for t in train) & set(tau.load(tau.ROOT/tau.RETAIL/"split_tasks.json")["test"]))
        self.assertIn("Asia/Shanghai",tau.policy("tau-zh"))
        self.assertNotIn("Asia/Shanghai",tau.policy("tau-en"))

    def test_workflow_uses_bound_records_only(self):
        for source, currency in [("tau-zh","CNY"),("tau-en","USD"),("olist","BRL")]:
            with self.subTest(source=source):
                reader = orders.Reader(source,"00001")
                client = Mock()
                create = client.chat.completions.create
                create.side_effect = [plan(("get_order","00001"),("get_logistics","00001"),
                                           ("search_policy","{商品} policy")),
                                      answer("资料已核对")]
                result = external.consult(reader,"查询订单00001的商品和物流",DeepSeek(client))
                self.assertEqual(result["records"],["get_order:00001","get_logistics:00001"])
                packet = json.loads(create.call_args_list[1].kwargs["messages"][1]["content"])
                self.assertIn(currency,str(packet))
                for field in ("evaluation_criteria","服务端资格判断"):
                    self.assertNotIn(field, str(packet))
                for row in packet["分单事实与历史快照"]["00001"]["本轮"]:
                    self.assertFalse({"address","customer_id","payment_method_id"} & row["记录"].keys())
                create.side_effect = [plan(branch="operation")]
                result = external.consult(reader,"申请退款00001",DeepSeek(client))
                self.assertEqual(result["outcome"],"blocked")
                self.assertEqual(create.call_count,3)
