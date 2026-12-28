from tests.replay import setUpModule, tearDownModule
import csv
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from contextlib import closing
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from experiments import olist
from experiments.api import create_app
from experiments.olist_replay import backtest, investigate_week, timeline
from harness.service import Service
from harness.store import Store


def fixture(path):
    tables = {name:[] for name in olist.FIELDS}
    tables["customers"] = [["buyer","unique","00123","city","RJ"]]
    tables["geolocation"] = [["00123",1,2,"city","RJ"]]
    tables["sellers"] = [["vendor","00100","city","SP"]]
    tables["categories"] = [["mesa","table"]]
    tables["products"] = [["p","mesa",4,2,1,2,3,4,5]]
    for i in range(460):
        day = "2018-03-12" if i<400 else "2018-03-20"
        tables["orders"].append([i,"buyer","delivered",day,day,day,day,
                                 day if i<400 else "2018-03-19"])
        tables["order_items"].append([i,1,"p","vendor",day,29,3])
    tables["orders"].append([999,"buyer","canceled","2018-03-12","","","","2018-03-12"])
    tables["order_items"].append([400,2,"p","vendor","2018-03-22",11,2])
    tables["order_payments"] = [[400,1,"credit_card",1,29],[400,2,"voucher",1,3]]
    tables["order_reviews"] = [
        ["later",400,1,"private","private","2018-04-01","2018-04-01"],
        ["first",400,4,"private","private","2018-03-20","2018-03-25 23:59:59"],
        ["future",401,1,"private","private","2018-03-20","2018-03-26 00:00:00"]]
    with zipfile.ZipFile(path,"w") as zipf:
        for name, rows in tables.items():
            content = io.StringIO()
            csv.writer(content).writerows([olist.FIELDS[name].split(), *rows])
            zipf.writestr(olist.filename(name),content.getvalue().encode("utf-8-sig"))


class OlistTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        archive = Path(temp.name)/"demo.zip"
        self.path = Path(temp.name)/"demo.sqlite"
        fixture(archive)
        self.counts = olist.build(archive,self.path)

    def test_grain_dates_and_readonly(self):
        self.assertEqual(self.counts["orders"],461)
        self.assertEqual(self.counts["deliveries"],460)
        with closing(olist.connect(self.path)) as db:
            weeks = timeline(db,"arrived")
            self.assertEqual(weeks[-1]["purchases"],60)
            self.assertTrue(weeks[-1]["alert"])
            info = investigate_week(db,"arrived",date(2018,3,19))
            self.assertEqual(info["current"]["rated"],1)
            self.assertEqual(info["current"]["low"],0)
            self.assertEqual(info["baseline"]["n"],400)
            self.assertEqual(info["investigation"]["target"]["target"],{"region":"RJ"})
            self.assertEqual(investigate_week(db,"due",date(2018,3,19))["current"]["rated"],2)
            self.assertFalse(investigate_week(db,"arrived",date(2018,3,12))["investigation"])
            self.assertEqual(db.execute("SELECT customer_zip_code_prefix FROM customers").fetchone()[0],"00123")
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM orders")
            with self.assertRaises(ValueError):
                timeline(db,"order_id")

    def test_rebuild_failure_preserves_original(self):
        bad = self.path.with_suffix(".bad")
        bad.write_bytes(b"not a dataset")
        with self.assertRaises(ValueError):
            olist.install(bad,self.path,rebuild=True)
        with self.assertRaises(zipfile.BadZipFile):
            olist.build(bad,self.path)
        self.assertEqual(olist.install(database=self.path),self.counts)

    def test_api_missing_auth_and_no_raw_identifiers(self):
        store = Store(":memory:")
        self.addCleanup(store.db.close)
        service = Service(store)
        root = "/api/operations/olist"
        params = "?mode=arrived&week=2018-03-19"
        with TestClient(create_app(service,"test",olist_path=self.path)) as api:
            self.assertEqual(api.get(root).status_code,403)
            self.assertEqual(api.get(root+"/week"+params).status_code,403)
            self.assertEqual(api.post(root+"/investigate"+params).status_code,403)
            api.headers["Authorization"]="Bearer test"
            self.assertTrue(api.get(root).json()["available"])
            self.assertEqual(api.get(root+"?mode=bad").status_code,422)
            self.assertEqual(api.get(root+"/week?week=2018-03-20").status_code,422)
            self.assertEqual(api.post(root+"/investigate"+params).status_code,409)
            result = api.get(root+"/week"+params)
            self.assertEqual(result.status_code,200)
            for text in ("buyer","private","vendor","order_id","refund","complaint","expected_net"):
                self.assertNotIn(text,result.text)
            self.path.rename(self.path.with_suffix(".moved"))
            self.assertEqual(api.get(root).json(),{"available":False})
            self.assertEqual(api.get(root+"/week"+params).status_code,404)
            self.assertFalse(self.path.exists())
            self.assertEqual(len(store.rows("SELECT * FROM orders")),6)

    def test_model_only_receives_historical_aggregates(self):
        prompts = []
        def ask(prompt, data, **kwargs):
            prompts.append(json.dumps(data))
            action = ["category","origin","select/1"][len(prompts)-1]
            return NS(tool_calls=[NS(function=NS(name="investigate",
                        arguments=json.dumps(dict(choice=action))))])
        with closing(olist.connect(self.path)) as db:
            info = investigate_week(db,"arrived",date(2018,3,19),NS(ask=ask))
        report = info["investigation"]
        self.assertEqual(report["selected_by"],"model")
        self.assertEqual(report["target"]["target"],{"category":"table"})
        self.assertEqual(len(prompts),3)
        for key in ("buyer","unique","private","vendor","order_id","future","preview","rating"):
            self.assertNotIn(key, str(prompts))

    @unittest.skipUnless(olist.DATABASE.is_file(),"本机未导入 Olist，CI 仅测试合成样本")
    def test_official_dataset(self):
        with closing(olist.connect()) as db:
            result = backtest(db)
            self.assertEqual(result["counts"]["orders"],99441)
            self.assertEqual(result["counts"]["deliveries"],96470)
            self.assertEqual(result["summary"]["late"]["n"],6534)
            self.assertEqual(result["summary"]["arrived_alerts"],11)
            self.assertEqual(result["summary"]["due_alerts"],8)
            for mode in ("due","arrived"):
                weeks = timeline(db,mode)
                self.assertEqual(sum(w["n"] for w in weeks),96470)
                self.assertEqual(sum(w["purchases"] for w in weeks),99441)
            info = investigate_week(db,"due",date(2018,3,19))
            self.assertEqual(info["current"]["events"],496)
            self.assertEqual(info["baseline"]["events"],710)
            self.assertEqual(info["investigation"]["trace"][0]["groups"][0]["current"]["events"],154)
