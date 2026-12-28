"""只用合成会话。禁止在测试套件中读取真实留出数据。"""
from tests.replay import setUpModule, tearDownModule
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from experiments import csds, csds_eval
from experiments.api import create_app
from harness.service import Service
from harness.store import Store


def case(key, question, answer="仅客服可见", label="配送周期"):
    return dict(Session_id="private-"+key, QRole="用户",
                Dialogue=[dict(turn=0, speaker="Q", utterance=question),
                          dict(turn=1, speaker="A", utterance=answer)],
                QA=[dict(intent=label, QueSumm="标注问题", AnsSummLong=answer,
                         QueSummUttIDs=[0], AnsSummLongUttIDs=[1])],
                FinalSumm=["金标准"])


class CSDS(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name)
        self.root = self.source / "isolated"
        mocked = patch.object(csds, "FILES", {})
        mocked.start()
        self.addCleanup(mocked.stop)
        self.put("train", [case("a", "配送几天"), case("b", "配送多久")])
        self.put("val", [case("c", "配 送 要 几 天 12345678")])
        self.put("test", [case("d", "封存合成内容", label="封存独有主题")])

    def put(self, split, rows):
        raw = json.dumps(rows, ensure_ascii=False).encode()
        (self.source / (split+".json")).write_bytes(raw)
        csds.FILES[split] = (len(rows), "mock", sha256(raw).hexdigest())

    def install(self):
        return csds.ingest(self.root, self.source)

    def test_disjoint_index_rebuild_and_integrity(self):
        self.assertFalse(csds.status(self.root)["available"])
        data = self.install()
        self.assertEqual(data["splits"]["train"], dict(sessions=2, turns=4, pairs=2))
        with closing(csds.connect(self.root)) as db:
            rows = list(db.execute("SELECT split, payload FROM cases"))
            self.assertEqual(len(rows), 3)
            self.assertNotIn("封存", str(rows))
            self.assertIn("金标准", str(rows))
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("DELETE FROM cases")
        with self.assertRaises(LookupError):
            csds.preview(self.root, "test", 1)
        (self.source / "val.json").write_bytes((self.source / "test.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.install()
        self.assertEqual(csds.preview(self.root, "val", 1)["number"], 1)

    def test_reject_duplicate_session_or_normalized_dialogue(self):
        for duplicate in (case("a", "独立文本"), case("x", "配 送 几 天")):
            self.put("test", [duplicate])
            with self.assertRaisesRegex(ValueError, "重复"):
                self.install()
            self.assertFalse((self.root / "dev.sqlite").exists())

    def test_validation_never_reads_holdout_or_fits_validation(self):
        self.install()
        csds.raw_path(self.root, "test").unlink()
        with patch.object(csds_eval, "agent_topics", return_value={"配送时效"}) as agent:
            report = csds.run(self.root)
            agent.assert_called_once_with(["配送要几天12345678"])
        self.assertEqual(report, csds.status(self.root)["validation"])
        self.assertEqual(report["metrics"]["agent_offline"]["topic_recall"]["rate"], 1)
        self.assertEqual(report["metrics"]["train_centroids"]["top1_hit"]["hits"], 1)
        self.assertNotIn("12345678", str(report))
        csds.raw_path(self.root, "val").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            csds.run(self.root)

    def test_only_questions_and_no_gold_leaking_to_predictions(self):
        row = case("a", "配 送 多 久")
        row["QA"] += [{"Topic": "申请退款"}, {"intent": ""}, {"intent": "配送周期"}]
        model = unittest.mock.Mock(size=2, classes=1)
        model.predict.return_value = ["配送周期"]
        with patch.object(csds_eval, "agent_topics", return_value={"配送时效"}):
            result = csds_eval.evaluate(model, [row])
        model.predict.assert_called_once_with(["配送多久"])
        self.assertEqual(result["blank_pairs"], 1)
        self.assertEqual(result["agent_offline"]["topic_recall"]["rate"], .5)
        self.assertEqual(result["agent_offline"]["multi_all_recalled"]["rate"], 0)
        self.assertEqual(result["train_centroids"]["recall_at_3"]["total"], 2)
        self.assertEqual(result["train_centroids"]["mapped_top3"], result["agent_offline"])
        self.assertIsNone(csds_eval.evaluate(model, [])["agent_offline"]["topic_recall"]["rate"])

    def test_fallback_is_scored_on_question_evidence_only(self):
        row = case("a", "明 天 到 吗")
        row["Dialogue"].append(dict(turn=2, speaker="Q", utterance="第二句"))
        model = unittest.mock.Mock()
        model.ranked.return_value = [("配送周期", .5), ("拒收", .1)]
        result = csds_eval.fallback_metrics(model, [row])
        self.assertEqual([c.args for c in model.ranked.call_args_list], [(["明天到吗"],), (["第二句"],)])
        self.assertEqual(result["acceptance"]["hits"], 2)
        self.assertEqual(result["mapped_evidence_match"], dict(hits=1, total=1, rate=1.0))

    def test_final_needs_validation_and_matching_version_and_locks_once(self):
        self.install()
        version = csds.protocol()
        lock = self.root / "sealed/final.lock"
        with self.assertRaises(ValueError):
            csds.run(self.root, final=True, confirm=version)
        csds.run(self.root)
        with patch.object(csds, "protocol", return_value="changed"):
            self.assertIsNone(csds.validation(self.root))
            for value in (version, "changed"):
                with self.assertRaises(ValueError):
                    csds.run(self.root, final=True, confirm=value)
        self.assertFalse(lock.exists())
        report = csds.run(self.root, final=True, confirm=version)
        self.assertEqual(report["split"], "test")
        self.assertNotIn("封存", str(report))
        self.assertEqual(report["metrics"]["train_centroids"]["classes"], 1)
        self.install()
        self.assertTrue(lock.exists())
        self.assertTrue(csds.status(self.root)["test"]["completed"])
        with self.assertRaisesRegex(ValueError, "锁定"):
            csds.run(self.root, final=True, confirm=version)

    def test_final_failure_stays_locked(self):
        self.install()
        version = csds.run(self.root)["protocol"]
        csds.raw_path(self.root, "test").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            csds.run(self.root, final=True, confirm=version)
        self.assertTrue(csds.status(self.root)["test"]["locked"])
        self.assertFalse(csds.status(self.root)["test"]["completed"])

    def test_staff_api_has_no_test_split_or_live_model(self):
        self.install()
        store = Store(":memory:")
        self.addCleanup(store.db.close)
        service = Service(store)
        app = create_app(service, "password", csds_root=self.root)
        path = "/api/operations/csds"
        with TestClient(app) as client, patch.object(service, "chat", create=True) as chat:
            self.assertEqual(client.get(path).status_code, 403)
            self.assertEqual(client.get(path+"/train/1").status_code, 403)
            client.headers["Authorization"] = "Bearer password"
            self.assertNotIn("封存", client.get(path).text)
            self.assertEqual(client.get(path+"/test/1").status_code, 422)
            self.assertEqual(client.get(path+"/train/0").status_code, 404)
            self.assertEqual(client.get(path+"/val/2").status_code, 404)
            response = client.get(path+"/val/1")
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertNotIn("12345678", response.text)
            self.assertNotIn("private-", response.text)
            self.assertEqual(response.json()["references"][0]["evidence"], [0, 1])
            chat.assert_not_called()
