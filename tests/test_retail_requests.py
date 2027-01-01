"""独立办理结构、模型缺参复核、确认前的权限和预算边界。"""
import json
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from harness.api import create_app
from harness.common import Blocked
from harness.model import DeepSeek
from harness.retail_actions import confirm, propose
from harness.retail_requests import chat_schema, validate_request
from harness.service import Service
from harness.store import Store
from tests.model_stub import answer, lookup, plan, step, without_write_flag
from tests.retail_helpers import customer


class RetailRequests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.owner, self.sid, self.oid, self.token = customer(self.store)
        client = Mock()
        self.calls = client.chat.completions.create
        self.service = Service(self.store, DeepSeek(client))
        self.question = "我下错单了，帮我取消订单 " + self.oid
        self.partial = dict(action="cancel", order_id=self.oid)
        self.cancel = dict(**self.partial, reason="ordered by mistake")
        self.plan = without_write_flag(plan(("get_order", self.oid), branch="operation"))

    @staticmethod
    def draft(fields):
        return step("answer", action="propose", transaction=fields)

    def chat(self, *replies, key=None):
        self.calls.reset_mock()
        self.calls.side_effect = replies
        return self.service.chat(self.owner, self.sid, self.question, request_id=key)

    def test_each_business_has_its_own_required_fields_and_rejects_other_fields(self):
        addr = dict(country="中国", state="广东省", city="深圳市", address1="测试路", address2="", zip="000000")
        forms = {
            "cancel": self.cancel,
            "payment": dict(action="payment", order_id=self.oid, payment="P2"),
            "modify": dict(action="modify", order_id=self.oid, lines=[1], replacements=["S0001"], payment="P1"),
            "exchange": dict(action="exchange", order_id=self.oid, lines=[1], replacements=["S0001"], payment="P1"),
            "return": dict(action="return", order_id=self.oid, lines=[1], payment="P1"),
            "address": dict(action="address", address=addr),
            "shipping": dict(action="shipping", order_id=self.oid, address=addr),
        }
        app = create_app(self.service)
        url = "/api/retail/proposals"
        spec = app.openapi()
        body = spec["paths"][url]["post"]["requestBody"]["content"]["application/json"]["schema"]
        self.assertEqual(body["discriminator"]["propertyName"], "action")
        mapping = body["discriminator"]["mapping"]
        self.assertEqual(set(mapping), set(forms))
        self.assertEqual(len(set(mapping.values())), 7)
        branches = {b["properties"]["action"]["enum"][0]: b for b in chat_schema()["oneOf"]}
        self.assertEqual(set(branches), set(forms) - {"address", "shipping"})
        api = TestClient(app, headers={"X-Customer-Token": self.token})
        self.addCleanup(api.close)
        for kind, valid in forms.items():
            with self.subTest(kind=kind):
                self.assertEqual(validate_request(valid).model_dump(), valid)
                schema = spec["components"]["schemas"][mapping[kind].split("/")[-1]]
                for branch in [schema] + ([branches[kind]] if kind in branches else []):
                    self.assertEqual(set(branch["required"]), set(valid))
                    self.assertEqual(set(branch["properties"]), set(valid))
                    self.assertFalse(branch["additionalProperties"])
                for field in valid:
                    partial = valid.copy()
                    del partial[field]
                    self.assertEqual(api.post(url, json=partial).status_code, 422, field)
                foreign = {"payment": "P1"} if kind == "cancel" else {"reason": "no longer needed"}
                self.assertEqual(api.post(url, json={**valid, **foreign}).status_code, 422)
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_invalid_field_values_and_mismatched_replacements(self):
        item = dict(action="modify", order_id=self.oid, lines=[1], replacements=["S0001"], payment="P1")
        bad = [dict(self.cancel, reason=reason) for reason in ("", None, "other")]
        bad += [dict(self.cancel, order_id="000"), dict(self.cancel, accepted=True),
                dict(action="address", address=dict(country="中国", state="省", city="市", address1="  ", zip="0")),
                dict(item, payment="P0"), dict(item, payment=1), dict(item, replacements=["other"])]
        for kind in ("modify", "exchange"):
            bad.extend(dict(item, action=kind, replacements=codes) for codes in ([], ["S0001", "S0002"]))
        for lines in ([], [0], [-1], [True], [1.0], ["1"], [1, 1], list(range(1, 22))):
            bad.append(dict(action="return", order_id=self.oid, payment="P1", lines=lines))
        for payload in bad:
            with self.subTest(payload=payload), self.assertRaises(Blocked):
                validate_request(payload)

    def test_missing_reason_rechecked_once_then_preview_only(self):
        result = self.chat(self.plan, self.draft(self.partial), self.draft(self.cancel), key="preview")
        self.assertEqual(result["outcome"], "confirm")
        self.assertEqual(self.calls.call_count, 3)
        self.assertEqual([e["fields"] for e in result["inference"] if e["stage"] == "draft_repair"], [["reason"]])
        retry = self.calls.call_args.kwargs
        data = json.loads(retry["messages"][1]["content"])
        self.assertFalse(data["可补查"])
        self.assertEqual(data["办理草稿核对"]["缺少字段"], ["reason"])
        fields = retry["tools"][0]["function"]["parameters"]["properties"]
        self.assertEqual(set(fields["action"]["enum"]), {"propose", "clarify"})
        self.assertEqual(fields["transaction"], chat_schema("cancel"))
        self.assertEqual(len(fields["transaction"]["oneOf"]), 1)
        self.assertEqual(json.loads(self.store.rows("SELECT request FROM retail_quotes")[0]["request"]), self.cancel)
        self.assertEqual(self.service.chat(self.owner, self.sid, self.question, request_id="preview"), result)
        self.assertEqual(self.calls.call_count, 3)
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))
        self.assertFalse(self.store.refunds())

    def test_recheck_does_not_guess_or_change_user_choices(self):
        self.question = "取消订单 " + self.oid
        result = self.chat(self.plan, self.draft(self.partial), answer("请提供取消原因", action="clarify"))
        self.assertEqual(result["outcome"], "clarify")
        self.assertIn("取消原因", result["answer"])
        for draft, retry in (
            (self.partial, dict(action="payment", order_id=self.oid, payment="P1")),
            (dict(action="modify", order_id=self.oid, lines=[1]),
             dict(action="modify", order_id=self.oid, lines=[2], replacements=["S0003"], payment="P1")),
        ):
            with self.subTest(action=draft["action"]):
                result = self.chat(self.plan, self.draft(draft), self.draft(retry))
                self.assertEqual(result["outcome"], "clarify")
                self.assertTrue(any(e.get("reason") == "changed_selection" for e in result["inference"]))
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_bad_or_unauthorized_drafts_do_not_trigger_recheck_or_expose_values(self):
        for draft in (dict(self.cancel, reason="private-value"), dict(self.cancel, accepted=True),
                      dict(self.cancel, **{"private-value": 1}), dict(self.partial, order_id="99999"),
                      dict(action="shipping", order_id=self.oid), dict(action="address")):
            with self.subTest(draft=draft):
                result = self.chat(self.plan, self.draft(draft))
                self.assertEqual(self.calls.call_count, 2)
                self.assertEqual(result["outcome"], "clarify")
                self.assertNotIn("private-value", str(result))
                self.assertTrue(any(e["stage"] == "draft_rejected" for e in result["inference"]))
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_recheck_stops_after_session_revocation(self):
        def expire_session(**kwargs):
            if self.calls.call_count == 1:
                return self.plan
            with self.store.transaction() as db:
                db.execute("DELETE FROM retail_sessions WHERE sid=?", (self.sid,))
            return self.draft(self.partial)

        self.calls.side_effect = expire_session
        result = self.service.chat(self.owner, self.sid, self.question)
        self.assertEqual(self.calls.call_count, 2)
        self.assertEqual(result["outcome"], "blocked")
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_failed_recheck_keeps_original_missing_field_and_does_not_write(self):
        result = self.chat(self.plan, self.draft(self.partial), TimeoutError("private-value"))
        self.assertEqual(self.calls.call_count, 3)
        self.assertEqual(result["outcome"], "clarify")
        self.assertTrue(result["degraded"])
        self.assertIn("取消原因", result["answer"])
        self.assertNotIn("private-value", str(result))
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_recheck_after_lookup_and_plan_repair_never_executes(self):
        bad = plan(("get_order", self.oid), branch="operation", output={"mode": "bad", "fields": []})
        incomplete = self.draft(self.partial)
        result = self.chat(self.plan, incomplete, incomplete)
        self.assertEqual(self.calls.call_count, 3)
        self.assertEqual(result["outcome"], "clarify")
        self.assertIn("取消原因", result["answer"])
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))
        for replies in ((self.plan, lookup(("get_profile", "self"))), (bad, self.plan)):
            with self.subTest(first=replies[0]):
                result = self.chat(*replies, incomplete, self.draft(self.cancel))
                self.assertEqual(self.calls.call_count, 4)
                self.assertEqual(result["outcome"], "confirm")
                self.assertEqual(result["transaction_status"], "awaiting_confirmation")
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))
        self.assertFalse(self.store.refunds())

    def test_persisted_parameters_revalidated_before_confirmation(self):
        q = propose(self.store, self.owner, self.sid, validate_request(self.cancel))
        with self.store.transaction() as db:
            db.execute("UPDATE retail_quotes SET request=? WHERE id=?", (json.dumps(self.partial), q["id"]))
        with self.assertRaises(Blocked):
            confirm(self.store, self.owner, self.sid, q["id"], True)
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))
        self.assertFalse(self.store.refunds())
