"""全业务契约。使用内存零售快照和模型替身，不调用真实模型或修改工作库。"""
from dataclasses import replace
import json
from typing import Annotated, Literal
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from harness import retail_data as data, retail_policy
from harness.api import create_app
from harness.common import Blocked
from harness.model import DeepSeek
from harness.retail.base import Control
from harness.retail.forms import available_forms
from harness.retail.registry import CHAT_FORMS, FORMS, OPERATIONS, register
from harness.retail_actions import Request, evaluate
from harness.retail_requests import chat_schema, discover
from harness.service import Service
from harness.state import ToolResult, Turn
from harness.store import Store
from tests.model_stub import answer, lookup, step
from tests.retail_helpers import customer, policy_plan as plan, search


class RegistryContracts(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.addCleanup(self.store.db.close)
        self.owner, self.sid, self.oid, token = customer(self.store)
        self.client = Mock()
        self.service = Service(self.store, DeepSeek(self.client))
        self.api = TestClient(create_app(self.service), headers={"X-Customer-Token": token})
        self.addCleanup(self.api.close)
        self.path = "/api/retail/actions"

    def test_registration_rejects_duplicate_or_unsafe_declarations(self):
        op = OPERATIONS["cancel"]

        class BadChoice(op.form):
            reason: Annotated[Literal["a", "b"], Control("choice", "选项", (("a", "选项一"),))]

        class BadField(op.form):
            reason: Annotated[str, Control("payment", "选项")]

        with self.assertRaises(TypeError):
            OPERATIONS["cancel"] = op
        for declarations in [(op, op), (replace(op, sections=()),),
                             (replace(op, form=BadChoice),), (replace(op, form=BadField),),
                             (replace(OPERATIONS["shipping"], chat=True),),
                             (replace(OPERATIONS["address"], chat=True),),
                             (replace(op, payment_error=lambda *_: ""),)]:
            with self.subTest(items=declarations), self.assertRaises(ValueError):
                register(*declarations)

    def test_all_presentations_are_derived_from_the_same_contract(self):
        spec = self.api.app.openapi()["components"]["schemas"]
        model = {branch["properties"]["action"]["enum"][0]: branch for branch in chat_schema()["oneOf"]}
        self.assertEqual(set(model), set(CHAT_FORMS))
        self.assertEqual(set(OPERATIONS), set(FORMS))
        self.assertEqual(len(OPERATIONS), 7)
        self.assertNotIn("address", json.dumps(model))
        for key, op in OPERATIONS.items():
            with self.subTest(action=key):
                self.assertIs(op.form, FORMS[key])
                self.assertEqual(retail_policy.workbench(key)["试算时还需核验"],
                                 [c.label for c in op.controls.values()])
                self.assertEqual(set(spec[op.form.__name__]["properties"]), set(op.form.model_fields))
                if op.chat:
                    self.assertEqual(set(model[key]["properties"]), set(op.form.model_fields))
                    self.assertEqual(model[key]["description"], op.label)
                    self.assertEqual(set(model[key]["required"]), set(spec[op.form.__name__]["required"]))
                else:
                    self.assertNotIn(key, model)
                order = None
                if op.order_bound:
                    row = self.store.rows("SELECT id,owner FROM orders WHERE status=? ORDER BY id LIMIT 1",
                                          data.STATUS[op.form.expected_status])[0]
                    owner = row["owner"]
                    order = data.order_for(self.store.db, owner, row["id"])[1]
                else:
                    owner = self.owner
                user = data.customer(self.store.db, owner)[0]
                form = next(x for x in available_forms(user, order) if x["action"] == key)
                actual = {f["name"] for f in form["fields"]} | {f["paired"] for f in form["fields"] if "paired" in f}
                self.assertEqual(actual, set(op.form.model_fields) - {"action", "order_id"})
                for f in form["fields"]:
                    self.assertIn(f["kind"], ("address", "select", "lines"))
                    if f["name"] in op.choices:
                        self.assertEqual(f["options"], op.choices[f["name"]])
                        self.assertEqual(list(f["options"]), model[key]["properties"][f["name"]]["enum"])
                    if f["kind"] == "address":
                        inputs = f["inputs"]
                        self.assertEqual({i["name"] for i in inputs}, set(spec["Address"]["properties"]))
                        self.assertEqual({i["name"] for i in inputs if i["required"]}, set(spec["Address"]["required"]))

    def test_local_form_discovery_is_authenticated_owner_scoped_and_read_only(self):
        foreign = self.store.rows("SELECT id FROM orders WHERE owner<>? LIMIT 1", self.owner)[0]["id"]
        self.assertEqual(self.api.get(self.path, params={"order_id": foreign}).status_code, 404)
        account = self.api.get(self.path).json()
        self.assertEqual([f["action"] for f in account], ["address"])
        orders = self.api.get(self.path, params={"order_id": self.oid}).json()
        self.assertEqual([f["action"] for f in orders], ["cancel", "shipping", "payment", "modify"])
        detail = self.api.get("/api/retail/orders/" + self.oid).json()
        payment = next(f for f in orders if f["action"] == "payment")
        self.assertNotIn(detail["支付方式"], payment["fields"][0]["options"])
        self.assertNotIn(detail["原单号"], json.dumps(orders))
        self.assertNotIn(detail["收货地址"]["address1"], json.dumps(orders, ensure_ascii=False))
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))
        self.api.post("/api/retail/logout", json={})
        self.assertEqual(self.api.get(self.path).status_code, 401)

    def test_product_lookup_by_code_is_exact_and_name_lookup_keeps_alternatives(self):
        rows = self.store.rows("SELECT code, name FROM retail_skus ORDER BY code")
        for row in rows:
            result = data.read(self.store.db, self.owner, "get_product", row["code"])
            variants = result["相关规格（最多12项）"]
            self.assertEqual([item["规格号"] for item in variants], [row["code"]])
            self.assertEqual(variants[0]["商品"], row["name"])
        largest = self.store.rows("SELECT name FROM retail_skus GROUP BY name ORDER BY COUNT(*) DESC LIMIT 1")[0]
        choices = data.read(self.store.db, self.owner, "get_product", largest["name"])
        self.assertEqual(len(choices["相关规格（最多12项）"]), 12)
        code = choices["相关规格（最多12项）"][0]["规格号"]
        local_options = self.api.get("/api/retail/products", params={"q": code}).json()
        self.assertGreater(len(local_options), 12)

    def test_replacement_candidates_are_lazy_and_owner_scoped(self):
        foreign = self.store.rows("SELECT id FROM orders WHERE owner<>? LIMIT 1", self.owner)[0]["id"]
        with patch.object(data, "product_skus", wraps=data.product_skus) as loader:
            for oid, action, status in ((self.oid, None, 200), (self.oid, "exchange", 200),
                                        (self.oid, "unknown", 200), (foreign, "modify", 404)):
                args = {"order_id": oid}
                if action:
                    args["action"] = action
                reply = self.api.get(self.path, params=args)
                self.assertEqual(reply.status_code, status)
                if action and status == 200:
                    self.assertEqual(reply.json(), [])
            loader.assert_not_called()
            response = self.api.get(self.path, params={"order_id": self.oid, "action": "modify"})
            self.assertEqual(response.status_code, 200)
            spec, = response.json()
            self.assertEqual(spec["action"], "modify")
            self.assertTrue(loader.called)
        order = data.details(self.store.db, self.owner, self.oid)
        choices = next(f["options"] for f in spec["fields"] if f.get("paired"))
        self.assertEqual(set(choices), {str(item["行号"]) for item in order["明细"]})
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_all_order_buttons_and_replacement_options_match_transaction_rules(self):
        db = self.store.db
        expected = {"pending": ["cancel", "shipping", "payment", "modify"], "delivered": ["return", "exchange"]}
        exercised = set()
        for row in self.store.rows("SELECT owner,id FROM orders ORDER BY id"):
            owner, oid = row["owner"], row["id"]
            user = data.customer(db, owner)[0]
            order = data.order_for(db, owner, oid)[1]
            menu = available_forms(user, order)
            self.assertEqual([f["action"] for f in menu], expected.get(order["status"], []), oid)
            for spec in menu:
                if not any(f.get("paired") for f in spec["fields"]):
                    continue
                action = spec["action"]
                full, = available_forms(user, order, action=action, load_skus=lambda key: data.product_skus(db, key))
                choices = next(f["options"] for f in full["fields"] if f.get("paired"))
                detail = data.details(db, owner, oid)
                for line in detail["明细"]:
                    number = line["行号"]
                    candidates = data.variants(db, line["规格号"], limit=100)
                    allowed = []
                    for v in candidates:
                        request = Request(action=action, order_id=oid, lines=[number],
                                          replacements=[v["规格号"]], payment=detail["支付方式"])
                        try:
                            evaluate(db, owner, request)
                        except Blocked as exc:
                            if str(exc) != "礼品卡余额不足":
                                self.assertEqual(str(exc), "只能选择同一商品的其他在售规格")
                                exercised.add((action, False))
                                continue
                        # 候选与支付方式独立。余额不足时仍应能改选其他支付方式。
                        exercised.add((action, True))
                        allowed.append({k: v[k] for k in ("规格号", "选项", "单价元")})
                    self.assertEqual(choices[str(number)], allowed, (action, oid, number))
        self.assertEqual(exercised, {(key, ok) for key in ("modify", "exchange") for ok in (True, False)})

    def test_payment_choices_match_transaction_rules_with_balance_checked_at_preview(self):
        exercised = set()
        for row in self.store.rows("SELECT owner,id FROM orders WHERE status IN ('待处理','已送达')"):
            owner, oid = row["owner"], row["id"]
            user = data.customer(self.store.db, owner)[0]
            order = data.order_for(self.store.db, owner, oid)[1]
            for f in available_forms(user, order):
                action = f["action"]
                if not OPERATIONS[action].payment_error:
                    continue
                offered = next(x for x in f["fields"] if x["name"] == "payment")["options"]
                for code in data.methods(user):
                    args = dict(action=action, order_id=oid, payment=code)
                    if "lines" in FORMS[action].model_fields:
                        args["lines"] = [1]
                    try:
                        evaluate(self.store.db, owner, Request(**args))
                        eligible = True
                    except Blocked as exc:
                        eligible = str(exc) == "礼品卡余额不足"
                    self.assertEqual(code in offered, eligible)
                    exercised.add((action, eligible))
        self.assertEqual(exercised, {(action, ok) for action in ("return", "payment") for ok in (True, False)})

    def chat(self, *responses):
        calls = self.client.chat.completions.create
        calls.reset_mock()
        calls.side_effect = responses
        result = self.service.chat(self.owner, self.sid, "核对本次申请 " + self.oid)
        offered = []
        for call in calls.call_args_list:
            fn = call.kwargs["tools"][0]["function"]
            if fn["name"] == "answer":
                fields = fn["parameters"]["properties"]
                branches = fields.get("transaction", {}).get("oneOf", [])
                offered.append({x["properties"]["action"]["enum"][0] for x in branches})
                self.assertEqual(bool(branches), "propose" in fields["action"]["enum"])
        return result, offered

    def test_business_discovery_uses_current_evidence_and_supports_more_queries(self):
        order = dict(tool="get_order", argument=self.oid)
        r, menus = self.chat(plan(search("modify"), route="operation", forbid=False),
                             lookup(("get_order", self.oid)),
                             step("answer", action="lookup", queries=[search("payment")]),
                             answer("请核对", action="clarify"))
        self.assertEqual(menus, [set(), {"modify"}, {"modify", "payment"}])
        self.assertFalse(r["degraded"])
        r, menus = self.chat(plan(order, route="operation", forbid=False), answer("请补充", action="clarify"))
        self.assertEqual(menus, [{"cancel", "payment", "modify"}])
        self.assertNotIn("proposal", r)
        self.assertFalse(self.store.rows("SELECT * FROM retail_events"))

    def test_discovery_rejects_missing_or_mismatched_order_evidence(self):
        turn = Turn(self.owner, self.sid, "", {}, "v4")
        turn.execution.retail = turn.execution.allow_proposal = True
        turn.execution.branch = "operation"
        for record in ({"单号": self.oid}, {"原始状态": "pending"},
                       {"单号": self.oid, "原始状态": "unknown"}, {"单号": "other", "原始状态": "pending"}):
            turn.evidence.calls = [ToolResult("get_order", {"order_id": self.oid}, record)]
            self.assertEqual(discover(turn), ())
        for name, form in CHAT_FORMS.items():
            record = {"单号": self.oid, "原始状态": form.expected_status}
            turn.evidence.calls = [ToolResult("get_order", {"order_id": self.oid}, record),
                                   ToolResult("search_policy", {"business": name}, [{"text": "政策"}])]
            self.assertEqual(discover(turn), (name,))
            turn.execution.allow_proposal = False
            self.assertEqual(discover(turn), ())
            turn.execution.allow_proposal = True

    def test_non_strict_clients_cannot_inject_unoffered_business(self):
        for key in ("payment", "shipping", "return"):
            with self.subTest(action=key):
                r, menus = self.chat(
                    plan(dict(tool="get_order", argument=self.oid), search(key), route="operation", forbid=False),
                    step("answer", action="propose", transaction=dict(
                        action="cancel", order_id=self.oid, reason="no longer needed")))
                self.assertEqual(menus, [{"payment"} if key == "payment" else set()])
                self.assertNotIn("proposal", r)
                self.assertEqual(r["transaction_status"], "not_submitted")
        self.assertFalse(self.store.rows("SELECT * FROM retail_quotes"))

    def test_status_change_removes_buttons_and_blocks_stale_forms(self):
        payload = dict(action="cancel", order_id=self.oid, reason="no longer needed")
        quote = self.api.post("/api/retail/proposals", json=payload).json()
        url = "/api/retail/proposals/" + quote["id"] + "/confirm"
        self.assertEqual(self.api.post(url, json={"accepted": True}).status_code, 200)
        self.assertEqual(self.api.get(self.path, params={"order_id": self.oid}).json(), [])
        self.assertEqual(self.api.post("/api/retail/proposals", json=payload).status_code, 409)
        self.assertEqual(self.api.post(url, json={"accepted": True}).status_code, 200)
        self.assertEqual(len(self.store.refunds()), 1)
