"""本地合约测试。python -m tests.retail_ui 用 Node 运行零依赖的 JS 表单测试。"""
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient

from harness import retail_data as data
from harness.api import create_app
from harness.retail.registry import OPERATIONS
from harness.retail_actions import Request, evaluate
from harness.service import Service
from harness.store import Store

ROOT = Path(__file__).resolve().parents[1]


def login(api, store, oid):
    row = store.rows("SELECT owner,email FROM orders o JOIN retail_users u ON o.owner=u.id WHERE o.id=?", oid)[0]
    auth = api.post("/api/retail/auth", json={"email": row["email"]}).raise_for_status().json()
    api.headers["X-Customer-Token"] = auth["token"]
    return row["owner"]


def fixtures():
    """从真实本地接口取得各类控件的描述和模拟数据，不导出登录凭据。"""
    store = Store(":memory:")
    cases = []
    with closing(store.db), closing(TestClient(create_app(Service(store)))) as api:
        def get(path):
            return api.get("/api/retail/" + path).raise_for_status().json()

        for status in ("pending", "delivered"):
            for row in store.rows("SELECT id,owner FROM orders WHERE status=? ORDER BY id", data.STATUS[status]):
                oid, owner = row["id"], row["owner"]
                order = data.details(store.db, owner, oid)
                methods = data.method_info(data.customer(store.db, owner)[0])
                if not 2 <= len(order["明细"]) <= 3:
                    continue
                if not any(m["类型"] != "礼品卡" and key != order["支付方式"] for key, m in methods.items()):
                    continue
                if all(any(v["可选"] and v["选项"] != line["选项"] for v in data.variants(
                        store.db, line["规格号"], limit=100)) for line in order["明细"]):
                    break
            else:
                raise AssertionError("快照缺少可验证多行的订单")
            login(api, store, oid)
            person = get("me")
            person["orders"] = [x for x in person["orders"] if x["单号"] == oid]
            path = "actions?order_id=" + oid
            payload = {"me": person, "actions": get("actions"), "orders/" + oid: get("orders/" + oid), path: get(path)}
            for spec in payload[path]:
                if any("paired" in field for field in spec["fields"]):
                    detail = path + "&action=" + spec["action"]
                    payload[detail] = get(detail)
            cases.append(payload)
    return cases


def verify(submissions):
    assert {s["body"]["action"] for s in submissions} == set(OPERATIONS)
    for case in submissions:
        store = Store(":memory:")
        with closing(store.db), closing(TestClient(create_app(Service(store)))) as api:
            owner = login(api, store, case["oid"])
            body = case["body"]
            op = OPERATIONS[body["action"]]
            assert set(body) == set(op.form.model_fields)
            if "replacements" in body:
                assert len(body["replacements"]) == len(body["lines"]) >= 2
            req = Request(**body)
            _, _, _, preview, receipt = evaluate(store.db, owner, req)
            assert case["decisions"] == [{"accepted": False}, {"accepted": True}]
            for decision in case["decisions"]:
                accepted = decision["accepted"]
                q = api.post("/api/retail/proposals", json=body).raise_for_status().json()
                assert q["preview"] == preview
                assert not store.rows("SELECT * FROM retail_events")
                path = "/api/retail/proposals/" + q["id"] + "/confirm"
                result = api.post(path, json=decision).raise_for_status().json()
                repeat = api.post(path, json={"accepted": True})
                assert len(store.rows("SELECT * FROM retail_events")) == int(accepted)
                if accepted:
                    assert repeat.status_code == 200 and repeat.json() == result == receipt
                else:
                    assert repeat.status_code == 409 and not store.refunds()
    print("已核对所有表单的参数、预览、放弃、确认和重放", len(submissions))


if __name__ == "__main__":
    if sys.argv[1:] == ["--fixtures"]:
        print(json.dumps(fixtures(), ensure_ascii=False))
    elif sys.argv[1:] == ["--verify"]:
        verify(json.load(sys.stdin))
    else:
        source = (ROOT/"harness/retail.js").read_text(encoding="utf8")
        checks = (ROOT/"tests/retail_ui.js").read_text(encoding="utf8")
        script = source + "\n" + checks + "\ncheckForms(JSON.parse(require('fs').readFileSync(0,'utf8'))).then(x=>console.log(JSON.stringify(x)))"
        output = subprocess.check_output(["node", "-e", script], input=json.dumps(fixtures()).encode())
        verify(json.loads(output))
