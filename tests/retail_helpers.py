"""零售测试使用独立的内存库或临时文件。"""
from unittest.mock import Mock

from harness import retail_api, retail_data
from harness.model import DeepSeek
from harness.retail_actions import Request, confirm, propose
from harness.service import Service
from tests.model_stub import plan, answer, scope, step


def customer(store):
    rows = store.rows("""SELECT o.owner, o.id, u.email FROM orders o JOIN retail_users u ON o.owner=u.id
                         WHERE o.status='待处理' ORDER BY o.id""")
    for row in rows:
        if retail_data.details(store.db, row["owner"], row["id"])["支付渠道"] != "礼品卡":
            auth = retail_api.authenticate(store, retail_api.Identity(email=row["email"]))
            return row["owner"], auth["session_id"], row["id"], auth["token"]
    raise AssertionError("没有合适的待处理订单")


def handoff(store, *, urgent=False):
    owner, sid, _, _ = customer(store)
    client = Mock()
    client.chat.completions.create.side_effect = [plan(), answer("", action="handoff")]
    key = Service(store, DeepSeek(client)).chat(owner, sid, "需要人工核实")["ticket"]
    if urgent:
        with store.transaction() as db:
            db.execute("UPDATE tickets SET category='security' WHERE id=?", (key,))
    return key


def cancel(store):
    owner, sid, oid, _ = customer(store)
    q = propose(store, owner, sid, Request(action="cancel", order_id=oid, reason="ordered by mistake"))
    confirm(store, owner, sid, q["id"], True)
    return oid


def search(action, words="requirements"):
    return dict(tool="search_policy", argument=words, business=action)


def policy_plan(*queries, route="knowledge", translate=True, forbid=True):
    return step("plan", scope=scope(), route=route, no_writes=forbid, translate_policy=translate,
                tasks=[dict(required_answer="核对办理条件", answer_kind="政策应用", queries=list(queries))])
