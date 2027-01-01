"""零售客服接入现有任务图。交易明细和确认走服务端，模型只创建草稿。"""
import re

from . import retail_actions as actions, retail_data as data, tasks
from .common import Blocked
from .dialogue import check_access
from .retail_requests import DraftError, checked_draft
from .retrieval import order_ids
from .state import Decision


def alias_question(store, owner, question):
    def resolve(match):
        try:
            return data.order_for(store.db,owner,match.group().upper())[0]
        except Blocked:
            return "[无法核验的订单]"
    with store.lock:
        return re.sub(r"(?i)#W[0-9]{7}(?!\d)",resolve,question)


def route(service, t):
    t.execution.retail = service.store.retail
    check_access(service.tools, t, start=True)
    if service.model:
        return tasks.route(service.model, service.tools, t)
    question = t.request.question
    if "工单" in question:
        question = re.sub(r"(?<![a-zA-Z0-9])[a-fA-F0-9]{12}(?![a-zA-Z0-9])", "", question)
    ids = order_ids(question)
    with service.store.lock:
        if ids:
            try:
                rows = [data.details(service.store.db,t.request.owner,oid) for oid in ids[:10]]
            except Blocked:
                return Decision("checked","blocked",{"text":"订单不可访问，请核对本人单号。"})
        else:
            rows = data.my_orders(service.store.db,t.request.owner)
    sections = []
    for row in rows:
        lines = [f"**订单 {row['单号']} · {row['状态']}**"]
        if "明细" in row:
            lines.extend(f"{item['商品']} · {item['规格号']} · ¥{item['单价元']:.2f}"
                         for item in row["明细"])
            lines.append(f"净支付 ¥{row['实付元']:.2f} · {row['支付渠道']}")
            if "退款状态" in row:
                lines.append(f"退款状态 {row['退款状态']}。{row['口径']}。")
        else:
            lines.append(row["商品"])
        sections.append("\n".join(lines))
    text = "\n\n".join(sections) or "当前账户暂无订单。"
    return Decision("checked","resolved",{"text":text+"\n\n离线查询仅展示订单，变更请打开「我的订单与办理」。"})


def proposal(tools, t):
    try:
        if not tools.can_submit(t, "propose"):
            raise Blocked("本轮未授权生成办理预览")
        req = checked_draft(t.execution.retail_request, t)
        quote = actions.propose(tools.store,t.request.owner,t.request.sid,req)
    except DraftError as exc:
        return Decision("checked", "clarify", {"text": exc.clarification()})
    except Blocked as exc:
        return Decision("checked","clarify",{"text":str(exc)+"。请在订单与办理面板核对，尚未执行。"})
    t.execution.retail_quote = quote
    return Decision("checked","confirm",{"text":quote["preview"]+
        "\n请在 5 分钟内点击确认单上的「确认执行」或「放弃」。聊天回复不会执行交易。"})
