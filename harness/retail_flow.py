"""零售客服接入现有任务图。交易明细和确认走服务端，模型只创建草稿。"""
import re

from pydantic import ValidationError

from . import retail_actions as actions, retail_data as data, tasks
from .binding import bind
from .common import Blocked
from .dialogue import check_access
from .interpretation import RouteDecision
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
    state = t.execution
    state.retail = True
    query = bind(t.request.question,t.business.memory)
    check_access(service.tools,t,start=True)
    if service.model:
        return tasks.route(service.model,service.tools,t,query,RouteDecision("",query.order_id,False))
    # 离线仅提供结构化工具和当前客户查询，不能套用旧店的交易策略。
    with service.store.lock:
        if query.ids:
            try:
                rows = [data.details(service.store.db,t.request.owner,oid) for oid in query.ids[:10]]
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


def proposal(store,t):
    try:
        req = actions.Request.model_validate(t.execution.retail_request)
        order = next((c.value for c in t.evidence.calls if c.tool=="get_order" and not c.error
                      and c.arguments.get("order_id")==req.order_id), None)
        if not order:
            raise Blocked("请先查明本轮要办理的订单")
        if req.action in ("cancel", "payment") and req.lines:
            if sorted(req.lines) != [line["行号"] for line in order["明细"]]:
                return Decision("checked","clarify",{"text":
                    f"{actions.LABELS[req.action]}会影响整笔订单 {req.order_id}，不能只办理部分商品。您要办理整单吗？"})
            req = req.model_copy(update={"lines":[]})
        quote = actions.propose(store,t.request.owner,t.request.sid,req)
    except (Blocked,ValidationError) as exc:
        reason = str(exc) if isinstance(exc,Blocked) else "所需参数不完整"
        return Decision("checked","clarify",{"text":reason+"。请在订单与办理面板核对，尚未执行。"})
    t.execution.retail_quote = quote
    return Decision("checked","confirm",{"text":quote["preview"]+"\n请在 5 分钟内确认。确认前不会变更订单。"})
