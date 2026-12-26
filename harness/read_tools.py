"""根据已选动作绑定业务参数，工具结果和观察摘要分开存放。"""
from .goals import requested
from .knowledge import PRODUCT
from .semantics import NEGATION, has
from .common import Blocked
from .planning import POLICIES, PRODUCT_TOPICS, clauses


def capabilities(bound, *, ticket=False):
    """可读与补号后可尝试读取共用相同字段策略，后者不授予读取权。"""
    query, fields = bound.question, {}
    if bound.ids == (query,) and bound.history:
        query = bound.history[-1][0]
    positive = "，".join(p for p in clauses(query) if not has(p, NEGATION))
    allowed = requested(positive, fields, True)
    scope = {"订单": "商品和订单状态", "物流": "已有的物流节点", "退款进度": "已有的退款记录"}
    if "实付" in allowed:
        scope["实付"] = "订单实付总额"
    if "退款资格" in allowed:
        scope["退款资格"] = "整单资格和试算"
    records = list(scope) if bound.order_id else []
    after_id = [] if bound.order_id or bound.ambiguous else list(scope)
    if ticket:
        records.append("工单进度")
        scope["工单进度"] = "本会话已绑定的工单记录"
    # 返回字段不能反推工具接受的输入。
    access = dict(search_knowledge=dict(personal_records=False, source="公开资料"),
                  read_records=dict(source="经授权的业务记录",
                                    accepted_inputs=["订单号"] if after_id else []))
    return dict(records=records, after_id=after_id, scope=scope, access=access), tuple(fields)


def query_for(topic, retry):
    if topic in PRODUCT_TOPICS:
        return "蓝牙耳机 " + topic if not retry else ("保修" if topic == "保修" else "蓝牙耳机")
    return POLICIES[topic][1] if not retry else topic + " " + POLICIES[topic][1]


def execute(action, *, order_id, ticket, retry, index, call, rank):
    """执行已通过菜单核验的动作。失败只保留可公开的类别，证据指向同轮轨迹。"""
    name = action.tool
    if name == "search_policy":
        args = dict(question=query_for(action.topic, retry))
    elif name == "ticket_status":
        args = dict(ticket=ticket)
    elif name in ("get_order", "get_logistics", "calculate_refund", "refund_status"):
        args = dict(order_id=order_id)
    else:
        raise ValueError("不可执行的动作")
    obs = dict(**action.model_dump(), index=index, status="ok")
    try:
        result = call(name, **args)
        if name == "get_order":
            obs["order_state"] = result["状态"]
            obs["headphones"] = bool(PRODUCT.search(result["商品"]))
        elif name == "calculate_refund":
            obs["eligible"] = result["eligible"]
        elif name == "get_logistics":
            if not result.get("最新物流"):
                obs["status"] = "retry"
            obs["has_eta"] = bool(result.get("预计送达时间"))
        elif name == "search_policy":
            if rank is not None:
                ranked = rank(result)
                if ranked is None:
                    obs["status"] = "abstain"
                else:
                    obs["ranking"] = [result.index(row) for row in ranked]
            obs["hits"] = len(result)
    except Blocked as exc:
        obs["status"] = "retry" if str(exc) in ("工具异常", "物流不可用") else "blocked"
    return obs
