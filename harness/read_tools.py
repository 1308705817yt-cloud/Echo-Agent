"""根据已选动作绑定业务参数，工具结果和观察摘要分开存放。"""
from .common import Blocked, FieldMissing, ToolError
from .planning import POLICIES, PRODUCT_TOPICS


def query_for(topic):
    return "蓝牙耳机 " + topic if topic in PRODUCT_TOPICS else POLICIES[topic][1]


def execute(action, *, order_id, ticket, index, call, rank):
    """执行已通过菜单核验的动作。失败只保留可公开的类别，证据指向同轮轨迹。"""
    name = action.tool
    if name == "search_policy":
        args = dict(question=query_for(action.topic))
    elif name == "ticket_status":
        args = dict(ticket=ticket)
    elif name in ("get_order", "get_logistics", "calculate_refund", "refund_status"):
        args = dict(order_id=order_id)
    else:
        raise ValueError("不可执行的动作")
    obs = dict(tool=name, topic=action.topic, index=index, status="ok")
    try:
        result = call(name, **args)
        if name == "get_logistics":
            if not result.get("最新物流"):
                obs["status"] = "unavailable"
            obs["has_eta"] = bool(result.get("预计送达时间"))
        elif name == "search_policy":
            if rank is not None:
                ranked = rank(result)
                if ranked is None:
                    obs["status"] = "abstain"
                else:
                    obs["ranking"] = [result.index(row) for row in ranked]
    except (FieldMissing, ToolError):
        obs["status"] = "unavailable"
    except Blocked:
        obs["status"] = "blocked"
    return obs
