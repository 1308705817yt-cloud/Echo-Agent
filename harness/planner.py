"""从本步可执行的只读动作中选择一个。客户端和模型均不能传入工具参数。"""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .state import ModelContext


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    tool: Literal["get_order", "get_logistics", "calculate_refund", "refund_status",
                  "ticket_status", "search_policy", "finish"]
    topic: str = Field(default="", max_length=48)


class Choice(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    action_id: str


PROMPT = """你是电商售后只读规划器。根据目标、核实进度、已知事实和失败反馈，
每次从 available 中选择一个动作，调用 next_read。只返回候选 action_id，不要传入工具或参数。
get_order 核验订单归属并读取商品、金额和状态，后续查物流、资格和退款进度需要它。
优先选择能解锁多个目标的动作，避免重复失败，必要时先处理独立目标。
没有可执行动作才选 finish。不能写入业务数据、指定参数或生成答案。"""


def choose(model, context: ModelContext, observations, available, progress, *, remaining, feedback) -> Action:
    """只发送枚举、计数和状态。原始问题已由 v4 分类，工具正文留在本地。"""
    if len(available) == 1:
        return available[0]
    if model is None:
        # 离线模拟优先解锁订单，并在重试前完成其他未尝试的动作。
        return min(available, key=lambda a: (attempts(observations, a), a.tool != "get_order"))
    candidates = {f"a{i}": a for i, a in enumerate(available)}
    data = dict(goals=progress, available=[dict(action_id=k, **a.model_dump()) for k, a in candidates.items()],
                remaining=remaining, feedback=feedback, observations=observations)
    candidates["finish"] = Action(tool="finish")
    params = Choice.model_json_schema()
    params["properties"]["action_id"]["enum"] = list(candidates)
    schema = {"type": "function", "function": {"name": "next_read",
              "description": "选择下一项查询", "parameters": params}}
    message = model.ask(PROMPT, data, turn=context, stage="planning", tools=[schema],
                        tool_choice={"type": "function", "function": {"name": "next_read"}},
                        max_tokens=160)
    call, = message.tool_calls
    if call.function.name != "next_read":
        raise ValueError("未知规划动作")
    key = Choice.model_validate_json(call.function.arguments).action_id
    if key not in candidates:
        raise ValueError("动作超出当前范围")
    return candidates[key]


def attempts(observations, action):
    return sum(o["tool"] == action.tool and o["topic"] == action.topic
               for o in observations)
