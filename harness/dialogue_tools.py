"""原生工具协议。模型可查询、直接答复，或把业务请求交给服务端。"""
from dataclasses import dataclass
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .privacy import redact

RECEIPT = re.compile(r"(?:已(?:经)?(?:为您|帮您|成功)?(?:提交|办理|发起|创建|撤销|取消|批准|完成|退款|转接)|"
                     r"(?:退款|撤销|转接|申请|下单)(?:已)?成功)")


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Lookup(Message):
    need: str = Field(default="", max_length=160, description="本次还缺的事实或条件")
    keep: list[int] | None = Field(default=None, description="补查时希望保留的公开片段 id，最多五段")


class Search(Lookup):
    search: list[str] = Field(min_length=1, max_length=3)


class Read(Lookup):
    read: list[Literal["订单", "物流", "实付", "退款进度", "退款资格", "工单进度"]] = Field(
        min_length=1, max_length=6)
    reference: Literal["最近一笔", "前一笔", "最早一笔", "不明", "本句指定", "不涉及"] = "不明"


@dataclass(frozen=True)
class Query:
    search: tuple[str, ...]
    read: tuple[str, ...]
    reference: str
    needs: tuple[str, ...]
    keep: tuple[int, ...] | None


class Answer(Message):
    text: str = Field(min_length=1, max_length=1800)
    sources: list[int] = Field(default_factory=list, description="实际支持回答的当前 facts 编号")
    missing: list[str] = Field(default_factory=list, description="仍待核实的事项或需用户补充的信息")

    def validate_output(self, rows, oid, question):
        if RECEIPT.search(self.text) or redact(self.text, limit=1800) != self.text:
            return "只读答复不能宣称完成操作或包含敏感编号。"
        if any(i < 0 or i >= len(rows) or not rows[i]["text"] for i in self.sources):
            return "引用超出当前可见范围，请按当前 facts 的编号引用或直接答复。"
        # 防止生成工具和用户都没提供的数字。复述问题中的数值无需额外检索。
        candidates = self.sources or range(len(rows))
        proof = "\n".join([question, *(rows[i]["text"] for i in candidates)])
        numbers = set(re.findall(r"\d+(?:\.\d+)?", proof)) | {oid}
        prose = re.sub(r"(?m)^\s*\d+[.、)](?!\d)", "", self.text)
        if set(re.findall(r"\d+(?:\.\d+)?", prose)) - numbers:
            return "数字缺少依据，请核实或省略未确认的数字。"
        return ""


class ServiceRequest(Message):
    service: Literal["human", "complaint", "refund", "profile"]


class Conflict(ValueError):
    """互斥动作不靠字段顺序裁决。"""


def tool(name, description, schema):
    return dict(type="function", function=dict(name=name, description=description, parameters=schema))


def available(packet, first):
    tools = []
    if packet["can_lookup"]:
        tools.append(tool("search_knowledge", "按关键词查询公开资料。只能查规定和商品信息。",
                          Search.model_json_schema()))
        if packet["records"]:
            schema = Read.model_json_schema()
            schema["properties"]["read"]["items"]["enum"] = packet["records"]
            tools.append(tool("read_records", "按需读取已绑定的业务记录，引用历史订单时填 reference。",
                              schema))
    tools.append(tool("answer", "给出最终答复或追问。可标明依据及剩余缺口。", Answer.model_json_schema()))
    if first:
        tools.append(tool("request_service", "仅在明确请求办理业务时交给服务端核验，不能授权交易。",
                          ServiceRequest.model_json_schema()))
    return tools


def queries(parts):
    """同一步的只读请求合批，不改变字段权限或订单绑定。"""
    terms, fields, refs, needs, keep = [], [], set(), [], None
    for name, data in parts:
        if name == "search_knowledge":
            part = Search.model_validate(data)
            terms.extend(part.search)
        else:
            part = Read.model_validate(data)
            fields.extend(part.read)
            refs.add(part.reference)
        if part.need:
            needs.append(part.need)
        if part.keep is not None:
            keep = list(dict.fromkeys([*(keep or []), *part.keep]))
    if len(refs) > 1 or len(terms) > 3 or len(fields) > 6:
        raise Conflict("查询超出单批范围或指代不同")
    return Query(tuple(terms), tuple(fields), next(iter(refs), "不明"),
                 tuple(dict.fromkeys(needs)), None if keep is None else tuple(keep)[:5])


def parse(message, allowed, event):
    calls = message.tool_calls or []
    content = getattr(message, "content", None)
    if not calls:
        event["requested"] = ["text"]
        return Answer(text=content)
    # 调用工具时附带的说明不是用户最终收到的回答。
    event["has_preamble"] = bool(content)
    names = [c.function.name for c in calls]
    event["requested"] = [n if n in allowed else "unavailable" for n in names[:10]]
    if any(name not in allowed for name in names):
        raise ValueError("工具不可用")
    if len(calls) > 9:
        raise Conflict("请求过多")
    parts = []
    for c in calls:
        data = json.loads(c.function.arguments)
        if not isinstance(data, dict):
            raise ValueError("参数须为对象")
        keys = [k for k in ("search", "read", "text", "service", "need", "keep") if k in data]
        event["fields"].extend(keys)
        if len(set(keys) & {"search", "read", "text", "service"}) > 1:
            raise Conflict("工具参数混合")
        parts.append((c.function.name, data))
    if set(names) <= {"search_knowledge", "read_records"}:
        return queries(parts)
    if len(parts) != 1:
        raise Conflict("需要选择一种动作")
    name, data = parts[0]
    return (ServiceRequest if name == "request_service" else Answer).model_validate(data)


def select(model, context, prompt, packet, *, first=False):
    tools = available(packet, first)
    stage = "routing" if first else "planning"
    message = model.ask(prompt, packet, turn=context, stage=stage, tools=tools, tool_choice="auto", max_tokens=768)
    event = dict(stage="model_action", purpose=stage, requested=[], fields=[], parsed="invalid")
    try:
        result = parse(message, {t["function"]["name"] for t in tools}, event)
        event["parsed"] = "text" if not message.tool_calls else {
            Query: "lookup", ServiceRequest: "service", Answer: "answer"}[type(result)]
        return result
    except Conflict:
        event["parsed"] = "conflict"
        raise
    finally:
        context.record(event)
