"""各场景共享的模型协议测试替身。"""
import json
from types import SimpleNamespace as NS


SUPPORT = "内部核对材料（展示范围以用户原话为准）"


def records(data, period="本轮"):
    return [r for parts in data.get("分单事实与历史快照", {}).values() for r in parts.get(period, [])]


def history(data):
    if "本轮所求" not in data:
        return data["历史查询结果"]
    return records(data, "历史") + [
        doc for doc in data.get("可引用的店铺资料", []) if any(r["时期"] == "历史" for r in doc["记录"])]


def step(name, **data):
    if name == "answer" and not data.pop("translated", False):
        data.setdefault("quotes", [])
    if name == "plan":
        data.setdefault("translate_policy", False)
        for task in data.get("tasks", []):
            task.setdefault("answer_kind", "事实与计算")
        spec = data.pop("scope").copy()
        data.update(display_fields=spec.pop("fields"), **spec)
    call = NS(function=NS(name=name, arguments=json.dumps(data)))
    return NS(choices=[NS(message=NS(tool_calls=[call]))],
              usage=NS(prompt_tokens=50, completion_tokens=20))


def direct(text):
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))],
              usage=NS(prompt_tokens=100, completion_tokens=40))


def batch(requests):
    return [dict(tool=name, argument=arg) for name, arg in requests]


def scope(mode="reason", fields=(), filters=(), aggregates=(), sort="无", limits=()):
    return dict(mode=mode,fields=list(fields),filters=list(filters),aggregates=list(aggregates),sort=sort,limits=list(limits))


def plan(*requests, output=None, branch=None, assumptions=(), progress=None, no_writes=False,
         need="核实咨询", summary=None, kind=None):
    if not branch:
        branch = "order" if any(name.startswith("get_") for name, _ in requests) else "knowledge"
    if kind is None:
        kind = "政策陈述" if branch=="knowledge" else "事实与计算"
    if progress is None:
        progress = any(name=="get_status" for name,_ in requests)
    return step("plan",scope=output or scope(),no_writes=no_writes,route=branch,excluded_ids=[],
                **({"summary":summary} if summary is not None else {}),
                tasks=[dict(goal="核实咨询", required_answer=need, answer_kind=kind, assumptions=list(assumptions), needs_status=progress, queries=batch(requests))])


def without_write_flag(reply):
    fn = reply.choices[0].message.tool_calls[0].function
    data = json.loads(fn.arguments)
    del data["no_writes"]
    fn.arguments = json.dumps(data)
    return reply


def answer(text, *, action="answer", covered=(1,), corrections=()):
    return step("answer", action=action, text=text, covered=list(covered), corrections=list(corrections), queries=[])


def lookup(*requests, corrections=()):
    return step("answer", action="lookup", text="", covered=[], corrections=list(corrections), queries=batch(requests))
