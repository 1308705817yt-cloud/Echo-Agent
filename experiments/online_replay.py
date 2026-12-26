"""CSDS 验证集只读回放。推理只接收已清洗的提问，不接收标注、会话 ID 或客服回复。"""
from copy import deepcopy
import re
import unicodedata

from harness.agent_loop import advance
from harness.binding import bind
from harness.business import Tools
from harness.common import Blocked
from harness.model import DEFAULT_VERSION
from harness.planning import segments_for
from harness.privacy import redact
from harness.research import build_plan
from harness.router import route
from harness.runtime import limit, token_limit, usage
from harness.state import ClassificationInput, Turn
from harness.topics import canonical


def clean(text):
    """保留数据集已有中文占位符，额外屏蔽标识符和疑似联系方式。"""
    text = unicodedata.normalize("NFKC", text)
    if re.search(r"https?[:/]|www\.|@|(?:省|市|县|区).{1,20}(?:街|镇|路|村|号)|"
                 r"门牌|单元|收件人[:：]|姓名[:：]|电话号码[:：]|微信号|身份证|密码|验证码|密钥", text, re.I):
        return ""
    text = re.sub(r"[零〇一二三四五六七八九幺拐两]{5,}", "[数字]", text)
    text = re.sub(r"[a-zA-Z\d_]+", "[标识]", text)
    return redact(text)


def windows(texts):
    """按原始顺序打包同一会话的提问，不跨会话。与分类器的长度和分句协议对齐。"""
    current = ""
    for text in texts:
        item = clean(text)
        if not item:
            continue
        joined = current + "\n" + item if current else item
        if current and (len(joined) > 500 or len(segments_for(joined)) > 12):
            yield current
            current = item
        else:
            current = joined
    if current:
        yield current


def turn(text):
    t = Turn("replay", "validation", text, {}, DEFAULT_VERSION, learn=False)
    t.execution.token_limit = token_limit()
    t.execution.tool_limit = limit("HARNESS_MAX_TOOLS", 16)
    t.execution.max_steps = limit("HARNESS_MAX_STEPS", 10)
    t.execution.route.append("router")
    return t


def labels(intent, topics):
    result = set(topics or ())
    if intent in ("human", "refund", "logistics", "exchange", "refund_status", "order"):
        result.add(canonical(intent))
    return sorted(result)


def native(choice):
    topics = set(choice.topics)
    for part in choice.segments:
        if part.role == "请求":
            topics.update(part.topics)
    if choice.fields:
        topics.add("物流")
    return sorted(set(labels(choice.intent, topics)) - set(choice.excluded))


class Replay:
    """共享同一次结构化输出，路由器仍独立检查语义和保护规则。"""
    def __init__(self, choice):
        self.choice = choice

    def classify(self, _):
        return self.choice


def plan(t, model):
    query = bind(t.question, {})
    decision = route(query, model, t.model_context)
    t.understanding = decision.understanding
    t.plan = build_plan(query, decision, t.trace.record, fixed=False)
    if decision.degraded:
        t.degrade()
        return []
    return labels(t.intent, t.plan.read_topics)


class PolicyOnly(Tools):
    def call(self, t, tool, **args):
        if tool != "search_policy":
            raise Blocked("只允许模拟知识库查询")
        return super().call(t, tool, **args)


def execute(source, model, kb, *, ordered):
    t = deepcopy(source)
    tools = PolicyOnly(None, kb)
    start = len(t.trace.events)
    if t.plan.strategy == "autonomous" and not t.execution.degraded:
        while len(t.execution.route) < t.execution.max_steps:
            t.execution.route.append("agent")
            if advance(t, tools, model, ordered=ordered) != "agent":
                break
    hits = {item["topic"] for item in t.evidence.coverage
            if item["supported"] and item["tool"] == "search_policy" and item["source"]}
    return dict(supported=sorted(hits), searches=len(t.evidence.calls),
                degraded=t.execution.degraded, meter=meter(t.trace.events[start:]))


def meter(events):
    return dict(**usage(events), request_ms=round(sum(e["ms"] for e in events if e.get("request")), 2))


def predict(text, model, kb):
    offline = plan(turn(text), None)
    t = turn(text)
    error = None
    try:
        choice = model.classify(ClassificationInput(text, (), False, t.model_context))
    except Exception as exc:
        # 未通过结构校验或 API 失败的窗口保留在分母中，不把离线结果算作模型命中。
        error = type(exc).__name__
        choice = None
    baseline = native(choice) if choice else []
    if choice:
        repaired = plan(t, Replay(choice))
    else:
        t.degrade()
        repaired = []
    return dict(offline=offline, model=baseline, harness=repaired, error=error,
                degraded=t.execution.degraded, meter=meter(t.trace.events),
                ordered=execute(t, model, kb, ordered=True),
                autonomous=execute(t, model, kb, ordered=False))
