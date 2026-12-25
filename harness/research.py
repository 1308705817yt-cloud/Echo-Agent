"""复合咨询使用有限的只读工具循环，所有写操作留在确定性业务流程。"""
import json
import re

from .aftersales import describe
from .orders import Blocked
from .privacy import redact
from .knowledge import SPEC, scoped_query, PRODUCT, CHARGE_LIMITS
from .learning import rerank
from .store import dump
from .offline import NEGATED_HUMAN, DENIED_COMPLAINT
from .planning import (POLICIES, LOGISTICS, ORDER, STATUS, clauses, include_price, label, plan_readonly,
                       policy_topics, requested_proof, required_tool, suggested, supports)
from .consent import DENIAL, UNCERTAIN, REQUEST, compact, specified_amount

NAMES = {"get_order": "查询订单、商品与实付金额",
         "get_logistics": "查询最新物流，系统先核实订单",
         "refund_status": "读取已有退款或审核进度",
         "search_policy": "查询与子问题相关的商品资料、售后与配送政策"}
MAX_STEPS = 4


def check_coverage(t, tools):
    """按用户原文核对每一项证据，模型单项分类或不完整切分不能绕过复核。"""
    if t.outcome != "resolved" or t.intent not in ("faq", "order", "logistics", "exchange", "refund_status", "no_refund"):
        return
    parts = clauses(t.query) or [t.query]
    if not t.parts and t.intent == "faq":
        # 寄回流程中的物流编号和拒收场景中的快递员不构成查件请求。
        parts = [t.query]
    coverage = next((e for e in t.inference if e["stage"]=="coverage"), None)
    # 为核实商品而读取订单或走错工具，不代表客户已经看到所需事实。
    completed = ({item["tool"] for item in coverage["items"] if item["supported"]} if coverage
                 else {e["tool"] for e in t.trace if "result" in e})
    missing = []
    for part in parts:
        missing.extend(sorted(requested_proof(part)-requested_proof(t.answer)))
        for topic in policy_topics(part):
            if not any(supports(topic, source, t.answer) for source in t.sources):
                missing.append(topic)
        if STATUS.search(part) and "refund_status" not in completed:
            missing.append("退款进度")
        if (LOGISTICS.search(part) and not STATUS.search(part)
                and not re.search(r"退款|款项|申请到哪|钱.{0,4}到哪|物流编号|物流单号|寄回物流|签收.{0,6}保修|退货寄回|拒收|拒签|签收前", part)
                and "get_logistics" not in completed):
            missing.append("物流")
        if ORDER.search(part) and not policy_topics(part) and (
                "get_order" not in completed or
                (re.search("实付|价格|多少", part) and not re.search(r"实付\s*\d+(?:\.\d+)?\s*元", t.answer))):
            missing.append("商品与实付")
    missing = list(dict.fromkeys(missing))
    # 只补查本人订单，未提供编号时保留已查到的政策并澄清。
    direct = {"物流","商品与实付"}.intersection(missing)
    if direct and t.order_id:
        try:
            order = next((e["result"] for e in t.trace if e["tool"]=="get_order" and "result" in e), None)
            if not order:
                order = tools.call(t, "get_order", order_id=t.order_id)
            if "商品与实付" in missing:
                price = f"，实付 {order['价格']:g} 元" if include_price(t) else ""
                t.answer += f"\n订单 {t.order_id} · {order['商品']}{price}。"
                missing.remove("商品与实付")
            if "物流" in missing:
                info = tools.call(t, "get_logistics", order_id=t.order_id)
                t.answer += f"\n订单 {t.order_id} 最新物流为{info['最新物流']}。"
                missing.remove("物流")
            t.inference.append({"stage": "repair", "source": "order"})
        except Blocked:
            t.memory.pop("order_id", None)
    if missing:
        t.inference.append({"stage": "uncovered", "topics": missing})
        t.outcome = "clarify"
        t.answer += "\n还未核实" + "、".join(missing) + "，请单独说明这一项。"


def split_questions(t):
    if t.intent not in ("order", "logistics", "faq", "refund_status", "exchange", "refund", "no_refund"):
        return []
    question = DENIED_COMPLAINT.sub("", NEGATED_HUMAN.sub("", t.query))
    if t.intent == "no_refund":
        question = DENIAL.sub("", question)
        question = re.sub(r"不退了|别退了|先不退", "", question)
        if re.search(REQUEST, question):
            return []
    parts = clauses(question)
    if len(parts) > 6:
        t.intent = "too_many"
        return []
    actions = [p for p in parts if re.search(REQUEST, p)]
    if actions and t.focus:
        t.intent = "unclear"
        return []
    if actions and len(parts) > 1:
        if (not t.order_id or len(actions) != 1 or DENIAL.search(t.question)
                or UNCERTAIN.search(actions[0]) or not (specified_amount(actions[0],t.order_id) or re.fullmatch(
                    rf"(?:订单号?)?(?:{t.order_id})?(?:{REQUEST})(?:{t.order_id})?", compact(actions[0])))):
            return []
        # 只描述未收到货等背景时，由退款流程本身核实物流。
        if len(parts) == 2 and re.search(r"没(?:有)?(?:送到|收到|到货|发货)|还未发货", parts[0]) and actions[0] == parts[1]:
            t.intent = "refund"
            return []
        t.refund_part = actions[0]
        t.intent = "refund"
        return [p for p in parts if p != t.refund_part]
    if t.intent == "refund" or re.search("确认退款|取消退款|转人工", question):
        return []
    parts = plan_readonly(question, t.decomposition)
    if len(parts) > 6:
        t.intent = "too_many"
        return []
    return parts


def schemas(size):
    return [{"type": "function", "function": {
        "name": name, "description": desc, "parameters": {
            "type": "object", "properties": {"part": {"type": "integer", "minimum": 0,
                                                        "maximum": size-1}},
            "required": ["part"], "additionalProperties": False}}}
        for name, desc in NAMES.items()]


READS = {"订单":"get_order", "实付":"get_order", "物流":"get_logistics", "退款进度":"refund_status"}
PRODUCT_TOPICS = {"充电", "续航", "保修", "配对"}


def topic_evidence(t, tools, topic, order):
    """主题只能选检索入口。答案必须来自匹配的小节，不能用通用知识填补具体限制。"""
    if topic not in POLICIES and topic != "充电":
        return None
    if topic in PRODUCT_TOPICS:
        product = order["商品"] if order else t.question
        if not PRODUCT.search(product):
            return None
        query = "蓝牙耳机 " + topic
    else:
        query = POLICIES[topic][1]
    if topic in ("发票", "修改发票"):
        query += " " + t.question
    rows = tools.call(t, "search_policy", question=redact(query))
    rows = [r for r in rows if supports(topic, r["source"], r["text"])]
    if topic == "充电":
        rows = [r for r in rows if all(not re.search(ask, t.question) or re.search(proof, r["text"])
                                       for ask, proof in CHARGE_LIMITS)]
    if t.learn and len(t.read_topics) == 1:
        rows = rerank(tools.store, t, rows)
    return rows[0] if rows else None


def collect(t, tools, model):
    parts = t.parts
    cache, answers, sources, chosen = {}, {}, {}, {}
    required = ([READS.get(q, "search_policy") for q in parts] if t.read_topics
                else [required_tool(q) for q in parts])
    order_missing = {i for i, tool in enumerate(required)
                     if not t.order_id and tool and tool != "search_policy"}

    def read(name, i):
        if name != "search_policy" and not t.order_id:
            return {"supported": False, "reason": "没有订单编号"}
        if t.read_topics and name == "search_policy":
            topic = parts[i]
            if t.order_id and topic in PRODUCT_TOPICS | {"换货", "退款条件"} and "get_order" not in cache:
                cache["get_order"] = tools.call(t, "get_order", order_id=t.order_id)
            hit = topic_evidence(t, tools, topic, cache.get("get_order"))
            if not hit:
                return {"supported": False, "reason": "没有对应主题的依据"}
            answer = hit["text"]
            if topic == "退款条件" and "无理由" in t.question and "无理由" not in answer:
                answer += "资料未说明是否支持无理由退货。"
            if topic in ("退款条件", "退货寄回") and "材料" in t.question and "材料" not in answer:
                answer += "现有资料未列明退货需要哪些材料。"
        elif name == "search_policy":
            query = parts[i]
            if t.order_id and SPEC.search(query):
                if "get_order" not in cache:
                    cache["get_order"] = tools.call(t, "get_order", order_id=t.order_id)
                query = scoped_query(query, cache["get_order"]["商品"])
            rows = tools.call(t, name, question=redact(query)) if query else []
            topics = policy_topics(parts[i])
            proof = requested_proof(parts[i])
            hit = next((r for r in rows if proof <= requested_proof(r["text"]) and
                        all(supports(k,r["source"],r["text"]) for k in topics)), None)
            if not hit:
                return {"supported": False, "reason": "缺少符合问题条件的资料"}
            answer = hit["text"]
        else:
            for tool in ("get_order", name):
                if tool not in cache:
                    cache[tool] = tools.call(t, tool, order_id=t.order_id)
            row = cache[name]
            if name == "get_order":
                show_price = "实付" in t.read_topics if t.read_topics else include_price(t)
                price = f"，实付 {row['价格']:g} 元" if show_price else ""
                answer = f"{row['商品']}，{row['状态']}{price}。"
            elif name == "get_logistics":
                answer = f"最新物流为{row['最新物流']}。"
                if re.search("多远|距离|公里", t.question if t.read_topics else parts[i]):
                    answer += "物流记录没有实时距离，无法估算剩余公里数。"
            else:
                answer = describe(row)
        if required[i] and name != required[i]:
            return {"supported": False, "reason": "证据类型不符", "needed": required[i]}
        answers[i], chosen[i] = answer, name
        if name == "search_policy":
            sources[i] = hit["source"]
        if name == "refund_status" and row:
            answer = describe({**row, "note": ""})
        return {"supported": True, "evidence": answer, "part": i, "source": sources.get(i, name)}

    # 仅离线时批量执行固定计划。
    policy_only = not t.read_topics and all(suggested(part) == "search_policy" for part in parts)
    if policy_only and not model:
        t.inference.append({"stage": "policy_batch", "parts": len(parts)})
    if model is not None and not t.degraded and not order_missing:
        messages = [
            {"role": "system", "content": "你是售后查询助手。按编号解决每个子问题，选择只读工具。"
             "part 从 0 开始。可并行，按工具返回的证据调整后续查询。若 supported=false，请为该编号改用其他合适工具，"
             "每一项都要有独立证据，不得跳过或增造编号。即使工具相同也要逐编号调用。"
             "同一编号不得重复调用相同工具。全部有依据后停止，不能用不相关证据凑答案。"
             "查保修和商品参数只调用 search_policy，程序自动读取订单并补充商品名。"
             "物流状态直接用 get_logistics，退款进度用 refund_status。无需额外查单。"},
            {"role": "user", "content": dump({i: redact(q) for i, q in enumerate(parts)})}]
        used_ids, attempted = set(), set()
        try:
            for step in range(MAX_STEPS):
                msg = model.complete(messages, t, "research", tools=schemas(len(parts)))
                if not msg.tool_calls:
                    break
                if len(msg.tool_calls) > len(parts) or len(attempted)+len(msg.tool_calls) > 2*len(parts)+2:
                    raise ValueError("too many calls")
                messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": c.id, "type": "function", "function": {
                        "name": c.function.name, "arguments": c.function.arguments}}
                    for c in msg.tool_calls]})
                for call in msg.tool_calls:
                    name = call.function.name
                    args = json.loads(call.function.arguments)
                    if (not isinstance(args, dict) or set(args) != {"part"} or name not in NAMES
                            or call.id in used_ids or not call.id):
                        raise ValueError("invalid tool request")
                    i = args["part"]
                    if (type(i) is not int or not 0 <= i < len(parts) or answers.get(i)
                            or (i, name) in attempted):
                        raise ValueError("invalid part")
                    used_ids.add(call.id)
                    attempted.add((i, name))
                    evidence = read(name, i)
                    evidence["remaining"] = [j for j in range(len(parts)) if j not in answers]
                    t.inference.append({"stage": "read", "step": step+1, "tool": name,
                                        "part": i, "supported": bool(answers.get(i))})
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": dump(evidence)})
            if sum(bool(a) for a in answers.values()) < len(parts):
                raise ValueError("incomplete plan")
        except Blocked:
            raise
        except Exception as exc:
            t.inference.append({"stage": "validation", "error": str(exc) if type(exc) is ValueError
                                and str(exc) in ("too many calls", "invalid tool request", "invalid part",
                                                 "incomplete plan")
                                else type(exc).__name__})
            t.degraded = True
            t.inference.append({"stage": "research", "error": "incomplete_or_invalid"})
    for i, part in enumerate(parts):
        if i not in answers and i not in order_missing:
            read(required[i] if t.read_topics else suggested(part), i)
            if t.done:
                return
    t.sources = list(dict.fromkeys(sources[i] for i in sorted(sources)))
    items, lines, waiting = [], [], []
    for i, part in enumerate(parts):
        title = part if t.read_topics else label(part, chosen.get(i, suggested(part)))
        items.append(dict(part=i, topic=title, tool=chosen.get(i), source=sources.get(i),
                          supported=i in answers))
        if i in order_missing:
            waiting.append(title)
            continue
        if t.read_topics and i in answers and answers[i] in (answers.get(j) for j in range(i)):
            continue
        lines.append(f"{len(lines)+1}. {title} · {answers.get(i, '现有资料无法确认这一项。')}")
    if waiting:
        lines.append("要核实" + "、".join(waiting) + "，请提供一笔订单的 5 位编号。")
    prefix = "本轮没有发起退款。\n" if t.intent == "no_refund" else ""
    t.answer = prefix + (f"订单 {t.order_id}。\n" if cache else "") + "\n".join(lines)
    t.inference.append({"stage": "coverage", "total": len(parts), "answered": len(answers), "items": items})
    if len(answers)+len(order_missing) < len(parts):
        t.reason = "部分问题缺少可靠依据"
    elif order_missing:
        t.outcome, t.done = "clarify", True
        t.memory["awaiting_reads"] = [required[i] for i in sorted(order_missing)]
        if t.read_topics:
            t.memory["awaiting_topics"] = [parts[i] for i in sorted(order_missing)]
    else:
        if "refund_status" in chosen.values() and not cache["refund_status"]:
            t.outcome = "not_found"
        t.done = True
