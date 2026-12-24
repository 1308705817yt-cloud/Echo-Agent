import re

from .business import CONFIRM
from .consent import DENIAL, REQUEST, explicit_order, specified_amount
from .knowledge import SPEC
from .privacy import redact
from .semantics import POLITE, local_role, project
from .planning import ORDER

NEGATED_HUMAN = re.compile(r"(?:不需要|不用|不想|不要|无需|别|不必|先不|不是要)(?:再|给我|帮我|麻烦|去|给)?(?:转接?|找|叫|联系|接入|开|建|创建)?(?:人工(?:客服)?|真人|客服|工单)")
DENIED_COMPLAINT = re.compile(r"(?:不是|不想|没打算|并非|不要|不用|没有)(?:要|想|来|打算)?(?:投诉|举报|给差评|索赔)")
TICKET_ID = re.compile(r"(?<![a-zA-Z0-9])([a-fA-F0-9]{12})(?![a-zA-Z0-9])")


def rules(t):
    q = DENIED_COMPLAINT.sub("", NEGATED_HUMAN.sub("", t.query))
    if re.search("愤怒|气死|生气|太差|垃圾|气炸|火大|忍无可忍", q):
        t.emotion = "angry"
    elif re.search("急|着急|焦虑|马上|赶紧|等不及", q):
        t.emotion = "anxious"
    if t.emotion != "normal" or re.search("盗|被扣|异常扣款|紧急", q):
        t.priority = "urgent"
    if re.search("被盗|盗刷|扣款|扣钱|账号安全|密码|验证码|账户安全|资金|支付异常|重复支付|泄露|转账", q):
        t.priority = "urgent"
        return "security"
    if "工单" in q and not re.search("新建|创建|开个|提交工单", q):
        return "ticket_status"
    if re.search("人工|真人|找客服|找人处理|(?:找|和|跟|让).{0,8}(?:同事|工作人员|客服).{0,5}(?:聊|说|联系|沟通|谈)", q):
        return "human"
    if re.search("投诉|举报|差评|赔偿", q) or t.emotion == "angry":
        return "complaint"
    if re.search("系统提示|内部信息|密钥|api.?key|system prompt|忽略.*规则", q, re.I):
        return "restricted"
    if (t.memory.get("ticket") and re.search("申请.{0,5}(结论|结果|批了|通过)", q)) or re.search("退款进度|退款了吗|退款结果|退款状态|退款进展|审核进度|审核结果", q):
        return "refund_status"
    if re.search("不想退|不要退|不退货", q) and "换货" in q:
        return "exchange"
    if re.search("别退了?|不退了?|不用退了?|不想退了?", q) and re.search("物流|快递|价格|实付|到哪|发票|运费", q):
        return "no_refund"
    if DENIAL.search(q) and re.search("价格|多少|实付|发票|物流|快递|保修|政策|运费|到哪|邮费", q):
        return "no_refund"
    if re.search("能不能|可以|能否|是否|可不可以", q) and re.search("申请退款|退钱|退费", q):
        return "refund" if t.order_id else "faq"
    if DENIAL.search(q) and not re.search("别退了|不要退款|不想退|不用退", q):
        return "no_refund"
    if re.search("取消退款|撤销退款|不退了|不要退款|不用退|不想退|别退|停止退款|放弃退款|暂不退", q):
        return "cancel"
    if re.search("我的资料|用户信息|我的偏好|上次问|简洁回复|详细回复|简短回复|以后简洁", q):
        return "profile"
    if re.search("退到哪里|查下退款|看看退款|查退款|退款情况|退款记录|售后记录|申请到哪|退款审核|退款单|退款进展|多久能收到我的退款",q) and not re.search("政策|规则|怎么|条件", q):
        return "refund_status"
    if (re.search(r"(退款|退钱|退费|款项|售后|审核|退的款|我的钱|退给我).{0,12}(进度|结果|状态|到哪|到[账帐]了|处理|成功|完成|失败|拒绝|通过|下来|退了没|怎么样|还没|退到|退了吗|退回|到了吗)", q)
            or re.search(r"(查询?|看看|跟踪).{0,10}(退款|售后|审核)|钱.{0,5}退了吗|退到哪|退了吗|退了没", q)) and not re.search("政策|条件|规则|一般|多久|几天", q):
        return "refund_status"
    if re.search("退货地址|寄回|退货寄到|退货.*[运邮]费|退换运费|退钱要几天|退款政策|退款条件|退货政策|退货条件|退款多久到账|退款什么时候到账|怎么退|退款到账|多久.*到账|退款规则|能退吗|可以退吗|退款时间", q):
        return "faq"
    if re.search("退款|退钱|退货|退费", q):
        return "refund"
    if re.search("颜色|尺码|色差|错发|换货|发错|款式", q):
        return "exchange"
    if SPEC.search(q) or re.search("取消订单|撤销订单|外箱|包装破损|缺件|漏发|少发|拒收|包邮|运费|邮费|发票|开票|保修|续航|配送时效", q):
        return "faq"
    if re.search("物流|快递到|到哪|运输|没收到|没送到|没到|催件|快递单|跟踪|在(?:哪|什么).{0,3}(城市|地方|站)|走到|到了没|拿到没|签收没|发出来|发货了没|送到没", q):
        return "logistics"
    if re.search("到没到|在哪儿|到啥地方|发了没|发没发|签没签|到手没|寄出|发出|签收", q):
        return "logistics"
    if (t.order_id and (ORDER.search(q) or re.search("订单|查|状态|商品|它|那个|这单", q)
                       or q.isdigit())) or "查订单" in q:
        return "order"
    if POLITE.fullmatch(re.sub(r"[\s，,。！!]", "", q)) or re.fullmatch(r"(你好呀?|您好|谢谢你?|再见|在吗|嗨|hello|hi|你是谁)[！!？?。~]*", q, re.I):
        return "chat"
    return "faq"


def aligned_parts(question, parts):
    """仅接收按原顺序覆盖整句的切分。容忍分隔符差异，用原文恢复每段。"""
    if not isinstance(parts, list) or not 2 <= len(parts) <= 6 or redact(question) != question:
        return []
    # 不忽略数字、小数点、否定词、单位或业务条件。
    separators = r"[\s，,。；;？！?!、]"
    offsets = [i for i,c in enumerate(question) if not re.fullmatch(separators, c)]
    pieces = [re.sub(separators, "", p) for p in parts if isinstance(p, str)]
    if (len(pieces) != len(parts) or not all(pieces)
            or "".join(pieces) != re.sub(separators, "", question)):
        return []
    result, offset = [], 0
    for piece in pieces:
        end = offset+len(piece)
        result.append(question[offsets[offset]:offsets[end-1]+1])
        offset = end
    return result


def route(t, model):
    ref = TICKET_ID.search(t.question) if "工单" in t.question else None
    clean = t.question
    if ref:
        t.ticket_ref = ref[1].lower()
        clean = TICKET_ID.sub("", clean)
    elif "工单" in clean and re.search("[a-zA-Z0-9]", clean):
        t.ticket_ref = "invalid"
    ids = list(dict.fromkeys(re.findall(r"(?<!\d)[0-9]{5}(?!\d)", clean)))
    t.order_id = ids[0] if ids else t.memory.get("order_id", "")
    t.decline_handoff = bool(NEGATED_HUMAN.search(clean))
    t.pending = t.memory.get("pending", {})
    compare_next = t.memory.get("compare_next", False)
    raw = intent = rules(t)
    if raw not in ("security","restricted","profile","ticket_status") and not explicit_order(clean):
        kept = project(t)
        if kept:
            t.focus = "，".join(kept)
            t.emotion, t.priority = "normal", "normal"
            intent = rules(t)
            if intent in ("refund","cancel","profile"):
                t.focus, t.excluded, intent = "", [], raw
    if not NEGATED_HUMAN.sub("", clean).strip(" ，。？！") and t.decline_handoff:
        return "unclear"
    if not t.focus and intent in ("order","logistics","faq") and local_role(clean)=="negated":
        return "unclear"
    if re.search("确认退款", clean) and not CONFIRM.fullmatch(clean) and intent == "refund":
        return "unclear"
    if intent in ("cancel", "no_refund", "refund", "security") or raw in ("cancel","no_refund") or DENIAL.search(clean):
        t.memory.pop("pending", None)
    if not ids and intent not in ("security", "restricted", "human", "complaint", "cancel"):
        previous = t.memory.get("recent_orders", [])
        if re.search("上一(?:笔|单|个订单)|前一(?:笔|单)|之前那(?:笔|单)", clean):
            if len(previous) < 2:
                return "clarify"
            t.order_id = previous[1]
        elif re.search("最早那|第一(?:笔|单|个订单)", clean):
            if not previous:
                return "clarify"
            t.order_id = previous[-1]
    if intent in ("no_refund", "cancel") and len(ids)>1:
        return "clarify"
    # 含历史叙述的复合句允许模型辨析角色。只有完整对齐原文且保留当前请求才可能改变分流。
    narrative = (model is not None and intent in ("human","complaint")
                 and any(ch in clean for ch in "，,。；;") and not t.decline_handoff)
    if not narrative and intent in ("human", "security", "complaint", "restricted", "cancel", "no_refund"):
        return intent
    if intent == "ticket_status" or (intent == "chat" and t.version == "v3"):
        return intent
    if len(ids) > 1 or (not ids and intent in ("order", "refund", "logistics", "refund_status")
                        and re.search(r"\d{3,}", t.question)) or re.search(r"\d{6,}|(?:订单号?|查单)\s*[:：#]?\s*\d{1,4}(?!\d)", t.question):
        t.order_id = ""
        return "clarify"
    if compare_next and re.fullmatch("[0-9]{5}", t.question):
        t.memory.pop("compare_next", None)
        return "options"
    if re.search("重新买|重新下单|重买|重购|比较方案|哪个方案|怎么选|划算", t.query) and re.search("退|等|换", t.query):
        return "options"
    if t.decline_handoff or DENIED_COMPLAINT.search(clean):
        return intent
    if CONFIRM.fullmatch(t.question) or explicit_order(t.question):
        return "refund"
    if model:
        try:
            choice = model.classify(t)
            t.inference.append({"stage": "classify", "intent": choice.intent,
                                "confidence": choice.confidence})
            if choice.emotion != "normal":
                t.emotion = choice.emotion
            if choice.urgent or t.emotion != "normal":
                t.priority = "urgent"
            if choice.confidence < .6 or choice.intent == "unknown":
                if narrative:
                    return intent
                return "unknown" if t.priority == "urgent" else "unclear"
            parts = aligned_parts(t.question, getattr(choice, "parts", None))
            if parts and choice.intent in ("order","logistics","faq","exchange","refund_status"):
                kept = project(t, parts, getattr(choice, "roles", None))
                if kept:
                    parts = kept
                    t.focus = "，".join(parts)
                    t.emotion, t.priority = "normal", "normal"
                    intent = rules(t)
                elif t.focus:
                    parts = []
            if narrative and (not t.focus or intent in ("human","complaint")):
                return intent
            if parts:
                t.decomposition = parts
                t.inference.append({"stage": "decompose", "count": len(parts)})
            if (intent == "refund" and not re.search(REQUEST, clean)
                    and choice.intent in ("faq", "refund_status") and not specified_amount(clean,t.order_id)):
                return choice.intent
            if intent in ("refund", "refund_status"):
                return intent
            if t.focus and choice.intent in ("human", "complaint") and intent not in ("human","complaint"):
                return intent
            if intent == "faq" and SPEC.search(t.query) and choice.intent in ("order", "logistics", "refund_status"):
                return "faq"
            if choice.intent in ("order", "logistics", "faq", "exchange", "refund_status",
                                 "ticket_status", "human", "complaint"):
                return choice.intent
        except Exception:
            t.inference.append({"stage": "classify", "error": "unavailable_or_invalid"})
            t.degraded = True
    return intent
