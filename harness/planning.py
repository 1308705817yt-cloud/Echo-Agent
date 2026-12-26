"""将口语分句归并成可核实的只读任务，执行和答复复核共用相同证据要求。"""
import re

from .knowledge import SPEC, expand_query
from .semantics import CONDITION, POLITE, has

# 标题绑定到知识库小节。多个属性可能共用一篇文档，仍需逐一核实正文。
POLICIES = {
    "修改发票": (r"重开|重新开|修改发票|(?:修改|更改|换开|改开|改成|重新开具).{0,6}(?:发票|抬头|税号)|发票.{0,6}(?:抬头|税号).{0,5}(?:变更|重填)|再开一张票|(?:发票|抬头).{0,8}(?:错|有误|改)", "修改发票", r"重开"),
    "发票": (r"发票|开票|报销|电子票|开个票|增值税专票", "发票", r"开票|发票"),
    "退货运费": (r"(?:退货|退换|寄回|退回|售后|换货|上门取件).{0,8}(?:快递费|邮费|运费|收费|费用)", "退货运费", r"承担"),
    "运费": (r"邮费|快递费|运费|包邮|免邮", "运费", r"包邮|收取"),
    "保修": (r"保修|质保|维修", "保修", r"保修|质保|维修"),
    "续航": (r"播放|续航|听歌|听音乐", "蓝牙耳机", r"播放|续航"),
    "配对": (r"配对|连手机", "蓝牙耳机", r"配对|连接"),
    "拒收": (r"拒收|拒签", "拒收", r"拒收|拒签"),
    "退款到账": (r"退款到账|退款.{0,6}(?:时间|周期|没收到|没到账|还没到)|(?:钱|款|金额).{0,6}(?:没退|还没回|退回来|退回去)|(?:多久|何时|什么时候|几天).{0,6}(?:退款|退回|退钱|返还|到账)|(?:退的?款|退的?钱|钱).{0,6}(?:什么时候|多久|几天|何时).{0,5}(?:到|退回)|退款(?:一般|大概|通常)?(?:要|需|需要|得)?(?:多久|几天)|退款.{0,6}(?:多久|几天|什么时候).{0,3}到", "退款到账", r"工作日|原路"),
    "退货寄回": (r"退货地址|退货寄回|退货寄到", "退货寄回", r"退货地址|寄回"),
    "缺件": (r"缺件|少发|漏发|配件不全|少了.{0,4}(?:件|个|商品|东西)|少收到|(?:只|才)(?:收到|发了|给了).{0,4}(?:个|件|箱|包|套)|(?:少|缺)了?(?:一|两|[0-9])(?:件|个|箱|套)", "缺件", r"补发"),
    "包装破损": (r"破损|外箱损坏|碎了", "包装破损", r"破损|损坏"),
    "修改地址": (r"修改地址|改址|收货地址|收件地址", "修改地址", r"修改收件地址"),
    "取消订单": (r"取消订单|撤销订单|订单.{0,5}(?:取消|撤销)|取消.{1,4}订单|取消这单|取消.{0,3}(?:这笔|这个单|购买)|(?:这单|这笔).{0,4}取消", "取消订单", r"取消订单"),
    "配送时效": (r"配送时效|(?:配送|送货|送达|到货|发货|派送).{0,4}(?:时间|周期|多久|几天|几点)|(?:今天|明天|后天|今晚|几号|几点|什么时候|啥时候|几天|多久|何时).{0,6}(?:能到(?!账)|到货|送达|送到|收货|收到(?!退款|钱|款)|配送|派送|送货)|多久发货|几天发货|多久能到|什么时候(?:能|可以|才)?(?:发货|到货|送到|送达)|(?:几天|多久|啥时候)(?:能|可以|才)?(?:到货|送到|发货|送达)|何时发货|预计.{0,3}发货", "配送时效", r"发货|送达"),
    "换货": (r"换货|换个色|发错|错发|尺码|色差", "颜色或尺码不符", r"换货"),
    "退款条件": (r"退款条件|退款政策|退货条件|退货政策", "退款条件", r"退款"),
}
PRODUCT_TOPICS = {"充电", "续航", "保修", "配对"}
LOGISTICS = re.compile(r"包裹|快递到|催件|没动静|物流(?!编?号|单号)|快递(?!费|员)|到哪|发到|运输|送到|跟踪|签收|发出|寄出|发没发|发了没|到没到|到了没|"
                       r"(?:在|到|经过|抵达)了?(?:哪|什么).{0,3}(?:城市|地方|站)|(?:离|距).{0,6}多远|(?:到手|拿到|收到).{0,3}没")
PRICE = re.compile(r"实付|价格|多少钱|多少块|多钱|(?:花|付|扣).{0,6}多少")
ORDER = re.compile(PRICE.pattern+r"|买的?.{0,2}(?:啥|什么)|(?:什么|啥)(?:商品|东西)")
STATUS = re.compile(r"退款进度|退款了吗|退款状态|审核结果|退到哪|退了吗|退款到哪|退款记录|钱.{0,4}到哪|申请到哪|申请有结论")
TITLES = {"get_order": "商品与实付", "get_logistics": "物流", "refund_status": "退款进度",
          "search_policy": "政策或商品资料"}

# 断句只在有独立语义的连接处进行，不把“还有多久”中的“还有”当作分隔符。
BOUNDARY = re.compile(
    r"[，,；;？?。！!、\n]+|顺便|另外|以及|再帮我|还想问|(?:还有|和|并且)(?=会员|积分|优惠券|支持|能否|可以|能不能|有没有|是否)|还想(?:知道|了解|问)|再(?:问|说)(?:一下|下)|"
    r"(?:还有|同时|和|并且)(?=退|查|物流|(?:普通|寄回)?(?:运费|邮费)|发票|开票|保修|质保|申请|怎么|实付|价格|续航|配对|防水|降噪|拒收|换货|收货地址|收件地址)")
FRAME = re.compile(
    r"对了|还有|另外|顺便|(?:我)?(?:有|想问|要问)[一二两三四五六几\d]+(?:个|件)(?:事|问题|事情)(?:想问|想知道)?|"
    r"(?:我|我们)(?:正在|在|想|要)(?:对账|核账|报销|出差|路上|外面)|"
    r"(?:先|暂时)?(?:放一放|放着|等等|缓一缓)|(?:稍后|回头|以后|晚点|等会儿?|明天|饭后)?(?:再说|再聊|再讨论)|"
    r"(?:那|刚才|刚刚|不好意思|抱歉|我|上一?[次轮单句]|订单号?)*(?:问|说|填|搞|弄|打|输|看)错了?[啊呀]?")


def semantic_topics(question, choice):
    """将通过校验的分句映射到只读任务，不允许模型扩充业务参数。"""
    parts = segments_for(question)
    indices = {s.part for s in choice.segments}
    if len(indices) != len(choice.segments) or any(i >= len(parts) for i in indices):
        raise ValueError("无效的分句编号")
    topics = list(choice.topics)
    for segment in choice.segments:
        if segment.role == "请求":
            topics.extend(segment.topics)
            if not segment.topics and choice.intent in ("order", "logistics", "faq", "exchange", "refund_status"):
                topics.append("其他")
    if choice.fields:
        topics.append("物流")
    return tuple(dict.fromkeys(x for x in topics if x not in choice.excluded))


def include_price(query, excluded):
    return bool(PRICE.search(query)) or not any(PRICE.search(span) for span in excluded)


def policy_topics(q):
    q = expand_query(q)
    found = [k for k,(trigger,_,_) in POLICIES.items() if re.search(trigger, q)]
    for specific, common in (("修改发票","发票"), ("退货运费","运费")):
        if specific in found and common in found:
            found.remove(common)
    if "退货运费" in found and "退货寄回" in found and "地址" not in q:
        found.remove("退货寄回")
    if "退款到账" in found and "配送时效" in found and not re.search("发货|配送|送到|快递", q):
        found.remove("配送时效")
    return found


def supports(topic, source, text):
    if topic == "充电":
        return source.endswith(" · 蓝牙耳机") and "充电" in text
    _, title, pattern = POLICIES[topic]
    return source.endswith(" · "+title) and bool(re.search(pattern, text))


def required_tool(q):
    if STATUS.search(q):
        return "refund_status"
    if policy_topics(q) or SPEC.search(q) or re.search("政策|规则|条件|配送|到账|退货|寄回", q):
        return "search_policy"
    if LOGISTICS.search(q):
        return "get_logistics"
    if ORDER.search(q):
        return "get_order"
    return ""


def suggested(q):
    # 仅提到编号不能证明用户想问商品或实付。无法识别的子问必须另找依据。
    return required_tool(q) or ("get_order" if re.search(r"查(?:询)?(?:一下|下)?订单|订单状态|订单详情", q)
                                else "search_policy")


def label(q, tool):
    topics = policy_topics(q)
    if tool == "search_policy":
        return "、".join(topics) or (SPEC.search(q)[0] if SPEC.search(q) else TITLES[tool])
    return TITLES[tool]


def clauses(text):
    result = []
    for raw in BOUNDARY.split(text):
        part = raw.strip()
        if (len(part) < 2 or POLITE.fullmatch(part) or FRAME.fullmatch(part)
                or re.fullmatch(r"(?:订单号?)?\s*\d{5}\s*我?(?:先|暂时)?", part)):
            continue
        result.append(part)
    return result


def bind_context(parts):
    """把条件附到后项、证明材料追问附到前项。保留原词供知识检索和核查。"""
    bound, prefix = [], []
    for i, part in enumerate(parts):
        if re.fullmatch(r"(?:请|我想|想|再)?(?:问|咨询|请教)(?:一下|下)?|能不能|可不可以|能否", part):
            continue
        if not required_tool(part):
            if i+1 < len(parts) and (has(part, CONDITION) or re.search(
                    r"(?:快递员|配送员|骑手).{0,4}(?:在|到了)", part)):
                prefix.append(part)
                continue
            if bound and policy_topics(bound[-1]) and (requested_proof(part) or re.fullmatch(
                    r"(?:那|我|该|应该|现在|要)*(?:如何|怎么|有什么)(?:办|处理|解决|补救|手续|操作)", part)):
                bound[-1] += "，"+part
                continue
        bound.append("，".join([*prefix,part]))
        prefix.clear()
    return bound+prefix


def segments_for(question):
    """分句索引只用于语义与覆盖核对。交易授权始终使用完整原文。"""
    parts = bind_context(clauses(question))
    # 退货寄回后的运单填写和时限追问共用寄回规则。
    result = []
    for part in parts:
        if (result and "退货寄回" in policy_topics(result[-1])
                and re.search(r"填.{0,4}(物流|单号)|(?:几天|什么时候|多久).{0,4}填", part)):
            result[-1] += "，" + part
        else:
            result.append(part)
    return result


def requested_proof(q):
    return set(re.findall("照片|凭证|截图|视频|收据", q))


def plan_readonly(question):
    def kinds(parts):
        result = set()
        for q in parts:
            tool = required_tool(q)
            if tool:
                qualifiers = tuple(re.findall(r"纸质|专票|普票|专用发票|普通发票|红字|无线充|快充|防水|降噪", q))
                result.update((tool, topic, qualifiers) for topic in (policy_topics(q) or [""]))
        return result
    parts = bind_context(clauses(question))
    if len(parts) <= 1:
        return []
    if len(parts) > 6:
        return parts
    # “问了什么”相同不代表必须重复读同一订单。物流和金额保留不同证据。
    result, seen = [], set()
    for part in parts:
        tool = required_tool(part)
        if (not tool and any(required_tool(other)=="get_order" for other in parts)
                and re.fullmatch(r"(?:帮我|麻烦|请|查|看|核对|瞧|捋|一下|下|订单号?|\s)*\d{5}", part)):
            continue
        if tool in ("get_order", "get_logistics", "refund_status"):
            if tool in seen:
                continue
            seen.add(tool)
        result.append(part)
    if len(result) <= 1:
        return []
    # 含编号的未知子问不能与政策问题合并，否则另一项检索成功会掩盖未知项。
    if any(not required_tool(q) and re.search(r"\d{5}", q) for q in result):
        return result
    if len(kinds(result)) < 2:
        # 同一知识主题的分句通常在补充限定条件，组合检索以免漏掉限制。
        if len(set(map(suggested, result))) == 1 and not any(
                SPEC.search(p) and not policy_topics(p) for p in result):
            return []
    return result
