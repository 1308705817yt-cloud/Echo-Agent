"""将口语分句归并成可核实的只读任务，执行和答复复核共用相同证据要求。"""
import re

from .knowledge import SPEC
from .topics import Topic
from .semantics import CONDITION, POLITE, has

# 标题绑定到知识库小节。多个属性可能共用一篇文档，仍需逐一核实正文。
POLICIES = {
    "修改发票": (r"重开|重新开|修改发票|(?:发票|抬头).{0,8}(?:错|有误|改)", "修改发票", r"重开"),
    "发票": (r"发票|开票|报销", "发票", r"开票|发票"),
    "退货运费": (r"(?:退货|退换|寄回|退回).{0,8}(?:快递费|邮费|运费)", "退货运费", r"承担"),
    "运费": (r"邮费|快递费|运费|包邮|免邮", "运费", r"包邮|收取"),
    "保修": (r"保修|质保|维修", "保修", r"保修|质保|维修"),
    "续航": (r"播放|续航|听歌|听音乐", "蓝牙耳机", r"播放|续航"),
    "配对": (r"配对|连手机", "蓝牙耳机", r"配对|连接"),
    "拒收": (r"拒收|拒签", "拒收", r"拒收|拒签"),
    "退款到账": (r"退款到账|退款.{0,6}(?:多久|几天|什么时候).{0,3}到", "退款到账", r"工作日|原路"),
    "退货寄回": (r"退货地址|退货寄回|退货寄到", "退货寄回", r"退货地址|寄回"),
    "缺件": (r"缺件|少发|漏发|配件不全", "缺件", r"补发"),
    "包装破损": (r"破损|外箱损坏|碎了", "包装破损", r"破损|损坏"),
    "修改地址": (r"修改地址|改址|收货地址|收件地址", "修改地址", r"修改收件地址"),
    "取消订单": (r"取消订单|撤销订单", "取消订单", r"取消订单"),
    "配送时效": (r"配送时效|多久发货|几天发货|多久能到", "配送时效", r"发货|送达"),
    "换货": (r"换货|发错|错发|尺码|色差", "颜色或尺码不符", r"换货"),
    "退款条件": (r"退款条件|退款政策|退货条件|退货政策", "退款条件", r"退款"),
}
LOGISTICS = re.compile(r"物流(?!编?号|单号)|快递(?!费|员)|到哪|发到|运输|送到|跟踪|签收|发出|寄出|发没发|发了没|到没到|"
                       r"(?:在|到|经过|抵达)了?(?:哪|什么).{0,3}(?:城市|地方|站)|(?:离|距).{0,6}多远|(?:到手|拿到|收到).{0,3}没")
PRICE = re.compile(r"实付|价格|多少钱|多少块|多钱|(?:花|付|扣).{0,6}多少")
ORDER = re.compile(PRICE.pattern+r"|买的?.{0,2}(?:啥|什么)|(?:什么|啥)(?:商品|东西)")
STATUS = re.compile(r"退款进度|退款了吗|退款状态|审核结果|退到哪|退了吗|退款到哪|退款记录")
TITLES = {"get_order": "商品与实付", "get_logistics": "物流", "refund_status": "退款进度",
          "search_policy": "政策或商品资料"}

# 断句只在有独立语义的连接处进行，不把“还有多久”中的“还有”当作分隔符。
BOUNDARY = re.compile(
    r"[，,；;？?。！!、\n]+|顺便|另外|以及|再帮我|还想(?:知道|了解|问)|再(?:问|说)(?:一下|下)|"
    r"(?:还有|同时|和|并且)(?=退|查|物流|(?:普通|寄回)?(?:运费|邮费)|发票|开票|保修|质保|申请|怎么|实付|价格|续航|配对|防水|降噪|拒收|换货|收货地址|收件地址)")
FRAME = re.compile(
    r"对了|还有|另外|顺便|(?:我)?(?:有|想问|要问)[一二两三四五六几\d]+(?:个|件)(?:事|问题|事情)(?:想问|想知道)?|"
    r"(?:我|我们)(?:正在|在|想|要)(?:对账|核账|报销|出差|路上|外面)|"
    r"(?:先|暂时)?(?:放一放|放着|等等|缓一缓)|(?:稍后|回头|以后|晚点|等会儿?|明天|饭后)?(?:再说|再聊|再讨论)|"
    r"(?:那|刚才|刚刚|不好意思|抱歉|我|上一?[次轮单句]|订单号?)*(?:问|说|填|搞|弄|打|输|看)错了?[啊呀]?")


def include_price(t):
    return bool(PRICE.search(t.query)) or not any(PRICE.search(span) for span in t.excluded)


def policy_topics(q):
    found = [Topic(k).value for k,(trigger,_,_) in POLICIES.items() if re.search(trigger, q)]
    for specific, common in (("修改发票","发票"), ("退货运费","运费")):
        if specific in found and common in found:
            found.remove(common)
    if "退货运费" in found and "退货寄回" in found and "地址" not in q:
        found.remove("退货寄回")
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
            if i+1 < len(parts) and has(part, CONDITION):
                prefix.append(part)
                continue
            if bound and policy_topics(bound[-1]) and requested_proof(part):
                bound[-1] += "，"+part
                continue
        bound.append("，".join([*prefix,part]))
        prefix.clear()
    return bound+prefix


def requested_proof(q):
    return set(re.findall("照片|凭证|截图|视频|收据", q))


def plan_readonly(question, model_parts):
    local = clauses(question)
    # 如果模型把限定词切离了原本的问题，使用原文分句，以免改答通用政策。
    planned = [q for span in model_parts for q in clauses(span)]
    def kinds(parts):
        result = set()
        for q in parts:
            tool = required_tool(q)
            if tool:
                qualifiers = tuple(re.findall(r"纸质|专票|普票|专用发票|普通发票|红字|无线充|快充|防水|降噪", q))
                result.update((tool, topic, qualifiers) for topic in (policy_topics(q) or [""]))
        return result
    use_model = len(planned) >= 2 and kinds(local) <= kinds(planned)
    parts = bind_context(planned if use_model else local)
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
    if not use_model and len(kinds(result)) < 2:
        # 同一知识主题的分句通常在补充限定条件，组合检索以免漏掉限制。
        if len(set(map(suggested, result))) == 1 and not any(
                SPEC.search(p) and not policy_topics(p) for p in result):
            return []
    return result
