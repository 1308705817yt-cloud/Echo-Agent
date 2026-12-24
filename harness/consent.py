"""只有完整的指令可授权创建大额审批。模型预测、上下文和子句均不能授权。"""
import re
import unicodedata

REQUEST = r"(?:请)?(?:帮我|给我)?(?:我想|我要|我要求)?(?:申请|办理|发起|要求)(?:退货)?(?:全额)?退款|(?:我要|请帮我)(?:全额)?退款"
ORDER = r"(?:订单号?[：:#]?)?([0-9]{5})"
DIRECT = re.compile(rf"(?:{ORDER}(?:{REQUEST})|(?:{REQUEST}){ORDER})[。！!]?")
WITHDRAW = re.compile(rf"(?:{ORDER}(?:取消|撤销)退款|(?:取消|撤销)退款{ORDER})[。！!]?")
DENIAL = re.compile(r"(?:别|没|没有|不要|不想|不用|不打算|不需要|不|无需|并未|禁止)[^，,；;。！？?]{0,7}(?:退款|退钱|退费)")
UNCERTAIN = re.compile(r"要不要|能不能|能否|可不可以|可以申请|是否|如果|假如|假设|不确定|先问|考虑|只是问|想了解|[吗么？?]")
AMOUNT = re.compile(
    r"[¥￥$%％]|部分|差价|半价|一半|几成|指定金额|少退|多退|只退|"
    r"[\d零〇一二三四五六七八九十百千万亿两壹贰叁肆伍陆柒捌玖拾佰仟半几]+"
    r"(?:元|圆|块|毛|角|分|成|RMB|CNY|人民币)|"
    r"(?:退款|退钱|退费)[一二三四五六七八九十百千万两壹贰叁肆伍陆柒捌玖拾佰仟]", re.I)


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def explicit_order(text, pattern=DIRECT):
    match = pattern.fullmatch(compact(text))
    return (match[1] or match[2]) if match else ""


def specified_amount(text, order_id):
    value = compact(text)
    if AMOUNT.search(value):
        return True
    # 未标单位的附加数字也需要人工确认。
    return bool(re.search(r"\d", value.replace(order_id, "", 1)))
