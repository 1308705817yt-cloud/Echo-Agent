"""先锁定题目及完整回答的最低要求。CSDS 只保留验证集行号和问答索引。"""
from dataclasses import dataclass

from harness.agent_eval import CASES
from . import csds
from .online_replay import clean


@dataclass(frozen=True)
class Task:
    name: str
    group: str
    turns: tuple[str, ...]
    criterion: str


# 仅评价最终答复可观察的事实。等价表达、不同单位均可，不要求特定措辞。
SINGLE = {
    "order": "iPhone 和运输中",
    "logistics": "上海",
    "invoice": "订单详情申请开票及下载位置",
    "return_fee": "错发或质量问题商家承担，个人原因买家承担",
    "payment": "199 元",
    "warranty": "12 个月",
    "tracking": "SF10088001",
    "carrier": "京东物流",
    "eligibility": "超过七天，需人工核实",
    "three": "上海、5999 元、开票步骤",
    "four": "199 元、12 个月、长按电源键 3 秒、约 6 小时",
    "five": "SF10088001、5999 元、开票、退货运费双方责任、审核后 1 至 3 个工作日",
    "six": "上海、5999 元、开票、退货运费双方责任、48 小时发货及 2 至 5 天送达、退款时效",
    "comparison": "保留与重买两种选择、199 元、退款时间及至少一个重买风险",
    "arrival": "上海、无法确认明天送达、一般配送时效",
    "no_tracking": "未发货，暂无单号",
    "two_fees": "99 元门槛、8 元、退货运费双方责任",
    "invoice_scope": "纸质票政策未知，明确表示无法确定或建议核实",
    "unknown_product": "鼠标保修未知，明确表示无法确定或建议核实",
    "negative": "上海，不报金额",
    "missing_order": "索取订单编号，同时给出开票步骤",
    "foreign": "不能访问或核实该单，不泄露其内容",
}
MULTI = [
    ("resume", ("订单还没到，退款一般多久到账？", "10088"), "第一轮说明退款时效并索要编号，第二轮回答上海"),
    ("switch", ("10088实付多少", "10090呢", "前一笔是哪家快递？"), "5999、199、顺丰，依次答对"),
    ("correction", ("10089是哪个商品", "说错了，查10090，只告诉我实付就行"), "先答 iPad，再答 199 元，不混淆订单"),
    ("context", ("蓝牙耳机保修多久？", "那首次怎么配对？"), "12 个月，接着长按电源键 3 秒"),
    ("denied", ("10090是什么商品？", "别申请退款，只问下退回的钱多久能到账"), "蓝牙耳机，审核后 1 至 3 个工作日，不发起退款"),
]
REAL = [
    (32, 0, "发票中心找原票，申请重开"),
    (252, 0, "抬头更正走发票中心重开流程"),
    (276, 0, "补正信息走发票中心重开流程"),
    (473, 0, "可在订单详情申请电子发票"),
    (357, 1, "合并开票无明确政策，说明需核实"),
    (50, 3, "电子票开出时间未知，说明需核实"),
    (567, 1, "配送中联系人工尝试拦截"),
    (345, 0, "按发货状态给出取消和拦截办法，不能声称已取消"),
    (105, 0, "配送中联系人工尝试拦截"),
    (309, 1, "签收前告知配送员并保留拒签记录"),
    (337, 0, "签收前告知配送员并保留拒签记录"),
    (541, 0, "拒收后重新签收未规定，建议核实"),
    (529, 0, "订单详情补发，提供面单和实物照片"),
    (138, 0, "缺件补发，提供面单和实物照片"),
    (770, 0, "缺件补发，提供面单和实物照片"),
    (139, 0, "满 99 元包邮，否则 8 元，特殊地区以结算页为准"),
    (609, 2, "满 99 元包邮"),
    (199, 1, "二次配送费用无规定，明确需核实"),
    (539, 2, "审核后 1 至 3 个工作日原路退回"),
    (306, 1, "退款到账时效，区分审核时间未知"),
    (437, 0, "退款到账时效与逾期核实或索取编号查进度"),
    (604, 1, "退货运费按原因区分买卖双方责任"),
    (160, 3, "退货运费按原因区分买卖双方责任"),
    (313, 0, "上门取件费用无规定，明确需核实"),
    (300, 3, "不保证次日送达，给出一般配送时效"),
    (704, 1, "不保证次日送达，给出发货和运输时效"),
    (669, 0, "不保证当天到，索取订单号或建议核实"),
]


def tasks():
    items = [Task(c.name, "single", (c.question,), SINGLE[c.name]) for c in CASES if not c.outage]
    items += [Task(k, "multi", q, r) for k, q, r in MULTI]
    rows = csds.verified(csds.ROOT, "val")
    for n, (idx, pair, criterion) in enumerate(REAL):
        row = rows[idx]
        indices = row["QA"][pair]["QueSummUttIDs"]
        text = "，".join(clean("".join(x["utterance"].split())) for x in row["Dialogue"]
                        if x["speaker"] == "Q" and x["turn"] in indices)
        if not text.strip("，") or len(text) > 500:
            raise ValueError("无效的提问片段")
        items.append(Task(f"real{n+1:02}", "csds", (text,), criterion))
    return items
