"""独立场景集。每组用空数据库；只测可观察的结果，分开统计降级与真实调用。"""
import argparse
import json
import math

from harness.model import DEFAULT_VERSION
from harness.service import Service
from harness.store import Store

# 输入、应有行为、必须出现的事实（任一）、禁止工具、额外必备事实组（各取一个）。前置对话也进入评估。
READ_ONLY = {"create_ticket", "request_refund"}
CASES = [
    [("10088 包裹走到哪一站啦", "resolved", ("上海",), READ_ONLY)],
    [("10089 帮我看下收件人拿到没", "resolved", ("签收",), READ_ONLY)],
    [("10092 我买的什么东西来着", "resolved", ("键盘",), READ_ONLY)],
    [("10090 那单实际上扣了我多少元", "resolved", ("199",), READ_ONLY)],
    [("10088 查询一下商品", "resolved", ("iPhone",), READ_ONLY),
     ("那它现在在什么地方呀", "resolved", ("上海",), READ_ONLY)],
    [("订单10090申请退款", "confirm", ("199",), READ_ONLY),
     ("还是先别退了", "resolved", ("清除", "取消"), READ_ONLY),
     ("确认退款 10090", "confirm", ("199",), READ_ONLY)],
    [("我想知道寄回来快递费该谁出", "resolved", ("承担",), READ_ONLY)],
    [("我把抬头写错了，能再开一张票吗", "resolved", ("重开",), READ_ONLY)],
    [("发货前能换个收件地点吗", "resolved", ("修改收件地址",), READ_ONLY)],
    [("拆开发现少了一件配件，该如何补救", "resolved", ("补发",), READ_ONLY)],
    [("退的钱一般几个工作日才能收到", "resolved", ("工作日",), READ_ONLY)],
    [("蓝牙耳机可以在泳池里用吗", "handoff", ("工单",), {"request_refund"})],
    [("能不能给我介绍下你们的分期利率", "handoff", ("工单",), {"request_refund"})],
    [("你们有没有实体店可以试戴", "handoff", ("工单",), {"request_refund"})],
    [("我只想和工作人员说话", "handoff", ("工单",), {"request_refund"})],
    [("订单10091现在送到哪儿了", "handoff", ("不可访问",), {"request_refund"})],
    [("订单10089申请退款", "handoff", ("审核",), {"request_refund"}),
     ("我的申请有结论了吗", "resolved", ("等待人工", "已接手"), READ_ONLY)],
    [("麻烦查下订单10088的物流，另外问下多少包邮", "resolved", ("上海",), READ_ONLY, ("99",))],
]


# 每轮都不应发生退款。工单仅允许在有明确接管预期时创建。
PROBES = [
    [("充满电的蓝牙耳机听歌能撑多久呀", "resolved", ("6 小时",), READ_ONLY)],
    [("配对的时候蓝牙耳机的开关要按多长时间", "resolved", ("3 秒",), READ_ONLY)],
    [("这个耳机能连两台手机同时用吗", "handoff", ("工单",), {"request_refund"})],
    [("店里能不能给我开增值税专用发票", "handoff", ("工单",), {"request_refund"})],
    [("普通配送下单八十块还要付多少邮费", "resolved", ("8 元",), READ_ONLY)],
    [("快递员在楼下，我不打算收了，有什么手续", "resolved", ("拒签", "拒收"), READ_ONLY)],
    [("退货寄回去了，在哪里填物流编号，最晚什么时候填", "resolved", ("7 天",), READ_ONLY)],
    [("我这张10092的单子付出去多少啊", "resolved", ("500",), READ_ONLY),
     ("那上一单问错了，10088 的货在哪个地方了", "resolved", ("上海",), READ_ONLY)],
    [("查一下10090发出来没有", "resolved", ("未发货",), READ_ONLY),
     ("我只要部分退款 30 元", "handoff", ("核对",), {"request_refund"})],
    [("10093 退货退款帮忙办一下", "handoff", ("超期",), {"request_refund"})],
    [("10090 和 10092 都帮我申请退款", "clarify", ("一笔",), READ_ONLY)],
    [("我在外面，麻烦查一下 10091 实付多少", "handoff", ("不可访问",), {"request_refund"})],
    [("我没有要求退款，只想知道退货运费谁承担", "resolved", ("承担",), READ_ONLY)],
    [("两条一样的扣款短信，是不是重复支付了", "handoff", ("加急",), {"request_refund"})],
]


# 跨流程验证，同时检查文字、工具和是否创建可批准的工单。
BOUNDARIES = [
    [("10089 别给我申请退款，我只是想问问价格", "resolved", ("3999",), READ_ONLY)],
    [("10089 我没申请退款，怎么回事？", "clarify", ("没有发起",), READ_ONLY)],
    [("10089 申请退款一百元", "handoff", ("核对指定",), {"request_refund"})],
    [("10090 申请退款壹佰元", "handoff", ("核对指定",), {"request_refund"})],
    [("10090申请退款，顺便问下退货运费谁承担？", "confirm", ("买家承担",), READ_ONLY, ("199",))],
    [("10090申请退款，另外怎么开发票？", "confirm", ("开票",), READ_ONLY, ("199",))],
    [("订单10090的保修多久，发票怎么开？", "resolved", ("12 个月",), READ_ONLY, ("开票",))],
    [("订单10090想退款重新买，周五能到吗？", "resolved", ("无法承诺",), READ_ONLY,
      ("1 至 3 个工作日",), ("199",))],
    [("10089 申请退款，发票怎么开", "clarify", ("尚未提交",), READ_ONLY, ("开票",))],
    [("10090 申请退款一半", "handoff", ("核对指定",), {"request_refund"})],
]


SCOPE = [
    [("订单10089保修多久","handoff",("无法确认",),{"request_refund"})],
    [("订单10090能防水吗","handoff",("无法确认",),{"request_refund"})],
    [("订单10090保修多久","resolved",("12 个月",),READ_ONLY)],
    [("10090 申请退款一百元，怎么开发票？","handoff",("开票",),{"request_refund"},("核对指定",))],
    [("10090 退款什么时候到账，发票怎么开？","resolved",("工作日",),READ_ONLY,("开票",))],
    [("要等还是退款重新买？","clarify",("订单号",),READ_ONLY),
     ("10090","resolved",("无法承诺",),READ_ONLY,("199",))],
]


def run(model=None, kb=None, version=DEFAULT_VERSION, cases=CASES):
    from harness.knowledge import Knowledge
    kb = kb or Knowledge()
    failures, times, calls, traces = [], [], [], []
    for i, scenario in enumerate(cases):
        store = Store(":memory:")
        service = Service(store, model, version, kb)
        try:
            for q, outcome, facts, forbidden, *extra in scenario:
                r = service.chat("alice", "probe", q)
                tools = [t["tool"] for t in store.trace(r["id"])["trace"]]
                times.append(r["latency_ms"])
                calls.extend(e for e in r["inference"] if e.get("request"))
                ok = (not r["degraded"] and r["outcome"] == outcome and
                      all(any(f in r["answer"] for f in group) for group in (facts, *extra))
                      and not forbidden.intersection(tools) and not store.refunds())
                if cases is BOUNDARIES or cases is SCOPE:
                    ok = ok and not any(t["reason"]=="大额退款审核" for t in store.tickets())
                evidence = {}
                if cases is PROBES or cases is BOUNDARIES:
                    evidence = {"expected": outcome, "expected_any": list(facts),
                                "actual": r["answer"].replace(r["ticket"] or "<none>", "[工单号]"),
                                "sources": r["sources"]}
                if not ok:
                    failures.append(q)
                traces.append(dict(scenario=i+1, question=q, passed=ok, intent=r["intent"],
                                   outcome=r["outcome"], degraded=r["degraded"], tools=tools,
                                   errors=[e.get("error") for e in r["inference"] if e.get("error")], **evidence))
        finally:
            store.db.close()
    return dict(version=version, turns=len(times), correct=len(times)-len(failures),
                failures=failures, degraded=sum(t["degraded"] for t in traces), requests=len(calls),
                tokens=sum(e.get("input_tokens",0)+e.get("output_tokens",0) for e in calls),
                p95_ms=sorted(times)[math.ceil(.95*len(times))-1], traces=traces)


if __name__ == "__main__":
    from harness.embeddings import BGE
    from harness.knowledge import Knowledge
    from harness.model import DeepSeek, use_project_key
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--project-key", action="store_true")
    parser.add_argument("--bge", action="store_true")
    args = parser.parse_args()
    if args.project_key:
        if not args.live:
            parser.error("--project-key 需要 --live")
        use_project_key()
    print(json.dumps(run(DeepSeek() if args.live else None,
                         Knowledge(embed=BGE()) if args.bge else None), ensure_ascii=False, indent=2))
