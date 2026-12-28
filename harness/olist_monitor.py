"""Olist 历史巡检。以订单为粒度，先构造完整签收周，再用前四个日历周作为基线。"""
from collections import defaultdict
from contextlib import closing
from datetime import date, timedelta
from functools import lru_cache
import json
from pathlib import Path

from experiments import olist
from .investigation import detect

DATABASE = Path(__file__).resolve().parents[1]/olist.DATABASE
WEEK = timedelta(days=7)
METRICS = {"late":"延迟签收率","low":"低评分率"}
AXES = {"region":"收货州","category":"商品品类","origin":"发货州"}


def snapshot():
    info = DATABASE.stat()
    return _summarize(DATABASE,info.st_mtime_ns,info.st_size)


def metric(n, count):
    return dict(n=n,events=count,rate=round(count/n,5) if n else 0)


@lru_cache(maxsize=2)
def _summarize(path, modified, size):
    with closing(olist.connect(path)) as db:
        orders = olist.metadata(db)["counts"]["orders"]
        rows = db.execute("""SELECT date(arrived,'-6 days','weekday 1') monday,count(*) n,
            sum(delay) late,count(CASE WHEN answered<=date(arrived,'weekday 0') THEN rating END) rated,
            sum(CASE WHEN answered<=date(arrived,'weekday 0') AND rating<=2 THEN 1 ELSE 0 END) low
            FROM deliveries GROUP BY monday ORDER BY monday""").fetchall()
        last = date.fromisoformat(db.execute("SELECT max(arrived) FROM deliveries").fetchone()[0])
    series = {date.fromisoformat(r["monday"]):{"late":metric(r["n"],r["late"]),
                "low":metric(r["rated"],r["low"])} for r in rows}
    alerts = {}
    for week,record in series.items():
        if week+WEEK-timedelta(days=1) > last:
            continue
        for field,label in METRICS.items():
            now = record[field]
            history = [series.get(week-i*WEEK,{}).get(field,metric(0,0)) for i in range(1,5)]
            base = metric(sum(x["n"] for x in history),sum(x["events"] for x in history))
            if not detect(now,base):
                continue
            alerts[f"{week}/{field}"] = dict(title=f"Olist 历史 · {week} 周{label}升高",
                guide="复核相关品类和地区，区分交运和在途时长，不能从低评分推断产品缺陷。",
                facts=dict(week=week.isoformat(),metric=label,source="Olist 历史回放",
                           current=now,baseline=base,definition="签收周对比此前四周，低评分为周末前已答评价中的1至2星"))
    return dict(orders=orders,deliveries=sum(r["n"] for r in rows),weeks=len(rows),signals=alerts,
                series=series,last=last)


def groups(week,field,axis):
    if axis not in AXES:
        raise ValueError("未知调查维度")
    with closing(olist.connect(DATABASE)) as db:
        rows = db.execute(f"""SELECT {axis} segment,arrived>=? recent, count(*) n, sum(delay) late,
            count(CASE WHEN answered<=date(arrived,'weekday 0') THEN rating END) rated,
            sum(CASE WHEN answered<=date(arrived,'weekday 0') AND rating<=2 THEN 1 ELSE 0 END) low,
            round(avg(CASE WHEN dispatch_days>=0 THEN dispatch_days END),2) dispatch,
            round(avg(CASE WHEN transit_days>=0 THEN transit_days END),2) transit
            FROM deliveries WHERE arrived>=? AND arrived<? GROUP BY segment,recent""",
            (week.isoformat(),(week-4*WEEK).isoformat(),(week+WEEK).isoformat())).fetchall()
    pairs = defaultdict(dict)
    for r in rows:
        sample = metric(r["n"],r["late"]) if field=="late" else metric(r["rated"],r["low"])
        pairs[r["segment"]][r["recent"]] = dict(**sample,dispatch_days=r["dispatch"],transit_days=r["transit"])
    result = []
    for label,pair in pairs.items():
        if len(pair)<2 or pair[0]["n"]<25 or pair[1]["n"]<10:
            continue
        now,base = pair[1],pair[0]
        result.append(dict(group=label,current=now,baseline=base,
                           excess=round(now["events"]-base["rate"]*now["n"],2)))
    return sorted(result,key=lambda x:-x["excess"])[:5]


def tools(incident):
    monday,field = incident["subject"].split("/")
    return {key: (f"按{label}查超额事件最多的5组，含交运与在途均值（天）",
                  lambda axis=key: groups(date.fromisoformat(monday),field,axis))
            for key,label in AXES.items()}


def review(incident):
    monday,field = incident["subject"].split("/")
    later = date.fromisoformat(monday)+WEEK
    history = snapshot()
    after = history["series"].get(later,{}).get(field)
    before = json.loads(incident["facts"])["current"]
    if not after or after["n"]<50 or later+WEEK-timedelta(days=1)>history["last"]:
        return dict(note="历史次周样本不足，未计算变化。")
    return dict(before=before,after=after,delta=round(after["rate"]-before["rate"],5),
                note="历史次周观察，无法据此评估今天的处理效果。")
