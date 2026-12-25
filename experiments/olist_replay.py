"""Olist 周回放。日期按原始当地日历，周一到周日，不使用模拟退款或干预效果。"""
from datetime import date, timedelta
from statistics import mean

from harness.investigation import detect, investigate_groups
from .olist import metadata

DIMENSIONS = {"region":"收货州","origin":"商家所在州","category":"商品品类","seller":"商家"}
MODES = {"arrived":"按签收周回放", "due":"按预计送达周复盘"}
WEEK = timedelta(days=7)


def counts(n, late):
    return dict(n=n, events=late, rate=round(late/max(n,1),5))


def summarize(rows):
    """分段只比较下单、交运、签收顺序有效的订单。"""
    timed = [r for r in rows if r["dispatch_days"] is not None and r["transit_days"] is not None
             and min(r["dispatch_days"],r["transit_days"])>=0]
    late = sum(r["delay"] for r in rows)
    rated = [r["rating"] for r in rows if r["rating"] is not None]
    return dict(**counts(len(rows),late),delays=late,timed=len(timed),
                dispatch=round(mean(r["dispatch_days"] for r in timed),2) if timed else None,
                transit=round(mean(r["transit_days"] for r in timed),2) if timed else None,
                rated=len(rated),low=sum(x<=2 for x in rated))


def summary(db):
    result = {}
    for row in db.execute("""SELECT delay, count(*) n, count(rating) rated, sum(rating<=2) low,
                  sum(CASE WHEN dispatch_days>=0 AND transit_days>=0 THEN 1 ELSE 0 END) timed
                  FROM deliveries GROUP BY delay"""):
        result["late" if row["delay"] else "on_time"] = dict(
            n=row["n"],rated=row["rated"],low=row["low"] or 0,timed=row["timed"],
            low_rate=round(row["low"]/row["rated"],5) if row["rated"] else None)
    return result


def timeline(db, mode):
    """概览供用户导航。不会将全期摘要、未来周次或告警发给模型。"""
    if mode not in MODES:
        raise ValueError("未知的时间口径")
    groups = {date.fromisoformat(r["monday"]):counts(r["n"],r["late"])
              for r in db.execute(f"""SELECT date({mode},'-6 days','weekday 1') monday,
                    count(*) n, sum(delay) late FROM deliveries GROUP BY monday""")}
    purchases = {date.fromisoformat(r["monday"]):r["n"] for r in db.execute("""
        SELECT date(order_purchase_timestamp,'-6 days','weekday 1') monday, count(*) n
        FROM orders WHERE date(order_purchase_timestamp) IS NOT NULL GROUP BY monday""")}
    weeks = []
    dates = groups.keys() | purchases.keys()
    monday = min(dates)
    while monday<=max(dates):
        current = groups.get(monday,counts(0,0))
        base = counts(sum(w["n"] for w in weeks[-4:]),sum(w["events"] for w in weeks[-4:]))
        weeks.append(dict(week=monday.isoformat(), purchases=purchases.get(monday,0),
                          **current, alert=bool(detect(current,base))))
        monday += WEEK
    return weeks


def investigate_week(db, mode, monday, model=None):
    if mode not in MODES or monday.weekday()!=0 or not 2<=monday.year<=9998:
        raise ValueError("请指定回放模式和有效周一日期")
    stop = monday+WEEK
    start = monday-4*WEEK
    # 签收回放仅使用各订单签收周结束时已有的评分。预计周口径允许事后查看最终结果。
    sql = f"""SELECT {mode} AS day, delay, region, origin, category, seller,
        CASE WHEN ?='due' OR answered<=date(arrived,'weekday 0') THEN rating END AS rating,
        dispatch_days,transit_days FROM deliveries WHERE {mode}>=? AND {mode}<?"""
    current, past = [], []
    for row in db.execute(sql,(mode,start.isoformat(),stop.isoformat())):
        (current if row["day"]>=monday.isoformat() else past).append(row)
    now, base = summarize(current), summarize(past)
    signal = detect(now,base)
    investigation = None
    if signal:
        investigation = investigate_groups(current,past,signal,model,4,dimensions=DIMENSIONS,
            summarize=summarize,limit=5,
            task=MODES[mode]+"。历史只读回测。异常为每单延迟签收，按日历日判断。只看每组超额延迟最多的前五项。"
                 "dispatch 是下单到交运的平均天数，transit 是在途平均天数，timed 是有效样本。"
                 "比较两个阶段相对历史的增幅，选择需优先核查的分组。")
    return dict(mode=mode,week=monday.isoformat(),through=(stop-timedelta(days=1)).isoformat(),
                current=now,baseline=base,investigation=investigation)


def backtest(db):
    report = dict(**metadata(db),summary=summary(db), modes={})
    for mode in MODES:
        weeks = timeline(db,mode)
        alerts = []
        for week in weeks:
            if week["alert"]:
                info = investigate_week(db,mode,date.fromisoformat(week["week"]))
                diagnosis = info["investigation"]
                alerts.append(dict(week=info["week"],current=info["current"],baseline=info["baseline"],
                                   target=diagnosis["target"],path=[s["axis"] for s in diagnosis["trace"]]))
        report["modes"][mode] = dict(weeks=len(weeks),alerts=alerts)
        report["summary"][mode+"_alerts"] = len(alerts)
    return report
