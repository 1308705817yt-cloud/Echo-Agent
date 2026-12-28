"""巡检信号及只读取证。时间窗使用左开右闭区间，质量风险不等于已证实的错答。"""
import json
from collections import Counter, defaultdict

from . import decisions, olist_monitor
from .decisions import DAY, summarize
from .knowledge import source_sections
from .privacy import public_excerpt, redact
from .topics import canonical


def business(db, now):
    return {f["metric"]: dict(title=f["label"]+"升高", guide=f["guide"],
            facts=dict(recent=f["recent"], past=f["past"])) for f in decisions.patrol(db, now)}


def business_metric(db, name, start, end):
    return summarize(decisions.observe(db, start, end)[name])


def quality_rows(db, start, end, *, details=False):
    fields = """,t.trace, (SELECT result FROM runs WHERE turn_id=t.id AND status='done') AS reply""" if details else ""
    rows = db.execute(f"""SELECT c.topic,t.outcome,t.degraded,f.helpful,t.ntools{fields}
        FROM turns t JOIN contacts c ON t.id=c.turn_id
        LEFT JOIN feedback f ON f.turn_id=t.id AND f.created<=?
        WHERE t.created>? AND t.created<=? AND t.intent NOT IN ('chat','profile','restricted','security')
        ORDER BY t.created DESC""", (end, start, end))
    for r in rows:
        bad = bool(r["degraded"] or r["outcome"] == "failed" or r["helpful"] == 0)
        yield canonical(r["topic"]), bad, r


def quality_metric(db, topic, start, end):
    return summarize([(key, bad) for key, bad, _ in quality_rows(db, start, end) if key == topic])


MEASURES = {"business": business_metric, "quality": quality_metric}


def quality(db, now):
    groups = defaultdict(list)
    for topic, bad, _ in quality_rows(db, now-DAY, now):
        groups[topic].append((topic, bad))
    signals = {}
    for topic, group in groups.items():
        stats = summarize(group)
        if stats["count"] >= 3 and stats["rate"] >= .3:
            signals[topic] = dict(title=topic+" · 回答风险集中", guide="抽查未解决反馈、失败或降级的回答",
                                  facts=dict(recent=stats, topic=topic))
    return signals


def knowledge(kb):
    """按原始小节检查。索引里的长文分片不算多份政策。"""
    current = tuple(source_sections(kb.folder))
    signals = {}
    titles = defaultdict(list)
    for filename, title, body in current:
        if not title or not body:
            signals["empty/"+filename+"/"+title] = dict(title="缺少有效政策正文",
                guide="检查一级标题和正文后重载索引", facts=dict(file=filename, title=title))
        else:
            titles[title].append((filename, body))
    for title, rows in titles.items():
        if len(rows) > 1:
            different = len({body for _, body in rows}) > 1
            signals["title/"+title] = dict(title=title+(" · 同名条款有差异" if different else " · 重复条款"),
                guide="核实版本、适用范围及生效时间", facts=dict(title=title, copies=len(rows),
                files=[name for name, _ in rows[:4]]))
    if current != kb.sections or not current:
        signals["index"] = dict(title="知识源与在线索引不一致", guide="核对源文件，修复后重启加载",
                                facts=dict(indexed=len(kb.sections), disk=len(current)))
    return signals


def samples(db, subject, at):
    result = []
    for topic, bad, row in quality_rows(db, at-DAY, at, details=True):
        if not bad or topic != subject:
            continue
        steps = json.loads(row["trace"] or "[]")
        # 只把回答与检索结果的本地比对计数发给调查模型，绝不复制客户原话或答复。
        reply = json.loads(row["reply"] or "{}")
        sources = set(reply.get("sources", []))
        hits = {item["source"] for step in steps if step.get("tool") == "search_policy"
                and isinstance(step.get("result"), list) for item in step["result"]
                if isinstance(item, dict) and isinstance(item.get("source"), str)}
        result.append(dict(outcome=row["outcome"], degraded=bool(row["degraded"]), helpful=row["helpful"],
                           public_hits=len(hits), citations=len(sources) if reply else None,
                           matched_sources=len(sources & hits) if reply else None,
                           calls=row["ntools"], tools=[(s.get("tool"), s.get("status")) for s in steps[:10]]))
        if len(result) == 5:
            break
    return result


def segments(db, name, at):
    recent = decisions.observe(db, at-DAY, at)[name]
    base = decisions.observe(db, at-8*DAY, at-DAY)[name]
    return [dict(group=redact(label, limit=50), recent=summarize([r for r in recent if r[0] == label]),
                 past=summarize([r for r in base if r[0] == label]))
            for label, _ in Counter(label for label, bad in recent if bad).most_common(5)]


def policies(kb, topic):
    hits = kb.search(topic, limit=3, lexical=True)
    return [public_excerpt(hit["source"], hit["text"][:320]) for hit in hits]


def source_diff(kb, title):
    disk = tuple(source_sections(kb.folder))
    def index(rows):
        sections = defaultdict(list)
        for file, name, text in rows:
            sections[(file, name)].append(text)
        return sections
    live, current = index(kb.sections), index(disk)
    keys = [key for key in sorted(set(live) | set(current))
            if key[1] == title or (not title and live.get(key) != current.get(key))]
    return [dict(file=redact(key[0], limit=80), title=redact(key[1], limit=80),
                 indexed=[redact(t, limit=220) for t in live.get(key, [])[:2]],
                 disk=[redact(t, limit=220) for t in current.get(key, [])[:2]]) for key in keys[:3]]


def tools(store, kb, incident):
    """参数固定在本告警范围内。模型只能选择下列读操作，不能传入 SQL、文件名或订单号。"""
    at, name = incident["raised"], incident["subject"]
    def read(fn, *args):
        with store.lock:
            return fn(store.db, *args)
    if incident["category"] == "olist":
        return olist_monitor.tools(incident)
    if incident["category"] == "business":
        return {
            "segments": ("异常集中分组及同组历史", lambda: read(segments, name, at)),
            "trend": ("最近三天逐日计数，最新在前", lambda: [
                read(business_metric, name, at-(i+1)*DAY, at-i*DAY) for i in range(3)]),
            "refund_states": ("窗口内创建的退款当前状态分布", lambda:
                store.rows("""SELECT status,COUNT(*) n FROM refunds WHERE created>? AND created<=?
                              GROUP BY status""", at-DAY, at)),
        }
    if incident["category"] == "quality":
        return {
            "samples": ("反馈、降级、工具状态、引用与本轮召回重合数。历史引用可能不在本轮，不能据此判错", lambda: read(samples, name, at)),
            "history": ("本主题之前七天的回答风险", lambda: read(quality_metric, name, at-8*DAY, at-DAY)),
            "policies": ("相关在线政策片段", lambda: policies(kb, name)),
        }
    if incident["category"] == "knowledge":
        title = json.loads(incident["facts"]).get("title", "")
        return {
            "versions": ("线上与磁盘小节对比，片段可能截断", lambda: source_diff(kb, title)),
            "index_stats": ("在线索引与源文件规模", lambda: dict(indexed=len(kb.sections),
                            fragments=len(kb.docs), disk=sum(1 for _ in source_sections(kb.folder)))),
            **({"policies": ("相关在线政策片段", lambda: policies(kb, title))} if title else {}),
        }
    return {}
