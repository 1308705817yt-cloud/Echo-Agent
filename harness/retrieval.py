"""带身份过滤的只读检索。排序和去重不依赖模型的草稿或审计日志。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
import re
from time import perf_counter

from .aftersales import order_status
from .common import Blocked, ToolError, ToolStatus
from .orders import get_logistics, get_order
from .dialogue import projected
from .policy import protected_intent
from .privacy import public_excerpt, redact
from .state import ToolResult

MAX_BATCH = 4
RETAIL_READS = ("get_product","list_orders","get_profile")
NAMES = ("search_policy", "get_order", "get_logistics", "get_status")


def remaining_reads(t):
    # 只读工具的上限独立于更严格的全局限额，不能吞掉全局预算内的转人工余量。
    return max(0, min(10, t.execution.tool_limit) - len(t.evidence.calls))


def order_ids(text):
    """按首次出现顺序提取候选编号，允许紧邻汉字和标点。读取权限由业务库独立校验。"""
    return list(dict.fromkeys(re.findall(r"(?<!\d)[0-9]{5}(?!\d)", text)))


def authorized_ids(t):
    # 近期和当前用户明确提供的单号仍可首查。更早的编号只允许复查此前已读的对象。
    # 候选编号不代表归属，读取时仍按当前客户重新过滤，不能授予写操作。
    memory = t.business.memory
    recent = [redact(x["user"]) for x in memory.get("history", [])[-3:]
              if not protected_intent(x["user"])]
    ids = set(order_ids("\n".join([*recent, redact(t.question)])))
    ids.update(memory.get("recent_orders", []))
    if t.execution.retail:
        for call in t.evidence.calls:
            if call.tool == "list_orders" and call.value:
                ids.update(r["单号"] for r in call.value["本人订单"])
        for entry in memory.get("query_history", []):
            if entry.get("tool") == "list_orders":
                ids.update(r["单号"] for r in entry.get("记录",{}).get("本人订单",[]))
    return ids - set(t.execution.excluded_ids)


def query_key(name, arg):
    # 大小写或连续空白不构成新查询。保留完整词之间的边界。
    return (name, " ".join(arg.casefold().split()))


def public_terms(text):
    # 先对完整输入脱敏，避免截断留下凭据前缀。只移除敏感片段与控制符。
    clean = redact(text, limit=len(text)).replace("[已隐藏]", " ")
    return " ".join("".join(c if c.isprintable() else " " for c in clean).split())


class QueryIndex:
    """只索引本轮工具记录。按阶段重建，不将派生状态写入断点或从日志恢复。"""
    def __init__(self, calls):
        self.calls = tuple(calls)
        self.results = {}
        self.attempted = set()
        self.denied = set()
        failed, verified = [], set()
        for call in self.calls:
            oid = call.arguments.get("order_id")
            key = query_key(call.tool, call.arguments.get("question") or oid or "")
            self.results[key] = call
            if not oid:
                continue
            self.attempted.add(oid)
            if call.status == ToolStatus.ACCESS_DENIED:
                self.denied.add(oid)
            if call.status == ToolStatus.FIELD_MISSING:
                # 映射源已验证订单归属，只有指定字段不可用。
                continue
            if call.error:
                failed.append(oid)
            elif call.value:
                verified.add(oid)
        self.unverified = [oid for oid in dict.fromkeys(failed) if oid not in verified]

    def get(self, name, arg):
        return self.results.get(query_key(name, arg))

    def evidence(self):
        """只投影已获准的记录和公开片段，保留空结果和失败工具的缺口。"""
        docs, records, gaps = {}, {}, []
        for c in self.calls:
            if c.queried_at and (c.error or not c.value):
                gaps.extend(row for row in projected(c) if "结果" in row)
            if c.error:
                continue
            if c.tool == "search_policy":
                for hit in c.value:
                    key = (hit["source"], hit["text"])
                    docs[key] = min(docs.get(key, float("inf")), hit.get("position", float("inf")))
            elif c.tool in RETAIL_READS:
                records[c.tool,c.arguments["question"]] = dict(tool=c.tool,参数=c.arguments["question"],记录=c.value)
            else:
                oid = c.arguments["order_id"]
                records[c.tool, oid] = dict(tool=c.tool, 订单号=oid, 记录=c.value)
        data = {"店铺资料": [{"来源": s, "正文": text} for s, text in sorted(docs, key=docs.get)],
                "业务记录": [records[k] for k in sorted(records)]}
        if gaps:
            data["本轮未取得结果"] = gaps
        if self.unverified:
            data["未能核实的单号（不推断原因）"] = self.unverified
        return data


def validated(entries, t, limit, issues=None, *, index=None):
    ids = authorized_ids(t)
    index = index or QueryIndex(t.evidence.calls)
    seen = set(index.results)
    batch = []

    def note(reason):
        if issues is not None:
            issues[reason] = issues.get(reason, 0) + 1

    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"tool", "argument"}:
            note("查询结构无效")
            continue
        name, arg = entry["tool"], entry["argument"]
        if (name not in NAMES and not (t.execution.retail and name in RETAIL_READS)) or not isinstance(arg, str):
            note("工具或参数无效")
            continue
        if name in t.execution.unavailable_tools:
            note(name + " 当前数据源未接入")
            continue
        arg = arg.strip()
        if name in ("list_orders","get_profile"):
            if arg not in ("","self"):
                note("只能查询当前客户")
                continue
            arg = "self"
        elif name in ("search_policy","get_product"):
            clean = public_terms(arg)
            if not clean:
                note("缺少可检索的公开词")
                continue
            if clean != arg:
                note("已清理检索词")
            if len(clean) > 500:
                note("长检索词已截短")
                clean = clean[:500].rstrip()
            arg = clean
        elif arg not in ids:
            note("订单号未提供或已排除")
            continue
        elif arg in index.denied:
            note("拒绝访问")
            continue
        key = query_key(name, arg)
        if key in seen:
            note("重复查询")
        elif len(batch) >= limit:
            note("查询数量超限")
        else:
            batch.append(dict(tool=name, argument=arg))
            seen.add(key)
    return batch


def read_record(db, owner, name, oid):
    """只投影当前客户获准的业务字段。"""
    if name == "get_order":
        row = get_order(db, owner, oid)
        value = {"商品": row["商品"], "实付元": row["价格"],
                 "状态": row["状态"], "签收天数": row["签收天数"]}
        if "退款状态" in row:
            value["退款状态"] = row["退款状态"]
        return value
    if name == "get_logistics":
        row = get_logistics(db, owner, oid)
        return {k: row[k] for k in ("快递公司", "快递单号", "最新物流", "物流状态", "预计送达时间") if k in row}
    raise Blocked("未授权查询")


def fetch(tools, owner, ids, entry):
    """工作线程只读。所有授权、调用结果和审计由主线程按计划顺序归档。"""
    name, arg = entry["tool"], entry["argument"]
    stamp, start = datetime.now(timezone.utc).isoformat(), perf_counter()
    args = {"question" if name == "search_policy" or name in RETAIL_READS else "order_id": arg}
    try:
        if name == "search_policy":
            hits = tools.kb.candidates(arg)
            value = []
            for hit in hits[:3]:
                item = public_excerpt(hit["source"], hit["text"])
                # 只随命中片段存入断点，不把索引或排序分数发给模型。
                pos = hit.get("position")
                if type(pos) is int and pos >= 0:
                    item["position"] = pos
                value.append(item)
        elif tools.store.retail and (name in RETAIL_READS or (name in NAMES and arg in ids)):
            from .retail_data import read
            with tools.store.lock:
                value = read(tools.store.db,owner,name,arg)
        elif name in ("get_order", "get_logistics", "get_status") and arg in ids:
            # 保留上层显式编号校验。外部评测数据源同样按客户过滤，拒绝后不回查本店。
            if name == "get_status":
                if tools.record_reader is not None:
                    raise Blocked("外部订单无本店业务记录")
                result, ticket = order_status(tools.store, owner, arg)
                value = {label: result[k] for k, label in (("decision","审核进度"),("payment","退款进度"))
                         if k in result}
                if "decision" in ticket:
                    value["工单进度"] = ticket["decision"]
                if "cents" in result:
                    value["退款金额元"] = result["cents"] / 100
            elif tools.record_reader is not None:
                value = tools.record_reader(owner, name, arg)
            else:
                with tools.store.lock:
                    value = read_record(tools.store.db, owner, name, arg)
        else:
            raise Blocked("未授权查询")
        result = ToolResult(name, args, value)
    except Blocked as exc:
        result = ToolResult(name, args, error=exc.public, status=exc.status)
    except Exception:
        result = ToolResult(name, args, error=ToolError.public, status=ToolError.status)
    return replace(result, queried_at=stamp), stamp, (perf_counter()-start)*1000


def execute_batch(tools, t, entries):
    state = t.execution
    batch = validated(entries, t, min(MAX_BATCH, state.tool_limit - len(t.evidence.calls)))
    start = len(t.evidence.calls)
    if batch:
        ids = authorized_ids(t)
        for result, stamp, ms in read_batch(tools,t.request.owner,ids,batch,state.retail):
            tools._record(t,result,stamp,ms)
            if not result.error and "order_id" in result.arguments:
                oid = result.arguments["order_id"]
                t.business.order_id = oid
                t.business.bind_order(oid)
                intent = "logistics" if result.tool == "get_logistics" else "order"
                t.plan = replace(t.plan,intent=intent)
    calls = t.evidence.calls[start:]
    t.trace.record(dict(stage="lookup_executed", tools=[c.tool for c in calls],
                        errors=sum(bool(c.error) for c in calls)))


def read_batch(tools,owner,ids,batch,serial):
    if serial:
        for entry in batch:
            yield fetch(tools,owner,ids,entry)
        return
    with ThreadPoolExecutor(max_workers=len(batch)) as pool:
        jobs = [pool.submit(fetch,tools,owner,ids,entry) for entry in batch]
        for job in jobs:
            yield job.result()
