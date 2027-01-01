"""把模型请求拆成可执行的只读查询和有明确来源的商品依赖。"""
from collections import Counter

from .knowledge import terms
from .privacy import redact
from .retrieval import authorized_ids, order_ids, public_terms, validated

PRODUCT = "{商品}"


def candidates(t, raw=None):
    # 仅作为理解提问的线索。不能由搜索词发起私人记录读取。
    ids = authorized_ids(t)
    text = redact(t.request.question) if raw is None else raw
    return [oid for oid in order_ids(text) if oid in ids]


def report(t, task, issues):
    if issues:
        feedback = task.setdefault("feedback", {})
        for key, count in issues.items():
            feedback[key] = feedback.get(key, 0) + count
        t.trace.record(dict(stage="query_feedback", task=task["id"], reasons=dict(issues)))


def requested_orders(requests):
    return [q["argument"].strip() for q in requests
            if isinstance(q, dict) and set(q) == {"tool", "argument"}
            and q["tool"] == "get_order" and isinstance(q["argument"], str)]


def product_query(text, oid, linked):
    # 只解释独立引用。保留型号、金额、量值中的数字。
    return " ".join(PRODUCT if part == oid else part for part in text.split()
                    if part == oid or part not in linked)


def prepare(t, task, requests, *, supplement=False, needs_status=True, planned=()):
    issues = Counter()
    entries = validated(requests, t, len(requests), issues)
    selected = []
    for q in entries:
        if q["tool"] == "get_status" and not needs_status:
            issues["任务未要求查询业务进度"] += 1
        else:
            selected.append(q)
    # 同一工具已读时仍可指明这次补查引用的是哪一单。
    ids = authorized_ids(t)
    requested = requested_orders(requests)
    orders = list(dict.fromkeys(oid for oid in requested if oid in ids))
    known = [c.arguments["order_id"] for c in t.evidence.calls if c.tool == "get_order"]
    available = list(dict.fromkeys([*orders, *known, *planned]))
    local = [q["argument"] for q in selected if q["tool"] != "search_policy"]
    refs = orders or local
    if not refs and not requested:
        if not supplement:
            refs = sorted(oid for oid in ids if oid in task["goal"] or oid in task["required_answer"])
        if not refs:
            choices = available or candidates(t)
            if len(choices) == 1:
                refs = choices
    for q in selected:
        if q["tool"] != "search_policy" or q.get("business"):
            if q not in task["queries"]:
                task["queries"].append(q)
            continue
        text = q["argument"]
        linked = [oid for oid in available if oid in text.split()]
        if PRODUCT not in text and not linked:
            task["queries"].append(q)
            continue
        targets = linked or refs
        if not targets:
            issues["商品指代不明确，仅查通用资料"] += 1
            generic = public_terms(text.replace(PRODUCT, " "))
            if generic:
                task["queries"].append(dict(tool="search_policy", argument=generic))
            continue
        for oid in dict.fromkeys(targets):
            template = product_query(text, oid, linked)
            depend(task, oid, template)
    if supplement and orders:
        # 首轮只有公开检索，模型补查时才确认要查哪张订单。复用原检索方向。
        for other in t.execution.tasks:
            for q in other["queries"].copy():
                if q["tool"] != "search_policy" or q.get("business"):
                    continue
                for oid in orders:
                    if oid in q["argument"].split():
                        depend(other, oid, product_query(q["argument"], oid, orders))
    report(t, task, issues)


def depend(task, oid, template):
    read = dict(tool="get_order", argument=oid)
    if read not in task["queries"]:
        task["queries"].append(read)
    link = dict(oid=oid, template=template)
    links = task.setdefault("dependencies", [])
    if link not in links:
        links.append(link)


def resolve(t, index):
    """一次只展开已返回的订单。未执行的依赖随任务断点保存。"""
    for task in t.execution.lookup_tasks:
        waiting, issues = [], Counter()
        for link in task.get("dependencies", []):
            oid = link["oid"]
            record = index.get("get_order", oid)
            if not record and oid not in index.denied:
                waiting.append(link)
                continue
            row = record.value if record and not record.error else {}
            names = row.get("商品") or row.get("商品类别")
            names = names if isinstance(names, list) else [names]
            products = dict.fromkeys(public_terms(s) for s in names if isinstance(s, str))
            products.pop("", None)
            if not products:
                issues["未核实商品，无法关联商品资料"] += 1
            # 即使无法确认商品，也允许以剩余词查询一般条款。
            expanded = [dict(tool="search_policy", argument=link["template"].replace(PRODUCT, name))
                        for name in products or [""]]
            for q in validated(expanded, t, len(expanded), issues, index=index):
                if q not in task["queries"]:
                    task["queries"].append(q)
        task["dependencies"] = waiting
        report(t, task, issues)


def related_title(t):
    """取多次查询的共同主题，利用标题检索相邻条款。至多一次。"""
    counts = Counter()
    reads = [c for c in t.evidence.calls if c.tool == "search_policy" and not c.error
             and not c.arguments.get("business")]
    for call in reads:
        titles = dict.fromkeys(h["source"].partition(" · ")[2] for h in call.value)
        counts.update(title for title in titles if title)
    if not counts or len(reads) < 2:
        return
    # 排除仅因正文相似而重复出现的干扰主题。按不同查询共同关心的词选择标题，
    # 在多个标题都出现的通用词权重较低。分数相等时优先更多查询命中的标题。
    words = Counter(word for c in reads for word in terms(c.arguments["question"]))
    vocabulary = {title:terms(title) for title in counts}
    frequency = Counter(word for topic in vocabulary.values() for word in topic)

    def relevance(title):
        score = sum(words[w] / frequency[w] for w in sorted(vocabulary[title]) if words[w] > 1)
        return score, counts[title]

    title = max(counts, key=relevance)
    if not relevance(title)[0] and counts[title] < 2:
        return
    for q in validated([dict(tool="search_policy", argument=title)], t, 1):
        source_queries = {c.arguments["question"] for c in reads
                          if any(h["source"].partition(" · ")[2] == q["argument"] for h in c.value)}
        task = next((task for task in t.execution.lookup_tasks if any(
            item["argument"] in source_queries for item in task["queries"])), t.execution.tasks[0])
        task["queries"].append(q)
        t.trace.record(dict(stage="related_title", title=q["argument"]))
        return q
