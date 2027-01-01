"""任务拆解、分批取证和查询结果计算。"""
from . import order_query, retail_policy
from .dialogue import check_access
from .grounding import lookup_context, premises
from .evidence_plan import candidates, prepare, related_title, requested_orders, resolve
from .privacy import redact
from .retrieval import RETAIL_READS, MAX_BATCH, QueryIndex, authorized_ids, execute_batch, remaining_reads, validated
from .state import Decision, ExecutionPlan
from .task_protocol import FACT, PLAN, PlanError, ask, failure


def request_plan(model, tools, t, data):
    """只修复一次结构错误，保持首次规划的权限边界。"""
    prompt, first_route, first_service, excluded = PLAN, None, None, []
    for attempt in range(2):
        try:
            plan = ask(model, t, "plan", prompt, data)
        except PlanError as error:
            retry = not attempt and error.excluded is not None and check_access(tools, t)
            t.trace.record(dict(stage="plan_validation", field=error.path, reason=error.reason, retry=retry))
            if not retry:
                raise
            first_route, excluded = error.route, error.excluded
            first_service, _ = tools.service_scope(t, first_route, error.no_writes)
            prompt += (f"\n上次计划结构不合法，位置 {error.path}，原因 {error.reason}。"
                       "依据原问题重新生成完整计划，严格遵守字段名、类型和枚举，可省略不适用的可选字段。")
            continue
        service, reason = tools.service_scope(t, plan["route"], plan.get("no_writes"))
        if attempt:
            # 只保留两个计划共同允许的服务，修复不能借换路由或补字段增加权限。
            if service and (plan["route"] != first_route or service != first_service):
                service, reason = None, "repair_restricted"
            plan["excluded_ids"] = list(dict.fromkeys([*excluded, *plan["excluded_ids"]]))
            t.trace.record(dict(stage="plan_repaired", read_only=not service))
        return plan, service, reason


def route(model, tools, t):
    t.plan = ExecutionPlan("faq")
    state = t.execution
    state.scoped_policy = state.retail and retail_policy.available(tools)
    if tools.record_reader is not None:
        state.unavailable_tools.append("get_status")
    if getattr(tools.kb, "available", True) is False:
        state.unavailable_tools.append("search_policy")
    try:
        data = lookup_context(tools, t)
        proposal, service, reason = request_plan(model, tools, t, data)
    except Exception as exc:
        t.degrade()
        failure(t, "router", exc)
        return Decision("generated", "blocked", {"text": "暂时无法识别需求，请稍后重试或联系人工客服。"})
    state.branch = proposal["route"]
    state.allow_proposal = service == "propose"
    t.plan = ExecutionPlan("faq", decline_handoff=service != "handoff")
    state.translate_policy = proposal["translate_policy"]
    t.trace.record(dict(stage="intent_route", branch=state.branch, origin="model",
                        no_writes=proposal.get("no_writes"), allow_proposal=state.allow_proposal,
                        translate_policy=state.translate_policy))
    t.trace.record(dict(stage="service_scope", action=service, reason=reason))
    if state.retail and not service and state.branch in ("operation", "support"):
        # 不可用的办理路径不能让模型生成看似可执行的确认单或工单回执。
        t.trace.record(dict(stage="service_blocked", branch=state.branch))
        text = ("本轮未生成确认单，订单未变更。请在「我的订单与办理」中核对，聊天回复不会执行交易。"
                if state.branch == "operation" else "本轮未创建人工工单。如需人工接手，请重新提出登记请求。")
        return Decision("checked", "clarify", {"text": text})
    scope = proposal["scope"]
    if not order_query.valid(scope) or any(redact(f["value"]) != f["value"] for f in scope["filters"]):
        # 无法执行的投影不能替用户决定回答范围。保留原话和独立校验过的只读查询。
        scope.update(mode="reason", fields=[], filters=[], aggregates=[], sort="无")
        t.trace.record(dict(stage="projection_skipped"))
    scope["limits"] = premises(data["问题"], scope["limits"])
    for key in ("fields","aggregates"):
        scope[key] = list(dict.fromkeys(scope[key]))
    state.scope = scope
    allowed = authorized_ids(t)
    state.excluded_ids = sorted(set(proposal["excluded_ids"]) & allowed)
    allowed.difference_update(state.excluded_ids)
    planned = [oid for spec in proposal["tasks"] for oid in requested_orders(spec["queries"]) if oid in allowed]
    for i, spec in enumerate(proposal["tasks"], 1):
        conditions = premises(data["问题"], spec["assumptions"])
        state.tasks.append(dict(id=i, goal=redact(spec["goal"], limit=120), answer_kind=spec["answer_kind"],
                                required_answer=redact(spec["required_answer"]).strip() or data["问题"],
                                assumptions=conditions, queries=[]))
        if state.allow_proposal and spec.get("customer_choices"):
            # 只是作答线索，不参与构建交易参数或判断授权。补查和断点恢复沿用同一份原文。
            selected = premises(data["问题"], spec["customer_choices"])
            if selected:
                state.tasks[-1]["customer_choices"] = selected
        prepare(t, state.tasks[-1], spec["queries"], needs_status=spec["needs_status"], planned=planned)
    if not state.tasks:
        state.tasks.append(dict(id=1, goal="核对原始诉求", answer_kind=FACT, required_answer=data["问题"],
                                assumptions=[], queries=[]))
    return "task_planner"


def add_target(state, task, oid):
    """初查和补查使用同一字段依赖。只补本次计算需要且尚未安排的工具。"""
    if oid in state.targets:
        return
    state.targets.append(oid)
    if state.scope["mode"] in order_query.DIRECT or order_query.required(state.scope):
        for name in order_query.tools_for(state.scope):
            if name in state.unavailable_tools:
                continue
            read = dict(tool=name, argument=oid)
            if not any(read in other["queries"] for other in state.lookup_tasks):
                task["queries"].append(read)


def planner(t):
    state = t.execution
    ids = candidates(t)
    reads = [q for task in state.tasks for q in task["queries"] if q["tool"] not in ("search_policy",*RETAIL_READS)]
    # 独立对照用户列举的对象，不把规划器漏列的单号报告为不存在。
    if reads or state.branch == "order" or state.scope["mode"] in order_query.DIRECT:
        kinds = {q["tool"] for q in reads}
        default = next(iter(kinds)) if len(kinds) == 1 else "get_order"
        if not reads and order_query.required(state.scope):
            default = next((name for name in order_query.tools_for(state.scope)
                            if name not in state.unavailable_tools), "get_order")
        for oid in ids:
            if any(q["argument"]==oid for q in reads):
                continue
            target = next((x for x in state.tasks if oid in x["goal"]), state.tasks[0])
            target["queries"].append(dict(tool=default, argument=oid))
    for task in state.tasks:
        for q in task["queries"].copy():
            if q["tool"] not in ("search_policy",*RETAIL_READS):
                add_target(state, task, q["argument"])
    t.trace.record(dict(stage="answer_scope", **state.scope))
    for task in state.tasks:
        kinds = {q["tool"] for q in task["queries"]}
        if task.get("dependencies"):
            kinds.add("search_policy")
        task["kinds"] = [label for key,label in (("get_order","订单"),("get_logistics","物流"),
                          ("list_orders","本人订单"),("get_profile","客户资料"),("get_product","商品规格"),("get_status","业务状态"),("search_policy","政策")) if key in kinds] or ["推理"]
    fields = ("id", "goal", "answer_kind", "required_answer", "kinds", "assumptions")
    t.trace.record(dict(stage="task_plan", items=[{k: x[k] for k in fields if k in x} for x in state.tasks]))
    return "tracker"


def priority_batches(t):
    """按对象覆盖、规则、附加字段排序，已覆盖的单号不得挤占下一批首查。"""
    index = QueryIndex(t.evidence.calls)
    resolve(t, index)
    entries = [q for task in t.execution.lookup_tasks for q in task["queries"]]
    pending = validated(entries, t, len(entries), index=index)
    primary, secondary, policies = {}, [], []
    for q in pending:
        oid = q["argument"]
        if q["tool"] in ("search_policy",*RETAIL_READS):
            policies.append(q)
        elif oid in index.attempted:
            secondary.append(q)
        elif oid not in primary:
            primary[oid] = q
        elif q["tool"] == "get_order":
            secondary.append(primary[oid])
            primary[oid] = q
        else:
            secondary.append(q)
    coverage = list(primary.values())
    if any(task.get("dependencies") for task in t.execution.lookup_tasks):
        coverage.extend(q for q in secondary if q["tool"] == "get_order")
        secondary = [q for q in secondary if q["tool"] != "get_order"]
    return coverage, policies, secondary


def tracker(tools, t):
    state = t.execution
    primary, policies, secondary = priority_batches(t)
    remaining = remaining_reads(t)
    phase, group = next(((name, items) for name, items in
                         (("coverage", primary), ("policy", policies), ("detail", secondary)) if items),
                        ("done", []))
    batch = group[:min(MAX_BATCH, remaining)]
    if not batch or state.max_steps - len(state.route) < 7:
        return "evidence"
    queued = len(primary) + len(secondary) + len(policies) - len(batch)
    queued += sum(len(task["dependencies"]) for task in state.lookup_tasks)
    t.trace.record(dict(stage="query_plan", phase="supplement" if state.rounds else "plan",
                        priority=phase, remaining=remaining, queries=batch, ignored=0, queued=queued))
    execute_batch(tools, t, batch)
    # 首查预留一次补查。补查后若仍有额度，也可在最后一次作答前找到关联条款。
    reads_needed, steps_needed = (1, 8) if state.rounds else (2, 13)
    if (not queued and not state.expanded_title
            and remaining_reads(t) >= reads_needed and state.max_steps - len(state.route) >= steps_needed):
        if related_title(t):
            state.expanded_title = True
            queued = 1
    return "tracker" if queued and remaining_reads(t) else "evidence"


def collect(t):
    state = t.execution
    index = QueryIndex(t.evidence.calls)
    resolve(t, index)
    for task in state.lookup_tasks:
        results, missing = {}, []
        unexecuted = len(task["dependencies"])
        for q in task["queries"]:
            tool, arg = q["tool"], q["argument"]
            call = index.get(tool, arg, q.get("business"))
            if call is not None:
                label = call.error or ("已返回" if call.value else "无结果")
            elif tool != "search_policy" and arg in index.denied:
                label = "拒绝访问"
            else:
                label = "尚未执行"
                if tool in ("search_policy",*RETAIL_READS):
                    unexecuted += 1
                else:
                    missing.append(q)
            key = tool + " " + label
            results[key] = results.get(key, 0) + 1
        if task["dependencies"]:
            results["待关联商品资料"] = len(task["dependencies"])
        task["results"] = results
        # 已有其他渠道的查询记录时，未执行的只是一个字段来源，不能把整单标为未查。
        task["unread"] = list(dict.fromkeys(q["argument"] for q in missing
                                           if q["argument"] not in index.attempted))
        task["deferred"] = [q for q in missing if q["argument"] in index.attempted]
        if unexecuted:
            reason = "查询额度已用完" if not remaining_reads(t) else "剩余步骤不足"
            t.trace.record(dict(stage="query_feedback", task=task["id"], reasons={reason:unexecuted}))
        if task["deferred"]:
            t.trace.record(dict(stage="deferred_fields", task=task["id"], fields=task["deferred"]))
    facts = index.evidence()
    t.evidence.sources = list(dict.fromkeys(d["来源"] for d in facts["店铺资料"]))
    t.trace.record(dict(stage="aggregate", documents=len(facts["店铺资料"]),records=len(facts["业务记录"]),
                        sources=t.evidence.sources))
    return "rules"


def rules(t):
    """根据本轮获准字段执行筛选和计算。交易资格由零售试算单独检查。"""
    state = t.execution
    state.selection.clear()
    if state.scope["mode"] in order_query.DIRECT or (state.targets and order_query.required(state.scope)):
        state.selection = order_query.execute(t)
        t.trace.record(dict(stage="order_result", matched=len(state.selection["matched"]),
                            excluded=len(state.selection["excluded"]), unavailable=len(state.selection["unavailable"]),
                            incomplete=len(state.selection["incomplete"]), unread=len(state.selection["unread"]),
                            totals=state.selection["totals"], issues=state.selection["issues"]))
    return "validate"
