"""第二次调用对照原话、任务和证据作答。只能为新的证据缺口追加一批只读查询。"""
from .dialogue import check_access
from .evidence_plan import prepare
from .grounding import index_sentences, packet
from .privacy import redact
from .retrieval import RETAIL_READS, remaining_reads
from .state import Decision
from .task_protocol import ANSWER, ProtocolError, ask, failure, statement_only
from .tasks import add_target, priority_batches


def checked_corrections(items, original, ids):
    edits = []
    for item in items:
        quote = item["quote"].strip()
        need = redact(item["required_answer"]).strip()
        if (item["task_id"] not in ids | {0} or not quote or quote not in original
                or "[已隐藏]" in quote or not need):
            continue
        edits.append(dict(task_id=item["task_id"], quote=quote, required_answer=need))
    return edits


def supplement(t, requests):
    state = t.execution
    # 补查面向本轮证据集合，可能同时覆盖多个任务或补回漏项。
    state.supplement = dict(id=0, queries=[])
    prepare(t, state.supplement, requests, supplement=True)
    groups = priority_batches(t)
    if not any(groups):
        return False
    for group in groups:
        for q in group:
            if q["tool"] not in ("search_policy",*RETAIL_READS):
                add_target(state, state.supplement, q["argument"])
    state.rounds += 1
    return True


def render_answer(t, result, sentences):
    if t.execution.translate_policy:
        # 翻译没有逐字回填的原句。保留原始证据，不因无关的编号影响译文。
        t.trace.record(dict(stage="policy_translation"))
        return result["text"].strip()
    direct = result["action"] == "quote"
    requested = list(dict.fromkeys(ref.strip() for ref in result["quotes"]))
    refs = [ref for ref in requested if ref in sentences]
    omitted = len(requested) - len(refs)
    if (direct and not refs) or (omitted and (direct or not result["text"].strip())):
        raise ProtocolError("invalid_quote")
    if omitted:
        # 引用只是混合答复的补充。只展示确实存在的原句，绝不把无效参数作为正文。
        t.trace.record(dict(stage="quote_omitted", count=omitted))
    lines = [sentences[ref][1] for ref in refs]
    if refs:
        t.trace.record(dict(stage="policy_quote", direct=direct,
                            excerpts=[dict(ref=ref, source=sentences[ref][0], text=sentences[ref][1])
                                      for ref in refs]))
    # 纯摘录没有自由生成的前后缀。混合回答才接上另需核实或计算的部分。
    if not direct and result["text"].strip():
        lines.append(result["text"].strip())
    return "\n".join(lines)


def answer(model, tools, t):
    state = t.execution
    ids = {x["id"] for x in state.tasks}
    can_lookup = not state.rounds and remaining_reads(t) > 0 and state.max_steps - len(state.route) >= 8
    data = packet(tools, t)
    data["可补查"] = can_lookup
    data["允许转人工"] = not t.plan.decline_handoff
    data["已执行"] = [c.tool for c in t.evidence.calls]
    if state.corrections:
        data["上次对照原话的更正"] = state.corrections
    try:
        sentences = {} if state.translate_policy else index_sentences(data)
        result = ask(model, t, "answer", ANSWER, data, sentences=sentences)
        if not check_access(tools, t):
            return Decision("checked", "blocked", {"text": "记录访问权限已变化，请重新查询。"})
        action = result["action"]
        edits = checked_corrections(result["corrections"], data["问题"], ids)
        omitted = len(result["corrections"]) - len(edits)
        covered = result["covered"]
        missing_ids = sorted(ids - set(covered))
        tracked = list(dict.fromkeys(i for i in covered if i in ids))
        extra = len(covered) - len(tracked)
        unused = len(result["queries"]) if action != "lookup" else 0
        # 转人工可能创建工单。仅普通只读答复允许跟踪信息有误。
        if action == "handoff":
            if omitted:
                raise ProtocolError("invalid_correction")
            if missing_ids or extra or unused:
                raise ProtocolError("incomplete_coverage")
        state.corrections.extend(item for item in edits if item not in state.corrections)
        t.trace.record(dict(stage="answer_check", action=action, covered=tracked,
                            corrections=state.corrections.copy()))
        # 请求补查时，尚未完成所有任务是正常情况。未使用的查询绝不交给工具执行。
        if action == "lookup":
            missing_ids = []
        if missing_ids or extra or unused or omitted:
            t.trace.record(dict(stage="answer_notice", unmarked=missing_ids, extra_marks=extra,
                                unused_queries=unused, omitted_corrections=omitted))
        if action == "propose" and state.allow_proposal:
            state.retail_request = result["transaction"]
            return "retail_proposal"
        if action == "lookup" and can_lookup and supplement(t, result["queries"]):
            return "tracker"
        text = render_answer(t, result, sentences)
        # 非严格工具调用可能只交了原句，甚至选了未提供的 quote。
        # 保留核对过的引文，但不能仅凭模型自报 covered 就算完成了应用任务。
        missing = (not statement_only(state) and action != "handoff" and text
                   and (action == "quote" or not result["text"].strip()))
        if missing:
            t.trace.record(dict(stage="missing_conclusion"))
            text += "\n我还没能核实您所问的具体结果。"
        if action == "lookup":
            # 无新证据就停止。保留已有答复并标记仍需核实，不发送第四次请求。
            reason = ("已使用补查" if state.rounds else "查询额度已用完" if not remaining_reads(t)
                      else "剩余步骤不足" if not can_lookup else "无新增可执行查询")
            t.trace.record(dict(stage="supplement_unavailable", allowed=can_lookup,
                                reason=reason, fallback=bool(text)))
            if not text:
                text = "现有资料不足，未能取得更多依据，请补充相关信息。"
            return Decision("checked", "clarify", {"text": text})
        if missing:
            return Decision("checked", "clarify", {"text": text})
        if action == "handoff":
            return handoff(t, text)
        if not text:
            raise ProtocolError("empty_answer")
        return Decision("checked", "resolved" if action in ("quote", "answer") else "clarify", {"text": text})
    except Exception as exc:
        failure(t, "answer", exc)
        t.degrade()
        return Decision("checked", "clarify", {"text": "暂时无法完整核实您的问题，请稍后重试或联系人工客服。"})


def handoff(t, verified):
    state = t.execution
    state.partial = verified
    exhausted = len(t.evidence.calls) >= state.tool_limit or len(state.route) >= state.max_steps
    t.trace.record(dict(stage="escalation", reason="unverified", declined=t.plan.decline_handoff, exhausted=exhausted))
    if t.plan.decline_handoff:
        return Decision("checked", "clarify", {"text": "暂时无法核实其余信息，未办理业务或转人工。"})
    if exhausted:
        return Decision("checked", "failed", {"text": "本轮额度已用尽，未提交工单，请分开咨询或联系人工客服。"})
    if set(state.targets) != {t.business.authorized_order}:
        t.business.authorized_order = ""
    t.business.reason = "部分问题仍需人工核实" if verified else "答复依据不足，需要人工核实"
    return "tickets"
