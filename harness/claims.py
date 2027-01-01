"""对照原话、任务和证据作答。补查与复核共用本轮 Token 预算。"""
from . import choice_evidence, order_query, response_review
from .dialogue import check_access
from .evidence_plan import prepare
from .grounding import index_sentences, packet
from .privacy import redact
from .retail_requests import DraftError
from .retrieval import RETAIL_READS, remaining_reads
from .state import Decision
from .task_protocol import (ANSWER, FACT, PolicyReviewError, ProtocolError,
                            ask, failure, statement_only)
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


def can_supplement(t):
    return remaining_reads(t) > 0 and t.execution.max_steps - len(t.execution.route) >= 8


def supplement(t, requests):
    state = t.execution
    # 补查面向本轮证据集合，可能同时覆盖多个任务或补回漏项。
    if not state.supplement:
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


def projected_answer(t, reply):
    """仅对单一、纯只读订单结果使用确定性输出。混合任务仍走证据答复。"""
    state = t.execution
    action = reply["action"]
    scope, result = state.scope, state.selection
    if (action not in ("answer", "clarify") or state.branch != "order"
            or scope["mode"] not in order_query.DIRECT or not result or not state.targets
            or len(state.tasks) != 1 or state.corrections
            or state.tasks[0].get("answer_kind") != FACT
            or state.tasks[0].get("assumptions")):
        return None
    # 不把商品目录、政策、待确认操作或其他工具的答案误当作订单字段。
    if any(q["tool"] not in ("get_order", "get_logistics", "get_status")
           for task in state.lookup_tasks for q in task["queries"]):
        return None
    if any(c.tool not in ("get_order", "get_logistics", "get_status") for c in t.evidence.calls):
        return None
    if any(task.get("dependencies") for task in state.lookup_tasks):
        return None
    # 普通明细的首轮字段选择可能不完整。让回答阶段对照原话和原始记录，
    # 仍由程序处理筛选、排序、汇总以及未能取得的订单。
    needs_review = (reply.get("projection_complete") is False or result["issues"]
                    or scope["fields"] == ["单号"] and reply.get("projection_complete") is not True)
    if (needs_review and reply["text"].strip() and not scope["filters"]
            and scope["sort"] == "无" and not scope["aggregates"]
            and not any(result[key] for key in ("unread", "unavailable", "incomplete"))):
        t.trace.record(dict(stage="response_path", method="order_evidence"))
        return None
    text, incomplete = order_query.render_selection(scope, result)
    # 模型发现了计划外的歧义时，不能用程序结果覆盖澄清请求。
    if not text or (action == "clarify" and not incomplete):
        return None
    t.trace.record(dict(stage="response_path", method="order_projection", incomplete=incomplete))
    return Decision("checked", "clarify" if incomplete else "resolved", {"text": text})


def repair_draft(model, t, data, sentences, error):
    """锁定首次选择。仅允许补齐缺失字段或向用户追问。"""
    t.trace.record(dict(stage="draft_repair", action=error.fixed["action"], fields=error.fields))
    data["可补查"] = False
    try:
        result = ask(model, t, "answer", ANSWER, data, sentences=sentences, repair=error)
    except DraftError:
        raise
    except Exception as exc:
        failure(t, "answer", exc)
        t.degrade()
        raise DraftError("repair_unavailable", error.fields) from exc
    if result["action"] == "propose":
        if any(result["transaction"].get(k) != v for k, v in error.fixed.items()):
            raise DraftError("changed_selection")
    elif result["action"] != "clarify":
        raise DraftError("invalid_repair", error.fields)
    return result


def review_answer(model, tools, t, data, sentences, issue):
    """依据错配时仅用本轮余量复核。复核不能补查、建单或提出交易申请。"""
    if not check_access(tools, t) or not tools.active_session(t.request.owner, t.request.sid):
        raise PolicyReviewError("access_changed")
    t.trace.record(dict(stage="policy_recheck", reason=str(issue)))
    data = {**data, "可补查": False, "允许转人工": False, "上次依据核对": str(issue)}
    prompt = ANSWER + """
上次未提供完整适用依据或所选依据与业务不匹配。对照本轮业务核对表重新作答，填写相符的 rule_checks。
只用本次已取得的资料，删除缺乏直接依据的限制。证据不足时选 clarify 说明待核实内容。"""
    result = ask(model, t, "answer", prompt, data, sentences=sentences)
    if result["action"] not in ("answer", "quote", "clarify"):
        raise PolicyReviewError("invalid_recheck")
    return result


def answer(model, tools, t):
    state = t.execution
    ids = {x["id"] for x in state.tasks}
    can_lookup = can_supplement(t)
    data = packet(tools, t)
    data["可补查"] = can_lookup
    data["允许转人工"] = (tools.store.retail and not t.plan.decline_handoff
                          and len(t.evidence.calls) < state.tool_limit and len(state.route) < state.max_steps)
    data["已执行"] = [c.tool for c in t.evidence.calls]
    if state.corrections:
        data["上次对照原话的更正"] = state.corrections
    try:
        sentences = {} if state.translate_policy else index_sentences(data)
        # 只针对本轮单一已核验业务，当前会话追问仍可沿用先前明确的客户选择。
        spec = (choice_evidence.enum_fields(data) if state.allow_proposal and state.scoped_policy
                and len(state.targets) == 1 else None)
        if spec:
            if not tools.active_session(t.request.owner, t.request.sid):
                return Decision("checked", "blocked", {"text": "会话已失效，请重新核验。"})
            data["客户选项原话核对"] = choice_evidence.extract(model, t, data, spec)
            if not tools.active_session(t.request.owner, t.request.sid) or not check_access(tools, t):
                return Decision("checked", "blocked", {"text": "会话或访问权限已变化，请重新核验。"})
        try:
            result = ask(model, t, "answer", ANSWER, data, sentences=sentences)
        except PolicyReviewError as error:
            can_lookup = False
            result = review_answer(model, tools, t, data, sentences, error)
        except DraftError as error:
            # 只允许修复一次。不得把无效选择、未查明的订单或部分取消改成其他请求。
            if not error.fixed:
                raise
            if not check_access(tools, t) or not tools.active_session(t.request.owner, t.request.sid):
                return Decision("checked", "blocked", {"text": "会话或访问权限已变化，请重新核验。"})
            can_lookup = False
            result = repair_draft(model, t, data, sentences, error)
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
        check = dict(stage="answer_check", action=action, covered=tracked, corrections=state.corrections.copy())
        if "projection_complete" in result:
            check["projection_complete"] = result["projection_complete"]
        t.trace.record(check)
        # 请求补查时，尚未完成所有任务是正常情况。未使用的查询绝不交给工具执行。
        if action == "lookup":
            missing_ids = []
        if missing_ids or extra or unused or omitted:
            t.trace.record(dict(stage="answer_notice", unmarked=missing_ids, extra_marks=extra,
                                unused_queries=unused, omitted_corrections=omitted))
        if action == "propose" and state.allow_proposal:
            if spec:
                choice_evidence.check_selection(data["客户选项原话核对"], result["transaction"])
            state.retail_request = result["transaction"]
            return "retail_proposal"
        if action == "lookup" and can_lookup and supplement(t, result["queries"]):
            return "tracker"
        if action == "lookup" and data.get("本轮业务核对") and not state.allow_proposal:
            # 补查请求的备用文字未经业务依据核对，不能作为已核实的限制发布。
            raise PolicyReviewError("lookup_unavailable")
        if state.allow_proposal and action != "clarify":
            # 非严格客户端可能返回普通答复或不可执行的补查。不能把正文当作预览或回执。
            t.trace.record(dict(stage="proposal_missing", action=action))
            return Decision("checked", "clarify", {"text":
                "本轮未生成确认单，订单未变更。请在「我的订单与办理」中核对办理条件和所需信息。"})
        projected = projected_answer(t, result)
        if projected is not None:
            return projected
        if response_review.required(state, data, result):
            state.review_draft = response_review.draft(result, sentences)
            return "final_review"
        text = render_answer(t, result, sentences)
        # 非严格工具调用可能只交了原句，甚至选了未提供的 quote。
        # 保留核对过的引文，但不能仅凭模型自报 covered 就算完成了应用任务。
        missing = (not statement_only(state) and action != "handoff" and text
                   and (action == "quote" or not result["text"].strip()))
        if missing:
            t.trace.record(dict(stage="missing_conclusion"))
            text += "\n我还没能核实您所问的具体结果。"
        if action == "lookup":
            # 无新证据就停止。保留已有答复并标记仍需核实。
            reason = ("查询额度已用完" if not remaining_reads(t)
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
    except PolicyReviewError as exc:
        t.trace.record(dict(stage="policy_rejected", reason=str(exc)))
        if str(exc) == "access_changed":
            return Decision("checked", "blocked", {"text": "会话或访问权限已变化，请重新核验。"})
        return Decision("checked", "clarify", {"text": "现有资料未能核实这项业务的具体限制，请联系人工客服核对。"})
    except DraftError as exc:
        t.trace.record(dict(stage="draft_rejected", reason=exc.code, fields=exc.fields))
        return Decision("checked", "clarify", {"text": exc.clarification()})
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
