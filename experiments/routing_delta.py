"""两版使用同一批结构化分类。跨版本只评价主题和按序重试找到的政策证据。"""
from collections import Counter

from harness.state import Understanding
from .online_metrics import VOCAB, POLICY_LABELS, scores, paired, metering
from . import online_replay as replay


def evaluate(text, choice, kb):
    if choice is None:
        return dict(topics=[], supported=[], degraded=True, searches=0, intent="error")
    t = replay.turn(text)
    topics = replay.plan(t, replay.Replay(choice))
    read = replay.execute(t, None, kb, ordered=True)
    return dict(topics=topics, intent=t.intent, supported=read["supported"],
                degraded=read["degraded"], searches=read["searches"])


def compare(inputs, targets, rows, kb):
    topics = {key: [] for key in ("model", "before", "after")}
    evidence = {key: [] for key in ("before", "after")}
    degraded, errors, searches = Counter(), Counter(), Counter()
    meters = []
    for texts, session in zip(inputs, rows, strict=True):
        labels = {key: set() for key in topics}
        sources = {key: set() for key in evidence}
        for text, old in zip(texts, session, strict=True):
            meters.append(old["meter"])
            choice = Understanding.model_validate(old["choice"]) if old["choice"] else None
            if choice:
                labels["model"].update(replay.native(choice))
            else:
                errors[old["error"]] += 1
            for key, result in (("before", old["before"]), ("after", evaluate(text, choice, kb))):
                labels[key].update(result["topics"])
                sources[key].update(result["supported"])
                degraded[key] += result["degraded"]
                searches[key] += result["searches"]
        for key in topics:
            topics[key].append(labels[key] & VOCAB)
        for key in evidence:
            evidence[key].append(sources[key] & POLICY_LABELS)
    policies = [gold & POLICY_LABELS for gold in targets]
    detail = {}
    for topic in sorted(VOCAB):
        item = {"targets": sum(topic in g for g in targets)}
        for key, values in topics.items():
            item[key] = dict(hits=sum(topic in t & v for t, v in zip(targets, values, strict=True)),
                             emitted=sum(topic in v for v in values))
        detail[topic] = item
    return dict(dataset="CSDS", split="val", sessions=len(inputs), windows=len(meters),
                classification=metering(meters), errors=dict(errors), degraded=dict(degraded),
                routing={name: scores(targets, pred) for name, pred in topics.items()},
                evidence={name: dict(**scores(policies, pred), searches=searches[name])
                          for name, pred in evidence.items()},
                routing_delta=paired(targets, topics["before"], topics["after"]),
                evidence_delta=paired(policies, evidence["before"], evidence["after"]),
                by_topic=detail)
