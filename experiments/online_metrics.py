"""只在推理完成后按会话计算指标。汇总不包含原话、会话标识和逐条预测。"""
from collections import Counter
from math import ceil
from random import Random

from harness.planning import POLICIES
from .csds_eval import MAPPING, ratio


VOCAB = frozenset(topic.value for topic in MAPPING.values())
POLICY_LABELS = VOCAB.intersection(POLICIES)


def scores(gold, predictions):
    pairs = list(zip(gold, predictions, strict=True))
    hits = sum(len(target & found) for target, found in pairs)
    emitted = sum(map(len, predictions))
    multi = [(t, p) for t, p in pairs if len(t) >= 2]
    return dict(topic_recall=ratio(hits, sum(map(len, gold))),
                multi_all_recalled=ratio(sum(t <= p for t, p in multi), len(multi)),
                emitted=emitted, annotated_share=ratio(hits, emitted),
                complete_sessions=sum(bool(t) and t <= p for t, p in pairs))


def paired(gold, left, right):
    """按会话成对重采样，避免把同一对话里的多个主题视为独立观察。"""
    rows = [(len(t), len(t & b) - len(t & a))
            for t, a, b in zip(gold, left, right, strict=True) if t]
    gained = sum(len((b - a) & t) for t, a, b in zip(gold, left, right, strict=True))
    lost = sum(len((a - b) & t) for t, a, b in zip(gold, left, right, strict=True))
    if not rows:
        return None
    rng = Random(617)
    sample = []
    for _ in range(2000):
        draw = rng.choices(rows, k=len(rows))
        sample.append(sum(d for _, d in draw) / sum(n for n, _ in draw))
    sample.sort()
    return dict(gained=gained, lost=lost, recall_delta=round((gained-lost)/sum(n for n, _ in rows), 6),
                bootstrap_95=[round(sample[49], 6), round(sample[1949], 6)])


def metering(meters):
    totals = {name: sum(row[name] for row in meters)
              for name in ("requests", "measured", "input_tokens", "output_tokens", "tokens")}
    durations = sorted(row["request_ms"] for row in meters if row["requests"])
    totals.update(windows_with_calls=len(durations),
                  p95_request_ms_per_active_window=durations[ceil(.95*len(durations))-1] if durations else None)
    return totals


def summarize(targets, results):
    rows = [row for session in results for row in session]
    predicted = {arm: [set().union(*(r[arm] for r in session)) & VOCAB for session in results]
                 for arm in ("offline", "model", "harness")}
    policy_gold = [t & POLICY_LABELS for t in targets]
    supported = {arm: [set().union(*(r[arm]["supported"] for r in session)) & POLICY_LABELS
                       for session in results] for arm in ("ordered", "autonomous")}
    execution = {}
    for arm, values in supported.items():
        execution[arm] = dict(**scores(policy_gold, values),
                              searches=sum(r[arm]["searches"] for r in rows),
                              degraded=sum(r[arm]["degraded"] for r in rows),
                              extra_model=metering([r[arm]["meter"] for r in rows]))
    detail = {}
    for topic in sorted(VOCAB):
        item = {"targets": sum(topic in t for t in targets)}
        for arm, values in predicted.items():
            item[arm] = dict(hits=sum(topic in t & p for t, p in zip(targets, values, strict=True)),
                             emitted=sum(topic in p for p in values))
        detail[topic] = item
    # 单独检查无降级子集。主指标始终保留全部失败，子集不能替代主指标。
    healthy = [i for i, session in enumerate(results) if session and not any(
        r["autonomous"]["degraded"] or r["ordered"]["degraded"] for r in session)]
    healthy_gold = [targets[i] for i in healthy]
    sensitivity = {arm: scores(healthy_gold, [values[i] for i in healthy])
                   for arm, values in predicted.items()}
    return dict(windows=len(rows), empty_sessions=sum(not session for session in results),
                routing={arm: scores(targets, values) for arm, values in predicted.items()},
                healthy_only=dict(sessions=len(healthy), routing=sensitivity),
                paired=dict(model_minus_offline=paired(targets, predicted["offline"], predicted["model"]),
                            harness_minus_model=paired(targets, predicted["model"], predicted["harness"]),
                            autonomous_minus_ordered=paired(policy_gold, supported["ordered"],
                                                            supported["autonomous"])),
                classification=metering([r["meter"] for r in rows]),
                errors=dict(Counter(r["error"] for r in rows if r["error"])),
                degraded_windows=sum(r["autonomous"]["degraded"] or r["ordered"]["degraded"] for r in rows),
                policy_labels=sorted(POLICY_LABELS), policy_sessions=sum(bool(t) for t in policy_gold),
                evidence=execution, by_topic=detail)
