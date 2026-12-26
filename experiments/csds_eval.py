"""CSDS 离线评测。输入仅限提问方文本，预测之后才读取评分标签。"""
from collections import Counter, defaultdict

from .csds_classifier import Centroids, MAPPING, label, questions
from harness.binding import bind
from .classifier import suggest
from harness.state import ExecutionState, ModelContext, Trace
from harness.router import route
from harness.topics import classify_topic


def agent_topics(texts):
    found = set()
    for text in texts:
        context = ModelContext.bind(ExecutionState(learn=False), Trace())
        decision = route(bind(text, {}), None, context)
        found.update(classify_topic(decision.intent, decision.topics, decision.focus or text).split("+"))
    return found


def ratio(n, d):
    return {"hits": n, "total": d, "rate": round(n/d, 6) if d else None}


def mapped_topics(labels):
    return {MAPPING[name].value for name in labels if name in MAPPING}


def coverage(predictions, mapped, counts):
    # 仅对可映射会话计数，同时报告候选量，避免用大量猜测换取高召回。
    if not mapped:
        return
    counts["predictions"] += len(predictions.intersection(MAPPING.values()))
    counts["hits"] += len(mapped & predictions)
    if len(mapped) >= 2:
        counts["complete"] += mapped <= predictions


def fallback_metrics(model, rows):
    """逐轮测试 CSDS 拒识策略。只在预测后关联提问证据，未映射标签不判错。"""
    counts = Counter()
    for row in rows:
        predicted = {}
        for turn in row["Dialogue"]:
            if turn["speaker"] != "Q" or not turn["utterance"].strip():
                continue
            text = "".join(turn["utterance"].split())
            topic, _ = suggest(model, text)
            counts["turns"] += 1
            if topic:
                predicted[turn["turn"]] = topic
        expected = defaultdict(set)
        for pair in row["QA"]:
            mapped = MAPPING.get(label(pair))
            if mapped:
                for i in pair["QueSummUttIDs"]:
                    expected[i].add(mapped.value)
        counts["accepted"] += len(predicted)
        for i, topic in predicted.items():
            if i in expected:
                counts["scored"] += 1
                counts["matched"] += topic in expected[i]
    return {"acceptance": ratio(counts["accepted"], counts["turns"]),
            "mapped_evidence_match": ratio(counts["matched"], counts["scored"])}


def evaluate(model, rows):
    n = Counter()
    routed, baseline = Counter(), Counter()
    for row in rows:
        texts = questions(row)
        guesses = model.predict(texts)
        detected = agent_topics(texts)
        labels = list(map(label, row["QA"]))
        gold = set(labels) - {""}
        mapped = mapped_topics(gold)
        n["sessions"] += 1
        n["pairs"] += len(labels)
        n["blank"] += labels.count("")
        n["mapped"] += sum(k in MAPPING for k in labels)
        if gold:
            n["labeled"] += 1
            n["top1"] += bool(guesses and guesses[0] in gold)
            n["top3"] += len(gold.intersection(guesses))
            n["raw_topics"] += len(gold)
        if mapped:
            n["covered"] += 1
            n["targets"] += len(mapped)
            n["multi"] += len(mapped) >= 2
            coverage(detected, mapped, routed)
            coverage(mapped_topics(guesses), mapped, baseline)

    def metrics(counts):
        return {
            "topic_recall": ratio(counts["hits"], n["targets"]),
            "multi_all_recalled": ratio(counts["complete"], n["multi"]),
            "mapped_topics_emitted": counts["predictions"],
        }

    return {
        "sessions": n["sessions"], "pairs": n["pairs"], "blank_pairs": n["blank"],
        "mapped_pairs": n["mapped"], "mapped_sessions": n["covered"],
        "agent_offline": metrics(routed),
        "train_centroids": {
            "sessions": model.size, "classes": model.classes,
            "mapped_top3": metrics(baseline),
            "top1_hit": ratio(n["top1"], n["labeled"]),
            "recall_at_3": ratio(n["top3"], n["raw_topics"]),
        },
    }
