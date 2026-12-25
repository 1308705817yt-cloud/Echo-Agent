"""CSDS 的两个离线任务。输入仅限提问方文本，预测之后才读取评分标签。"""
from collections import Counter, defaultdict
from math import log, sqrt
import re

from .business import Turn
from .model import DEFAULT_VERSION
from .router import route
from .topics import Topic, topic

# 按标签定义对齐。复合标签如“保修返修及退换货政策”没有唯一对应项。
MAPPING = {
    "配送周期": Topic.DELIVERY, "如何取消订单": Topic.CANCEL,
    "正常退款周期": Topic.REFUND_TIME, "发票退换修改": Topic.REISSUE,
    "拒收": Topic.REFUSE, "物流全程跟踪": Topic.LOGISTICS,
    "是否提供发票": Topic.INVOICE, "少商品与少配件": Topic.MISSING,
    "售后运费": Topic.RETURN_COST, "申请退款": Topic.REFUND,
    "联系客服": Topic.HUMAN, "查看发票": Topic.INVOICE,
    "增票相关": Topic.TAX, "售前运费多少": Topic.SHIPPING,
    "电子发票": Topic.INVOICE, "物流信息不正确": Topic.LOGISTICS,
}


def label(pair):
    return (pair.get("intent") or pair.get("Topic") or "").strip()


def questions(row):
    return ["".join(turn["utterance"].split()) for turn in row["Dialogue"]
            if turn["speaker"] == "Q" and turn["utterance"].strip()]


def agent_topics(texts):
    found = set()
    for text in texts:
        turn = Turn("csds", "offline", text, {}, DEFAULT_VERSION, learn=False)
        turn.intent = route(turn, None)
        found.update(topic(turn).split("+"))
    return found


def features(texts):
    return {word[i:i+2] for text in texts for word in re.findall(r"[\u4e00-\u9fff]+", text)
            for i in range(len(word)-1)}


class Centroids:
    """稀疏二字组 TF-IDF 主题中心。多标签会话为每个已标注主题贡献一次。"""

    def __init__(self, train):
        counts = defaultdict(Counter)
        df = Counter()
        self.size = 0
        for row in train:
            self.size += 1
            terms = features(questions(row))
            df.update(terms)
            for name in sorted(set(map(label, row["QA"])) - {""}):
                counts[name].update(terms)
        idf = {k: 1 + log((self.size+1)/(v+1)) for k, v in df.items() if v >= 2}
        self.index = defaultdict(list)
        self.classes = len(counts)
        for name, hist in counts.items():
            weights = {k: hist[k]*idf[k] for k in sorted(hist) if k in idf}
            norm = sqrt(sum(w*w for w in weights.values()))
            for term, weight in weights.items():
                self.index[term].append((name, weight*idf[term]/norm))

    def predict(self, texts):
        scores = Counter()
        for term in sorted(features(texts)):
            for name, weight in self.index.get(term, ()):
                scores[name] += weight
        return sorted(scores, key=lambda name: (-scores[name], name))[:3]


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
