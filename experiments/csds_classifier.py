"""CSDS 训练集分类器，仅供离线基线与拒识实验使用。"""
from collections import Counter, defaultdict
from math import log, sqrt
import re

from harness.topics import Topic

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
        self.idf = idf
        self.index = defaultdict(list)
        self.classes = len(counts)
        for name, hist in counts.items():
            weights = {k: hist[k]*idf[k] for k in sorted(hist) if k in idf}
            norm = sqrt(sum(w*w for w in weights.values()))
            for term, weight in weights.items():
                self.index[term].append((name, weight*idf[term]/norm))

    def ranked(self, texts):
        """余弦相似度用于拒识，分数不代表正确概率。"""
        scores = Counter()
        terms = sorted(features(texts))
        for term in terms:
            for name, weight in self.index.get(term, ()):
                scores[name] += weight
        norm = sqrt(sum(self.idf.get(term, 0)**2 for term in terms))
        return [(name, scores[name]/norm) for name in sorted(scores, key=lambda name: (-scores[name], name))[:3]]

    def predict(self, texts):
        return [name for name, score in self.ranked(texts)]
