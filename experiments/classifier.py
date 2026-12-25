"""离线分类器拒识实验。"""
from .csds_classifier import MAPPING
from harness.topics import Topic

# 只允许有明确只读工具或知识库来源的主题。未映射的第一名也必须拒识。
ALLOWED = {Topic.LOGISTICS, Topic.DELIVERY, Topic.REFUND_TIME, Topic.REISSUE,
           Topic.REFUSE, Topic.INVOICE, Topic.MISSING, Topic.RETURN_COST, Topic.SHIPPING}
MIN_SCORE, MIN_MARGIN = .18, .04


def suggest(model, text):
    ranking = model.ranked([text])
    if not ranking:
        return None, {"status": "no_features"}
    first, score = ranking[0]
    margin = score - (ranking[1][1] if len(ranking) > 1 else 0)
    topic = MAPPING.get(first)
    info = dict(score=round(score, 4), margin=round(margin, 4))
    if topic not in ALLOWED:
        return None, dict(info, status="unsupported")
    if score < MIN_SCORE or margin < MIN_MARGIN:
        return None, dict(info, status="uncertain")
    return topic.value, dict(info, status="accepted", topic=topic.value)
