"""小语料可解释混合检索。每个 Markdown 小节为独立来源。"""
import math
import os
import re
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

from .privacy import EXCERPT_LIMIT

# 每个维度代表一个业务概念。无需下载模型，可用其他 embed 函数替换。
CONCEPTS = [
    "退款条件 退货 能退 怎么退 可以退 退钱 退款政策 退费 七天 无理由 全额",
    "退款到账 到账 钱没回来 原路退 退回银行卡 多久退 退款时间 钱什么时候 退钱要几天",
    "颜色 色差 错发 发错 货不对板 换货 款式 尺码 大小不合适",
    "发票 开票 抬头 报销",
    "配送 时效 几天到 发货 多久到 送达 催件 多久能到",
    "运费 包邮 免邮 邮费 邮资 快递费 快递钱 寄费 送货费",
    "地址 收件 改址 收货地",
    "保修 维修 质保 坏了 售后维修",
    "耳机 蓝牙 耳麦",
    "续航 播放 充电 用多久 配对 连接 充满",
    "退款",
    "退货运费 退换运费 退货邮费 退货的运费",
    "取消订单 撤销订单 取消购买",
    "修改发票 发票开错 重开发票 重新开发票 发票重开",
    "包装破损 外箱破损 破损 碎了 箱破",
    "缺件 漏发 少发 配件不全",
    "退货寄回 寄回 退货地址 退货寄到",
    "拒收 拒签",
]


# 保留原问题中的商品、票种等限制，只补充可解释的检索词。
EXPANSIONS = [
    (r"(寄回|退回|退货).{0,8}(快递费|邮费|运费)", "退货运费"),
    (r"(抬头|发票).{0,6}(有误|错|改)|重开.{0,3}票", "修改发票 重开发票"),
    (r"(少|缺|漏).{0,6}(配件|零件|附件)", "缺件 补发"),
    (r"(退的钱|退的款|退款).{0,8}(工作日|天能收到)", "退款到账"),
    (r"(不想|不打算|不愿意|不要)(签收|收了|收货)", "拒收"),
]


def expand_query(question):
    for expression, hint in EXPANSIONS:
        if re.search(expression, question):
            question += " " + hint
    return question


def concept_vector(text):
    return [float(any(word in text for word in group.split())) for group in CONCEPTS]


def normalize(text):
    return re.sub(r"[^\w]", "", text.lower())


def tokens(text):
    clean = normalize(text)
    return Counter(clean[i:i+2] for i in range(len(clean)-1))


def terms(text):
    """完整拉丁词、数字和中文相邻双字。同一方向或段落中的重复用词只计一次。"""
    return set(re.findall(r"[a-z0-9]+", text.casefold())) | set(re.findall(r"(?=([一-龥]{2}))", text))


def cosine(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True)) / (math.hypot(*x)*math.hypot(*y) or 1)


class LocalEmbedding:
    """可选本机向量服务，仅向回环地址发送公开知识和脱敏查询。"""
    def __init__(self, name, port, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=f"http://127.0.0.1:{int(port)}/v1", api_key="local",
                            timeout=4, max_retries=0)
        self.name = name
        self.client = client

    def __call__(self, text):
        vector = self.client.embeddings.create(model=self.name, input=text).data[0].embedding
        if not vector or not all(math.isfinite(x) for x in vector):
            raise ValueError("无效向量")
        return vector


# 对产品规格问题要求属性证据。商品相同不能证明文档回答了这个问题。
SPEC = re.compile("保修|质保|维修|防水|降噪|续航|配对|充电|充满|材质|参数|容量|规格|电池|听歌|听音乐|播放")
PRODUCT = re.compile(r"蓝牙耳机|耳机|耳麦")
OTHER_PRODUCT = re.compile(r"iPhone|iPad|手机|平板|键盘|茶杯|旅行包|鼠标", re.I)
FILLER = re.compile(r"请问|一下|这个|这款|能不能|能否|是否|支持|可以|有没有|怎么|如何|需要|多久|多长时间|几小时|用什么|是什么|[吗呢啊的能有呀么？?，。 ]")
CHARGE_LIMITS = [
    (r"无线充|快充|磁吸", r"无线充|快充|磁吸"),
    (r"充电.{0,6}(多久|几|多长|时间|小时|分钟)|充满(?!电?(?:后|的|可以|能|可用|听|用|播放))|充多久", r"充满|充电耗时|充电时间"),
]
ATTRIBUTES = [
    *CHARGE_LIMITS,
    (r"续航|播放|用多久|听(?:歌|音乐)?.{0,5}(?:多久|多长|几小时)|用多长|用几小时", r"续航|播放"),
    (r"配对|连接|连手机", r"配对|连接"),
    (r"接口|充电线|充电口|充电|充电器", r"接口|充电|USB"),
    (r"保修|质保|维修|坏了", r"保修|质保|维修"),
]


def scoped_query(question, product):
    if PRODUCT.search(question) and not PRODUCT.search(product):
        return None
    return product + " " + question


def evidence(query, doc):
    text = doc.metadata["title"] + " " + doc.page_content
    # 即使另一个属性命中，也不能把同商品的资料当作缺失参数的依据。
    if any(attr not in text for attr in re.findall("防水|降噪|材质|容量", query)):
        return False
    if SPEC.search(query) and not PRODUCT.search(text) and not SPEC.search(text):
        return False
    # 票种、介质属于限定条件。泛化的开票流程不能证明某种发票可开。
    for scope in (r"专票|专用发票", r"普票|普通发票", r"纸质", r"红字|红冲"):
        if re.search(scope, query) and not re.search(scope, text):
            return False
    if re.search("重开|重新开|发票开错", query) and "发票" in query and "重开" not in text:
        return False
    # 商品专属资料不能用于回答另一款商品的参数问题。
    if PRODUCT.search(text) and OTHER_PRODUCT.search(query) and not PRODUCT.search(query):
        return False
    if PRODUCT.search(query):
        if not PRODUCT.search(text):
            # 一般售后政策适用于不同商品。
            return bool(re.search(r"退货|换货|发票|运费|退款|配送|地址|物流|错发|颜色|尺码", query))
        remaining = FILLER.sub("", PRODUCT.sub("", query))
        found = False
        for question_pattern, answer_pattern in ATTRIBUTES:
            if re.search(question_pattern, query):
                if not re.search(answer_pattern, text):
                    return False
                remaining = re.sub(question_pattern, "", remaining)
                found = True
        # 未知属性须有原文证据，避免只因商品名相同就返回无关参数。
        if not found:
            return len(remaining) >= 2 and remaining in text
        if re.search(r"以及|同时|和|还有|并且", remaining):
            return False
    return True


def passages(body):
    """先按完整句子或段落分片。极长单句以省略号标示非完整边界。"""
    current = ""
    for sentence in re.split(r"(?<=[。！？])|(?<=[.!?])(?=\s)|(?=\n)", body):
        if not sentence.strip():
            continue
        if len(current) + len(sentence) > EXCERPT_LIMIT and current:
            yield current.strip()
            current = ""
        while len(sentence) > EXCERPT_LIMIT:
            # 尽量避开词中间，并重叠保留切点附近的上下文。
            cut = sentence.rfind(" ", EXCERPT_LIMIT // 2, EXCERPT_LIMIT - 1)
            if cut < 0:
                cut = EXCERPT_LIMIT - 1
            yield sentence[:cut].strip() + "…"
            sentence = "…" + sentence[cut - 40:]
        current += sentence
    if current.strip():
        yield current.strip()


def source_sections(folder):
    if folder is None:
        from .retail_data import policy_text
        sources = [("τ² 零售政策.md", policy_text())]
    else:
        sources = ((file.name, file.read_text(encoding="utf-8")) for file in sorted(folder.glob("*.md")))
    for filename, text in sources:
        sections = re.split(r"(?m)^# ", text)[1:]
        for section in sections or [""]:
            title, _, body = section.strip().partition("\n")
            yield filename, title.strip(), body.strip()


class Knowledge:
    def __init__(self, folder=None, embed=concept_vector, *, supplements=None):
        self.embed = embed
        self.calibrated = getattr(embed, "calibrated", False)
        self.docs = []
        if folder is None and os.getenv("HARNESS_REPLAY_DIR"):
            folder = Path(os.environ["HARNESS_REPLAY_DIR"])/"knowledge"
        self.folder = folder
        self.sections = tuple(source_sections(folder))
        for filename, title, body in self.sections:
            if not title or not body:
                continue
            if supplements and title in supplements:
                body = body.rstrip() + "\n" + supplements[title]
            for passage in passages(body):
                self.docs.append(Document(page_content=passage,
                    metadata={"source": f"{Path(filename).stem} · {title}", "title": title, "file": filename,
                              "position": len(self.docs)}))
        if not self.docs:
            raise ValueError("知识库为空")
        texts = [d.metadata["title"] + " " + d.page_content for d in self.docs]
        sample = " ".join(texts[:100])
        self.language = ("英文" if len(re.findall(r"[a-zA-Z]", sample)) >
                         2 * len(re.findall(r"[一-龥]", sample)) else "中文")
        self.vectors = [embed(t) for t in texts]
        self.headings = [embed(doc.metadata["title"]) for doc in self.docs]
        self.concepts = [concept_vector(t) for t in texts]
        self.tf = [tokens(t) for t in texts]
        self.phrases = [(normalize(doc.metadata["title"]), normalize(doc.page_content)) for doc in self.docs]
        self.title_words = [terms(doc.metadata["title"]) for doc in self.docs]
        self.body_words = [terms(doc.page_content) for doc in self.docs]
        self.words = [a | b for a, b in zip(self.title_words, self.body_words, strict=True)]
        self.heading_frequency = Counter(w for group in self.title_words for w in group)
        freq = Counter(w for group in self.words for w in group)
        self.word_idf = {w: math.log((len(texts) + 1) / n) for w, n in freq.items()}
        self.avg = sum(c.total() for c in self.tf) / len(texts)
        df = Counter(k for c in self.tf for k in c)
        self.idf = {k: math.log(1+(len(texts)-n+.5)/(n+.5)) for k, n in df.items()}

    def candidates(self, question):
        """在线召回保留三段预算。完整词重排后，检查是否有描述同一主题的跨节条款。"""
        pool = self.search(question, limit=16, candidates=True)
        if len(pool) <= 1:
            return pool
        query = terms(question) & self.word_idf.keys()

        def weight(words):
            return sum(self.word_idf[w] for w in sorted(words))

        mass = weight(query)
        if not mass:
            return pool[:3]

        def relevance(hit):
            i = hit["position"]
            # 基础排名已考虑标题。额外加权需要正文印证，避免长查询被孤立的标题词主导。
            supported = query & self.title_words[i] & self.body_words[i]
            heading = sum(self.word_idf[w] / self.heading_frequency[w] for w in sorted(supported))
            coverage = weight(query & self.body_words[i])
            return hit["score"] + (1.2 * heading + .25 * coverage) / mass

        pool.sort(key=relevance, reverse=True)
        if len(pool) <= 3:
            return pool
        # 最多两条直接命中作为关联线索，按标题中被查询命中的稀有词加权。
        anchors = []
        for hit in pool[:2]:
            i = hit["position"]
            topic = self.title_words[i]
            shared = topic & query
            # 只命中标题中最常见的词时，不足以依此替换直接结果。
            if len(topic) < 2 or not shared:
                continue
            if len(shared) == 1 and self.heading_frequency[next(iter(shared))] > 1:
                continue
            specificity = sum(1 / self.heading_frequency[w] for w in sorted(shared))
            anchors.append((i, specificity, topic))

        # 同一文件中，另一小节可能同时提及命中标题的多个要素。
        # 常见词对分数的贡献较低。保留前两条直接证据，最多替换最后一个位置。
        def link(hit):
            i = hit["position"]
            score = 0
            for seed, strength, topic in anchors:
                origin = self.docs[seed].metadata
                if self.docs[i].metadata["file"] != origin["file"] or hit["source"] == origin["source"]:
                    continue
                overlap = topic & self.body_words[i]
                if len(overlap) < 2 or not overlap & query:
                    continue
                ratio = weight(overlap) / weight(topic)
                if ratio >= .5:
                    score = max(score, strength * ratio / math.sqrt(len(self.body_words[i])))
            return score

        linked = max(pool, key=link)
        if linked not in pool[:3] and link(linked):
            return [*pool[:2], linked]
        return pool[:3]

    def search(self, question, limit=3, *, rerank=True, lexical=False, candidates=False):
        # 只用原始检索词计算覆盖，扩展词不构成独立证据。
        phrase = normalize(question)
        original = tokens(question)
        weights = {k: self.idf.get(k, math.log(1 + len(self.docs))) for k in original}
        mass = sum(weights.values()) or 1
        has_literal = any(k in self.idf for k in original)
        if rerank and not lexical and not candidates:
            question = expand_query(question)
        vec, terms = (None if lexical else self.embed(question)), tokens(question)
        hits = []
        concepts = concept_vector(question)
        for doc, v, heading, counts, tags, (name, body) in zip(
                self.docs, self.vectors, self.headings, self.tf, self.concepts, self.phrases, strict=True):
            norm = 1.5*(.25+.75*counts.total()/max(1, self.avg))
            bm = sum(self.idf[t]*counts[t]*2.5/(counts[t]+norm)
                     for t in terms if t in counts)
            semantic = 0 if lexical else .72*cosine(vec, v) + .28*cosine(vec, heading)
            score = .65*semantic + .35*bm/(bm+3)
            if lexical:
                if bm <= 0:
                    continue
                score = bm
            elif rerank:
                if not candidates and not evidence(question, doc):
                    continue
                # 字面通道独立召回低 IDF 短语，仍需先过商品与适用范围检查。
                exact = len(phrase) >= 2 and (phrase in name or phrase in body)
                coverage = sum(w for k, w in weights.items() if k in counts) / mass
                literal = .35 * bm / (bm + 3) + .35 * coverage ** 2
                if exact:
                    literal += .15 if phrase == name else .05
                if self.calibrated:
                    # BGE 的无关问句也可能有较高余弦值。无领域词支持时要求更强的语义证据。
                    support = cosine(concepts, tags)
                    score = (.55 * semantic + .25 * support + .20 * bm / (bm + 3)
                             if semantic >= (.46 if support else .57) else 0)
                # 标题覆盖率用于区分发票与重开、退货运费与普通运费。
                title = doc.metadata["title"]
                overlap = len(terms.keys() & tokens(title).keys()) / max(1, len(tokens(title)))
                if score:
                    score += .12 * overlap
                # 只有部分词命中的候选降权，保留独立语义通道的同义改写召回。
                if has_literal and coverage < 1 and not exact and not self.calibrated:
                    score *= .45 + .55 * max(coverage, cosine(vec, heading))
                score = max(score, literal)
            # 长查询中稀有的未登录词会压低整句覆盖率。在线另保留多处字面匹配，
            # 仍按混合分数竞争同一组限量位置，固定流程的自动采信条件不变。
            if score >= .27 or (candidates and len(original.keys() & counts.keys()) >= 2):
                hits.append({"source": doc.metadata["source"], "text": doc.page_content,
                             "score": round(score, 4), "bm25": round(bm, 3),
                             "cosine": round(semantic, 3)})
                if candidates:
                    hits[-1]["position"] = doc.metadata["position"]
        return sorted(hits, key=lambda hit: -hit["score"])[:limit]
