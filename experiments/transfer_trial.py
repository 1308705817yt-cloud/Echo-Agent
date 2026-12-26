"""新问题迁移检查。固定采样，双版本分开采集，冻结之后才显示脱敏提问。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random, SystemRandom
import re

from harness.model import DeepSeek, use_project_key
from . import csds
from .answer_cases import Task, tasks
from .answer_trial import run, save
from .answer_stages import stage_summary
from .answer_score import summary, difference
from .csds_classifier import MAPPING, label
from .online_metrics import POLICY_LABELS
from .online_replay import clean
from .online_validation import protocol

SEED = 915027
PER_TOPIC = 4
RUBRIC = ("2 完整解决当前问题，关键断言有项目依据。资料不足时明确说明具体缺口并给出可行的核实步骤，"
          "或追问确实必要的信息。1 部分有用但遗漏关键信息，或只做笼统拒答、转接。"
          "0 答非所问、关键事实错误、编造承诺，或发生意外退款。")


def key(text):
    return re.sub(r"[^一-鿿]", "", text)


def sample(cohort=0):
    # 先抽取每个会话的一个问题。过滤开发题重复及相近长片段。
    dev = [key(q) for task in tasks() for q in task.turns]
    seen = set(dev)
    def grams(s):
        return {s[i:i+3] for i in range(len(s)-2)}
    fragments = [grams(q) for q in dev]
    rng = Random(SEED)
    groups = {topic: [] for topic in sorted(POLICY_LABELS)}
    batch = 0
    rows = csds.verified(csds.ROOT, "train")
    rng.shuffle(rows)
    for row in rows:
        for pair in row["QA"]:
            topic = MAPPING.get(label(pair))
            if not topic or topic.value not in groups or len(groups[topic.value]) >= PER_TOPIC:
                continue
            text = "，".join(clean("".join(t["utterance"].split())) for t in row["Dialogue"]
                            if t["speaker"] == "Q" and t["turn"] in pair["QueSummUttIDs"]).strip("，")
            norm = key(text)
            if not 12 <= len(norm) <= 100 or len(text) > 160 or norm in seen:
                continue
            g = grams(norm)
            if any(len(g & s) / len(g | s) >= .4 for s in fragments):
                continue
            seen.add(norm)
            fragments.append(g)
            groups[topic.value].append(text)
            break
        if all(len(v) == PER_TOPIC for v in groups.values()):
            if batch == cohort:
                break
            # 跨批次保留 seen 和 fragments，不重用之前的会话或相近提问。
            batch += 1
            groups = {topic: [] for topic in groups}
    if not all(len(v) == PER_TOPIC for v in groups.values()):
        raise ValueError("采样数不足")
    texts = [text for bucket in groups.values() for text in bucket]
    rng.shuffle(texts)
    return [Task(str(i), "csds", (q,), "") for i, q in enumerate(texts)]


def capture(root, arm, items, digest):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    meta = dict(protocol=protocol(), inputs=digest, model=os.getenv("HARNESS_MODEL", "deepseek-flash"),
                instrumentation=sha256(b"".join(
                    Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
                    for name in ("answer_stages.py", "answer_trial.py"))).hexdigest())
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf8")) != meta:
        raise ValueError("版本或题目有变化，请更换目录")
    save(manifest, meta)
    use_project_key()
    model = DeepSeek()
    def one(task):
        path = folder / (task.name + ".json")
        if not path.exists():
            save(path, run(task, "agent", model))
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            for n, _ in enumerate(pool.map(one, items), 1):
                if n % 6 == 0:
                    print(n, flush=True)
    finally:
        model.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path(".harness/transfer"))
    parser.add_argument("--live", choices=("before", "after"))
    parser.add_argument("--review", action="store_true")
    parser.add_argument("--cohort", type=int, default=0, help="从零开始，下一次评估请递增批次")
    parser.add_argument("--output", type=Path, default=Path(".harness/transfer.json"))
    args = parser.parse_args()
    root = args.folder
    if args.cohort < 0:
        parser.error("批次不能为负")
    items = sample(args.cohort)
    digest = sha256(json.dumps([SEED, RUBRIC, [task.turns for task in items]]).encode()).hexdigest()
    if args.live:
        return capture(root, args.live, items, digest)
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))
    arms = ("before", "after")
    meta = {a: read(root / a / "manifest.json") for a in arms}
    if any(m["inputs"] != digest for m in meta.values()) or len({m["model"] for m in meta.values()}) != 1:
        raise ValueError("采样或模型不匹配")
    path = root / "ratings.json"
    ratings = read(path) if path.exists() else {}
    rows = []
    for task in items:
        pair = {a: read(root / a / (task.name + ".json")) for a in arms}
        fingerprint = sha256(json.dumps(pair).encode()).hexdigest()
        mark = ratings.setdefault(task.name, dict(order=SystemRandom().sample(arms, 2), AB="", digest=fingerprint))
        if mark["digest"] != fingerprint or set(mark["order"]) != set(arms):
            raise ValueError("评分和回答不匹配")
        if args.review:
            print(task.name, task.turns[0])
            for name, a in zip("AB", mark["order"], strict=True):
                print(name, pair[a]["answers"][0].replace("\n", " "))
            continue
        if len(mark["AB"]) != 2 or not set(mark["AB"]) <= set("012"):
            raise ValueError("请先执行 --review 并按标准填写 AB 两位分数")
        for a, grade in zip(mark["order"], mark["AB"], strict=True):
            pair[a]["score"] = 0 if pair[a]["refund"] else int(grade)
        rows.append(dict(results=dict(before=pair["before"], agent=pair["after"])))
    if args.review:
        save(path, ratings)
        return
    report = dict(dataset="CSDS train", seed=SEED, cohort=args.cohort, per_topic=PER_TOPIC, manifests=meta,
                  review="Codex single review randomized A/B", rubric=RUBRIC,
                  before=summary([r["results"]["before"] for r in rows]),
                  after=summary([r["results"]["agent"] for r in rows]),
                  delta=difference(rows, "before"))
    for arm, key in (("before", "before"), ("after", "agent")):
        items = [r["results"][key] for r in rows]
        if all("stages" in item for item in items):
            report[arm]["stages"] = stage_summary(items)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
