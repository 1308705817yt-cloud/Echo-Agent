"""固定版本的 τ²-Bench 零售数据。只读数据文件，不执行上游代码。"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

LOCK = json.loads(Path(__file__).with_name("tau_retail.lock.json").read_text(encoding="utf-8"))
ROOT = Path(".harness/tau-retail") / LOCK["revision"]
RETAIL = Path("data/tau2/domains/retail")
ZH = Path("data/tau2/multilingual/zh")
SUBSET = Path("data/tau2/task_subsets/retail_50.json")


def load(path):
    return json.loads(path.read_bytes())


def verify(root):
    for rel, spec in LOCK["files"].items():
        path = root / rel
        if path.stat().st_size != spec["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"τ² 数据校验失败 {rel}")


def install(source=None, dest=ROOT):
    if dest.exists():
        verify(dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "snapshot"
        for rel, spec in LOCK["files"].items():
            path = stage / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            if source:
                shutil.copyfile(source / rel, path)
            else:
                url = f'https://raw.githubusercontent.com/sierra-research/tau2-bench/{LOCK["revision"]}/{rel}'
                with urlopen(url, timeout=180) as stream:
                    path.write_bytes(stream.read(spec["bytes"] + 1))
        verify(stage)
        validate(stage)
        os.replace(stage, dest)


def database(source, root=ROOT):
    if source == "tau-zh":
        return load(root / ZH / "regional/retail.json")["database"]
    if source == "tau-en":
        return load(root / RETAIL / "db.json")
    raise ValueError("未知的零售库")


def validate(root=ROOT):
    verify(root)
    splits = load(root / RETAIL / "split_tasks.json")
    english = load(root / RETAIL / "tasks.json")
    zh = load(root / ZH / "regional/retail.json")
    meta = load(root / ZH / "retail_metadata_zh.json")
    selected = load(root / SUBSET)["task_ids"]
    ids = {t["id"] for t in english}
    train, test = set(splits["train"]), set(splits["test"])
    if (len(ids) != len(english) or train & test or ids != train | test or ids != set(splits["base"])
            or len(selected) != 50 or not set(selected) <= ids or zh["domain"] != "retail"
            or {m["canonical_task_id"] for m in meta.values()} != set(selected)):
        raise ValueError("任务划分或中英编号映射异常")
    if len(zh["tasks"]) != len(meta) or {t["id"] for t in zh["tasks"]} != set(meta):
        raise ValueError("中文任务不匹配")
    stats = {"revision": LOCK["revision"], "tasks_en": len(ids), "train": len(train),
             "test": len(test), "tasks_zh": len(meta), "zh_test_overlap": len(test & set(selected)),
             "unique_tasks": len(ids)}
    for source in ("tau-en", "tau-zh"):
        db = database(source, root)
        if not all(oid == row["order_id"] and row["user_id"] in db["users"]
                   for oid, row in db["orders"].items()):
            raise ValueError("零售订单归属异常")
        stats[source] = {name: len(db[name]) for name in ("users", "orders", "products")}
    return stats


def _training(source, split, root):
    """只对开发集提供场景。任务判分字段永不作为客服输入。"""
    if split != "train":
        raise ValueError("只允许浏览训练划分")
    train = set(load(root / RETAIL / "split_tasks.json")["train"])
    if source == "tau-zh":
        meta = load(root / ZH / "retail_metadata_zh.json")
        rows = load(root / ZH / "regional/retail.json")["tasks"]
    elif source == "tau-en":
        meta = {}
        rows = load(root / RETAIL / "tasks.json")
    else:
        raise ValueError("未知任务源")
    for row in rows:
        key = row["id"]
        canonical = meta[key]["canonical_task_id"] if meta else key
        if canonical in train:
            yield canonical, row


def tasks(source, split="train", root=ROOT):
    for canonical, row in _training(source, split, root):
        yield {"id": row["id"], "canonical": canonical, "scenario": row["user_scenario"]}


def policy(source, root=ROOT):
    """供现有 Markdown 检索器分段用。标题层级扁平化，保留正文。"""
    if source == "tau-zh":
        text = load(root / ZH / "regional/retail.json")["policies"]["policy"]
    elif source == "tau-en":
        text = (root / RETAIL / "policy.md").read_text(encoding="utf-8")
    else:
        raise ValueError("未知政策来源")
    return re.sub(r"(?m)^#{2,3} ", "# ", text)


def training_links(source, root=ROOT):
    """仅供离线完整性检查。训练任务的引用不能进入客服上下文。"""
    db = database(source, root)
    aliases = {key: f"{n:05d}" for n, key in enumerate(sorted(db["orders"]), 1)}
    for _, row in _training(source, "train", root):
        for action in row["evaluation_criteria"]["actions"] or []:
            if action["name"] == "get_order_details":
                oid = action["arguments"]["order_id"]
                # 训练轨迹包含先提供错误编号再纠正的过程。保留未命中，不补前缀、不猜测。
                yield aliases.get(oid), db["orders"].get(oid, {}).get("status")
