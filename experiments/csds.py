"""本地 CSDS 导入、开发回放和一次性留出评测。python -m experiments.csds --help"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from urllib.request import urlopen

from . import csds_eval as scoring
from harness.privacy import redact

ROOT = Path(".harness/csds")
DEV = ("train", "val")
# 官方 Google Drive 发布的原始文件，按字节校验，拒绝换名、混入或重新划分。
FILES = {
    "train": (9101, "1-xwmTxDAZXlt3YhPBgQWETzw_yM5Xui2",
              "737f9be2c591b021dbfa1ff177b4ff0e5d8f81f03d3158ab9ea9a2fdaeed8909"),
    "val": (800, "1JLW5iRUjdFz1BUGypyGHAm6vEkMI20sS",
            "2a2a806146b5b6f39aaa280531ca067a02a98bdb4092f63de4f808024d141c61"),
    "test": (800, "1xpHJWJd5kLnq9tKqzqE-928FgYEryka1",
             "7284125cbed0fb5beb7cd4526f3c1fd7b7a14add55862743bbd25d81a8ae86eb"),
}


def raw_path(root, split):
    return root / ("sealed" if split == "test" else "raw") / (split+".json")


def atomic_write(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        tmp.write_bytes(data)
        tmp.replace(path)


def verified(root, split, *, install=False, source=None):
    count, file_id, digest = FILES[split]
    path = raw_path(root, split)
    if source is not None:
        data = (source / path.name).read_bytes()
    elif install and not path.exists():
        url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
        with urlopen(url, timeout=90) as stream:
            data = stream.read(80_000_000)
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{split} 文件 SHA-256 校验失败，请检查官方原文件")
    rows = json.loads(data)
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"{split} 会话数不符")
    if install and (source is not None or not path.exists()):
        atomic_write(path, data)
    return rows


def check_unique(rows, seen):
    for row in rows:
        dialogue = [(t["speaker"], "".join(t["utterance"].split())) for t in row["Dialogue"]]
        for kind, value in (("session", str(row["Session_id"]).strip()), ("dialogue", dialogue)):
            key = sha256(json.dumps([kind, value], ensure_ascii=False).encode()).digest()
            if not value or key in seen:
                raise ValueError("发现空会话或重复会话，终止导入")
            seen.add(key)


def manifest():
    return {k: {"sessions": v[0], "sha256": v[2]} for k, v in FILES.items()}


def ingest(root=ROOT, source=None):
    root = Path(root)
    for folder in ("raw", "sealed"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    seen = set()
    stats = {}
    with tempfile.TemporaryDirectory(dir=root) as directory:
        tmp = Path(directory) / "dev.sqlite"
        with closing(sqlite3.connect(tmp)) as db, db:
            db.execute("""CREATE TABLE cases (
                split TEXT NOT NULL CHECK(split IN ('train','val')),
                seq INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(split,seq))""")
            db.execute("CREATE TABLE metadata (data TEXT NOT NULL)")
            for split in DEV:
                rows = verified(root, split, install=True, source=source)
                check_unique(rows, seen)
                stats[split] = dict(sessions=len(rows), turns=sum(len(r["Dialogue"]) for r in rows),
                                    pairs=sum(len(r["QA"]) for r in rows))
                db.executemany("INSERT INTO cases VALUES (?,?,?)",
                               ((split, i, json.dumps(r, ensure_ascii=False)) for i, r in enumerate(rows, 1)))
                del rows
            # 仅检查文件、数量和重复，不保存测试行、标注或逐会话指纹。
            check_unique(verified(root, "test", install=True, source=source), seen)
            data = {"splits": stats, "files": manifest()}
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(data),))
        tmp.replace(root / "dev.sqlite")
    return data


def connect(root):
    return sqlite3.connect((root / "dev.sqlite").resolve().as_uri()+"?mode=ro", uri=True)


def protocol():
    h = sha256(json.dumps(manifest(), sort_keys=True).encode())
    root = Path(__file__).resolve().parents[1]
    paths = [*root.joinpath("harness").rglob("*.py"), *Path(__file__).parent.glob("csds*.py"),
             Path(__file__).with_name("classifier.py")]
    for path in sorted(paths):
        h.update(path.relative_to(root).as_posix().encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def validation(root):
    path = root / "validation.json"
    if path.is_file():
        report = json.loads(path.read_text(encoding="utf8"))
        if report["split"] == "val" and report["protocol"] == protocol():
            return report
    return None


def status(root=ROOT):
    if not (root / "dev.sqlite").is_file():
        return {"available": False}
    with closing(connect(root)) as db:
        data = json.loads(db.execute("SELECT data FROM metadata").fetchone()[0])
    if data["files"] != manifest():
        return {"available": False}
    sealed = root / "sealed"
    return dict(available=True, splits=data["splits"], validation=validation(root),
                test={"sessions": FILES["test"][0], "present": raw_path(root, "test").is_file(),
                      "locked": (sealed / "final.lock").exists(),
                      "completed": (sealed / "result.json").exists()})


def preview(root, split, number):
    if split not in DEV or not 1 <= number <= FILES[split][0] or not (root / "dev.sqlite").is_file():
        raise LookupError
    with closing(connect(root)) as db:
        item = db.execute("SELECT payload FROM cases WHERE split=? AND seq=?", (split, number)).fetchone()
    if not item:
        raise LookupError
    row = json.loads(item[0])
    found = scoring.workbench_topics(scoring.questions(row))

    def clean(text):
        return redact("".join(text.split()))

    return dict(split=split, number=number, role=clean(row["QRole"]), detected=sorted(found),
                turns=[dict(speaker=t["speaker"], text=clean(t["utterance"]), index=t["turn"])
                       for t in row["Dialogue"]],
                references=[dict(label=clean(scoring.label(p)), question=clean(p["QueSumm"]),
                                 answer=clean(p["AnsSummLong"]),
                                 mapped=scoring.MAPPING.get(scoring.label(p)),
                                 evidence=sorted(set(p["QueSummUttIDs"] + p["AnsSummLongUttIDs"])))
                            for p in row["QA"]])


def run(root=ROOT, *, final=False, confirm=None):
    # 验证和最终评测均从固定哈希的原文件重建，避免本地开发库修改影响评分。
    version = protocol()
    sealed = root / "sealed"
    if final:
        if confirm != version or not validation(root):
            raise ValueError("请先验证当前版本，再明确确认完整协议指纹")
        if (sealed / "final.lock").exists() or (sealed / "result.json").exists():
            raise ValueError("本地独立评测已锁定")
    model = scoring.Centroids(verified(root, "train"))
    split = "test" if final else "val"
    if final:
        # 在首次接触测试文件前独占落锁。中途出错也不自动解锁。
        with (sealed / "final.lock").open("x", encoding="ascii") as f:
            f.write(version)
            f.flush()
            os.fsync(f.fileno())
    rows = verified(root, split)
    report = dict(dataset="CSDS", split=split, protocol=version, files=manifest(),
                  inputs="Q only", workbench="ticket topics, union across question turns",
                  baseline="train-only bigram TF-IDF centroids, top 3 per dialogue",
                  metrics=scoring.evaluate(model, rows))
    report["metrics"]["fallback_classifier"] = scoring.fallback_metrics(model, rows)
    if version != protocol():
        raise ValueError("评测期间代码或数据清单已改变")
    output = json.dumps(report, ensure_ascii=False, indent=2)+"\n"
    if final:
        with (sealed / "result.json").open("x", encoding="utf8") as f:
            f.write(output)
    else:
        atomic_write(root / "validation.json", output.encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    imp = commands.add_parser("import", help="导入官方数据并封存测试集")
    imp.add_argument("--source", type=Path, help="已有 train.json、val.json、test.json 的目录")
    val = commands.add_parser("validate", help="仅在验证集评测")
    val.add_argument("--output", type=Path, help="另存聚合报告到新文件")
    final = commands.add_parser("final", help="冻结后一次性独立评测，执行即落锁")
    final.add_argument("--confirm", required=True, help="当前验证报告的完整 protocol 指纹")
    args = parser.parse_args()
    try:
        if args.cmd == "import":
            result = ingest(source=args.source)
        elif args.cmd == "validate":
            result = run()
            if args.output:
                with args.output.open("x", encoding="utf8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                    f.write("\n")
        else:
            result = run(final=True, confirm=args.confirm)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
