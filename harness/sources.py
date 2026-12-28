"""本地只读数据源。映射只接受字段路径，不执行配置提供的表达式或 SQL。"""
from contextlib import closing
import csv
from datetime import date
from decimal import Decimal
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from .common import AccessDenied, Blocked, FieldMissing
from .knowledge import Knowledge


def field(row, path):
    if isinstance(row, dict) and path in row:
        return row[path]
    for part in path.split("."):
        if not isinstance(row, dict) or part not in row:
            raise ValueError(f"缺少映射字段 {path}")
        row = row[part]
    return row


def rows(path, spec):
    suffix = path.suffix.lower()
    if suffix in (".sqlite", ".sqlite3", ".db"):
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            table = spec["table"]
            if not db.execute("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (table,)).fetchone():
                raise ValueError("未找到数据表")
            db.row_factory = sqlite3.Row
            quoted = table.replace('"', '""')
            for r in db.execute(f'SELECT * FROM "{quoted}"'):
                yield dict(r)
        return
    with path.open(encoding="utf-8-sig", newline="") as fp:
        if suffix in (".csv", ".tsv"):
            reader = csv.DictReader(fp, delimiter="\t" if suffix == ".tsv" else ",", strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("表头缺失或重复")
            yield from reader
        elif suffix == ".jsonl":
            for line in fp:
                if line.strip():
                    yield json.loads(line)
        elif suffix == ".json":
            data = json.load(fp)
            if "rows" in spec:
                data = field(data, spec["rows"])
            if not isinstance(data, list):
                raise ValueError("JSON 需要数组，可用 rows 指定数组字段")
            yield from data
        elif suffix in (".md", ".txt"):
            text = fp.read().strip()
            for part in re.split(r"(?m)^#{1,6} +", text) if suffix == ".md" else [text]:
                if not part.strip():
                    continue
                title, _, body = part.partition("\n")
                if suffix == ".txt" or not body.strip():
                    title, body = path.stem, part
                yield {"title": title.strip(), "text": body.strip()}
        else:
            raise ValueError(f"不支持的数据格式 {suffix}")


def identifier(value):
    if type(value) not in (int, str) or not str(value).strip():
        raise ValueError("记录标识或客户标识为空或类型错误")
    return str(value)


def project(row, mapping):
    result = {}
    for label, key in mapping.items():
        value = field(row, key)
        if type(value) not in (int, float, str, bool, type(None)):
            raise ValueError("映射应指向单个值，请指定更精确的字段路径")
        result[label] = value
    return result


class MappedSource:
    """按本地操作者预先指定的客户与日期选择数据，模型不能改查其他客户。"""
    source = "mapped"

    def __init__(self, manifest, *, owner=None, as_of=None):
        spec = json.loads(manifest.read_text(encoding="utf-8-sig"))
        self.kind = spec["kind"]
        if self.kind not in ("orders", "records", "documents"):
            raise ValueError("未知数据类型")
        private = "owner" in spec
        if private and (owner is None or spec.get("public") is True):
            raise ValueError("私有数据必须绑定客户，且不可标为公开")
        if not private and (self.kind == "orders" or spec.get("public") is not True):
            raise ValueError("需要客户字段，公开资料需明确 public=true")
        if any(k in spec for k in ("valid_from", "valid_until")) and as_of is None:
            raise ValueError("版本化资料必须指定 --as-of")
        self.orders, self.documents = {}, []
        self.aliases = {}
        path = manifest.parent / spec["file"]
        for row in rows(path, spec):
            if private and identifier(field(row, spec["owner"])) != identifier(owner):
                continue
            if not self.active(row, spec, as_of):
                continue
            if self.kind == "orders":
                self.add_order(row, spec)
            elif self.kind == "records":
                title = identifier(field(row, spec["title"]))
                values = project(row, spec["fields"])
                self.documents.append((title, "\n".join(f"{k}：{v}" for k, v in values.items() if v is not None)))
            else:
                title = identifier(field(row, spec.get("title", "title")))
                body = field(row, spec.get("text", "text"))
                if not isinstance(body, str):
                    raise ValueError("正文必须是文本")
                self.documents.append((title, body))
        if not (self.orders or self.documents):
            raise ValueError("没有符合客户与日期条件的记录")

    @staticmethod
    def active(row, spec, as_of):
        if as_of is None:
            return True
        start = field(row, spec["valid_from"]) if "valid_from" in spec else None
        end = field(row, spec["valid_until"]) if "valid_until" in spec else None
        return (not start or date.fromisoformat(start) <= as_of) and (not end or as_of < date.fromisoformat(end))

    def add_order(self, row, spec):
        key = identifier(field(row, spec["id"]))
        if key in self.aliases or len(self.orders) >= 99999:
            raise ValueError("该客户存在重复订单号或订单数超出五位别名容量")
        alias = f"{len(self.orders)+1:05d}"
        order = project(row, spec["fields"])
        if "amount" in spec:
            money = spec["amount"]
            unit = money["currency"]
            if not re.fullmatch("[A-Z]{3}", unit) or money["scale"] not in (1, 100, 1000):
                raise ValueError("请明确币种与金额倍率")
            value = Decimal(str(field(row, money["field"]))) / money["scale"]
            if not value.is_finite():
                raise ValueError("无效金额")
            order.update({"支付总额": format(value, "f"), "币种": unit})
        self.aliases[key] = alias
        self.orders[alias] = order, project(row, spec.get("shipping", {}))

    def visible_ids(self, owner):
        return set(self.orders) if owner == "alice" else set()

    def __call__(self, owner, name, alias):
        if owner != "alice" or alias not in self.orders:
            raise AccessDenied("记录不可访问")
        if name not in ("get_order", "get_logistics"):
            raise Blocked("未授权查询")
        row = self.orders[alias][int(name == "get_logistics")]
        if not row:
            raise FieldMissing("字段缺失")
        return row.copy()

    def knowledge(self):
        if not self.documents:
            raise ValueError("当前数据源没有文档")
        with TemporaryDirectory() as tmp:
            with (Path(tmp) / "资料.md").open("w", encoding="utf-8") as fp:
                for title, text in self.documents:
                    if not text.strip():
                        raise ValueError("正文为空")
                    title = " ".join(title.split())
                    fp.write(f"# {title}\n" + re.sub(r"(?m)^# ", "＃ ", text) + "\n\n")
            return Knowledge(folder=Path(tmp))
