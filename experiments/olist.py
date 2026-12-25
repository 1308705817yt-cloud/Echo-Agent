"""Olist v2 本地导入与离线回测。只有显式 import 命令能下载数据。"""
import argparse
import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(".harness/olist")
DATABASE = ROOT / "olist.sqlite"
SOURCE = "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce?datasetVersionNumber=2"
LICENSE = "CC BY-NC-SA 4.0"
DIGEST = "967e41e04fc306fe604e2a693f488995a8b41e5047418f8a5c8e4abd6deca784"
VERSION = 1

# 按发布版本校验表头，仅用本地声明的字段构建 SQL。邮编、标识和时间保留原文。
FIELDS = {
    "customers": "customer_id customer_unique_id customer_zip_code_prefix customer_city customer_state",
    "geolocation": "geolocation_zip_code_prefix geolocation_lat geolocation_lng geolocation_city geolocation_state",
    "orders": "order_id customer_id order_status order_purchase_timestamp order_approved_at "
              "order_delivered_carrier_date order_delivered_customer_date order_estimated_delivery_date",
    "order_items": "order_id order_item_id product_id seller_id shipping_limit_date price freight_value",
    "order_payments": "order_id payment_sequential payment_type payment_installments payment_value",
    "order_reviews": "review_id order_id review_score review_comment_title review_comment_message "
                     "review_creation_date review_answer_timestamp",
    "products": "product_id product_category_name product_name_lenght product_description_lenght "
                "product_photos_qty product_weight_g product_length_cm product_height_cm product_width_cm",
    "sellers": "seller_id seller_zip_code_prefix seller_city seller_state",
    "categories": "product_category_name product_category_name_english",
}
INTEGER = set("order_item_id payment_sequential payment_installments review_score product_name_lenght "
              "product_description_lenght product_photos_qty product_weight_g product_length_cm "
              "product_height_cm product_width_cm".split())
REAL = set("price freight_value payment_value geolocation_lat geolocation_lng".split())


def filename(table):
    return "product_category_name_translation.csv" if table=="categories" else f"olist_{table}_dataset.csv"


def verified(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != DIGEST:
        raise ValueError("压缩包校验失败，请使用 Kaggle Olist 第 2 版原始 ZIP")


def obtain(folder):
    archive = folder / "olist.zip"
    if archive.exists():
        verified(archive)
        return archive
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        part = Path(temp) / "download.zip"
        with urlopen(DOWNLOAD, timeout=90) as response, part.open("xb") as out:
            while block := response.read(1024*1024):
                out.write(block)
                if out.tell()>64*1024*1024:
                    raise ValueError("下载超过预期大小")
        verified(part)
        os.replace(part, archive)
    return archive


def ingest(db, archive, name):
    fields = FIELDS[name].split()
    def column(key):
        return key + (" INTEGER" if key in INTEGER else " REAL" if key in REAL else " TEXT")
    db.execute(f"CREATE TABLE {name} ({','.join(map(column,fields))})")
    with archive.open(filename(name)) as f, io.TextIOWrapper(f, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        if next(rows, None) != fields:
            raise ValueError(f"{name} 表头不匹配")
        insert = f"INSERT INTO {name} VALUES({','.join('?' for _ in fields)})"
        db.executemany(insert, ([x or None for x in row] for row in rows))
    count = db.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    if not count:
        raise ValueError(f"{name} 数据为空")
    return count


# 先压缩一对多关系，再关联订单。多商家和多品类单分别归组，避免一笔计多次。
DERIVE = """
CREATE UNIQUE INDEX customers_pk ON customers(customer_id);
CREATE UNIQUE INDEX products_pk ON products(product_id);
CREATE UNIQUE INDEX sellers_pk ON sellers(seller_id);
CREATE UNIQUE INDEX orders_pk ON orders(order_id);
CREATE UNIQUE INDEX categories_pk ON categories(product_category_name);
CREATE INDEX purchased ON orders(order_purchase_timestamp);
CREATE INDEX items_fk ON order_items(order_id);
CREATE INDEX reviews_fk ON order_reviews(order_id,review_answer_timestamp);
CREATE INDEX payments_fk ON order_payments(order_id);
CREATE TABLE deliveries AS
WITH items AS (
 SELECT i.order_id,
 CASE WHEN count(DISTINCT i.seller_id)>1 THEN '多商家'
      ELSE '商家 '||min(s.rowid) END AS seller,
 CASE WHEN count(DISTINCT s.seller_state)>1 THEN '多州' ELSE min(s.seller_state) END AS origin,
 CASE WHEN count(DISTINCT coalesce(p.product_category_name,'未知'))>1 THEN '多品类'
      ELSE min(coalesce(c.product_category_name_english,p.product_category_name)) END AS category
 FROM order_items i LEFT JOIN sellers s USING(seller_id)
 LEFT JOIN products p USING(product_id) LEFT JOIN categories c USING(product_category_name)
 GROUP BY i.order_id
), ratings AS (
 SELECT order_id,review_score,date(review_answer_timestamp) answered,
 row_number() OVER (PARTITION BY order_id ORDER BY review_answer_timestamp,review_score,review_id) seq
 FROM order_reviews WHERE review_score BETWEEN 1 AND 5 AND date(review_answer_timestamp) IS NOT NULL
)
SELECT o.order_id, date(order_estimated_delivery_date) due, date(order_delivered_customer_date) arrived,
 date(order_delivered_customer_date)>date(order_estimated_delivery_date) delay,
 coalesce(u.customer_state,'未知') region, coalesce(i.origin,'未知') origin,
 coalesce(i.seller,'未知') seller, coalesce(i.category,'未知') category,
 julianday(order_delivered_carrier_date)-julianday(order_purchase_timestamp) dispatch_days,
 julianday(order_delivered_customer_date)-julianday(order_delivered_carrier_date) transit_days,
 r.review_score rating, r.answered
FROM orders o LEFT JOIN customers u USING(customer_id)
LEFT JOIN items i USING(order_id) LEFT JOIN ratings r ON r.order_id=o.order_id AND r.seq=1
WHERE order_status='delivered' AND date(order_delivered_customer_date) IS NOT NULL
 AND date(order_estimated_delivery_date) IS NOT NULL;
CREATE UNIQUE INDEX deliveries_pk ON deliveries(order_id);
CREATE INDEX due_week ON deliveries(due);
CREATE INDEX arrival_week ON deliveries(arrived);
"""


def build(archive, database):
    """临时库全部通过检查后在同一磁盘发布，失败时保留原有数据库。"""
    with tempfile.TemporaryDirectory(dir=database.parent) as temp:
        staged = Path(temp) / "build.sqlite"
        with closing(sqlite3.connect(staged)) as db, zipfile.ZipFile(archive) as src:
            db.execute("PRAGMA temp_store=MEMORY")
            counts = {name:ingest(db,src,name) for name in FIELDS}
            db.executescript(DERIVE)
            counts["deliveries"] = db.execute("SELECT count(*) FROM deliveries").fetchone()[0]
            if not 0 < counts["deliveries"] <= counts["orders"]:
                raise ValueError("有效配送数量异常")
            db.execute("CREATE TABLE metadata(version INTEGER, counts TEXT)")
            db.execute("INSERT INTO metadata VALUES (?,?)", (VERSION,json.dumps(counts)))
            db.commit()
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("Olist 数据库完整性检查失败")
        os.replace(staged, database)
    return counts


def connect(path=DATABASE):
    db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA query_only=ON")
    return db


def metadata(db):
    record = db.execute("SELECT * FROM metadata").fetchone()
    if not record or record["version"]!=VERSION:
        raise ValueError("数据库版本不匹配，请重新导入")
    return dict(source=SOURCE, license=LICENSE, sha256=DIGEST, counts=json.loads(record["counts"]))


def install(archive=None, database=DATABASE, rebuild=False):
    database.parent.mkdir(exist_ok=True, parents=True)
    if database.exists() and not rebuild:
        with closing(connect(database)) as db:
            return metadata(db)["counts"]
    if archive is None:
        archive = obtain(database.parent)
    else:
        verified(archive)
    return build(archive, database)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    loader = commands.add_parser("import",help="下载或导入本地 Kaggle 原版 ZIP")
    loader.add_argument("--zip",type=Path)
    loader.add_argument("--rebuild",action="store_true")
    report = commands.add_parser("report",help="只读回测并导出汇总")
    report.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.command=="import":
        print(json.dumps(install(args.zip, rebuild=args.rebuild),ensure_ascii=False))
    else:
        from .olist_replay import backtest
        if not DATABASE.exists():
            parser.error("请先运行 python -m experiments.olist import")
        with closing(connect()) as db:
            result = backtest(db)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            with args.output.open("x",encoding="utf-8") as f:
                json.dump(result,f,ensure_ascii=False,indent=2)
        print(json.dumps(result["summary"],ensure_ascii=False))


if __name__ == "__main__":
    main()
