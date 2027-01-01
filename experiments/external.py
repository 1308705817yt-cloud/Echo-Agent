"""外部零售订单查证实验。默认离线，使用独立的评测客户、数据和日志。"""
import argparse
from contextlib import closing
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

from harness.common import Blocked, dump
from harness.knowledge import Knowledge
from harness.model import DeepSeek, use_project_key
from harness.privacy import redact
from harness.service import Service
from harness.sources import MappedSource
from harness.state import Decision
from harness.store import Store
from . import external_orders as orders, olist, tau_retail as tau
from harness.runtime import usage
from time import perf_counter

LOGS = Path(".harness/external-logs")


class EmptyKnowledge:
    """Olist 公开订单表没有随附客服政策。"""
    available = False

    def candidates(self, query):
        return []


class ResearchService(Service):
    """只允许模型的只读咨询路径，不执行模拟退款、审批或建单。"""
    def router(self, t):
        node = super().router(t)
        if t.execution.branch == "operation":
            t.execution.branch = ""
            return Decision("checked", "blocked", {"text": "外部订单库只提供查询，无法办理业务。"})
        return node

    def tickets(self, t):
        return Decision("checked", "blocked", {"text": "资料不足，本次评测不创建工单。"})


def run(service, question):
    start = perf_counter()
    result = service.chat("alice", "external", question)
    events = result["inference"]
    answer = result["answer"]
    elapsed = perf_counter() - start
    failed = result["degraded"] or result["outcome"] in ("failed", "blocked")
    plans = [e for e in events if e["stage"] == "query_plan"]
    final = next((e for e in reversed(events) if e["stage"] == "aggregate"), {})
    trace = service.store.trace(result["id"])["trace"]
    diagnostics = dict(
        route=result["route"], outcome=result["outcome"],
        queries=[q for p in plans for q in p["queries"]], ignored=sum(p["ignored"] for p in plans),
        quality=[e for e in events if e["stage"] in ("program_check", "answer_check")],
        sources=final.get("sources", []),
        records=[f'{c["tool"]}:{c["arguments"]["order_id"]}' for c in trace
                 if c["tool"] in ("get_order", "get_logistics", "get_status") and not c.get("error")],
        errors=[c["tool"] for c in trace if c.get("error")],
        stops=[e["reason"] for e in events if e["stage"] == "stop"],
    )
    return dict(answer=answer, failed=failed, usage=usage(events),
                seconds=round(elapsed, 3), **diagnostics)


def consult(reader, question, model):
    with TemporaryDirectory() as folder, closing((store := Store(":memory:", empty=True)).db):
        if reader.source == "mapped":
            kb = reader.knowledge() if reader.documents else EmptyKnowledge()
        elif reader.source == "olist":
            kb = EmptyKnowledge()
        else:
            tau.verify(tau.ROOT)
            (Path(folder) / "Retail.md").write_text(tau.policy(reader.source), encoding="utf-8")
            kb = Knowledge(folder=Path(folder))
        service = ResearchService(store, model, kb=kb, learn=False)
        if not service.routed:
            raise ValueError("需要任务规划模型")
        service.tools.record_reader = reader
        # 外部记录没有本店的币种、退款规则与签收时钟。
        result = run(service, question)
        if store.refunds() or store.tickets():
            raise RuntimeError("只读评测中发现写入")
        return result


def check():
    stats = tau.validate()
    with closing(olist.connect()) as db:
        counts = olist.metadata(db)["counts"]
    sources = orders.verify()
    for source, count in sources.items():
        expected = counts["orders"] if source == "olist" else stats[source]["orders"]
        if expected != count:
            raise ValueError("索引记录数不一致")
        for oid in ("00001", f"{count:05d}"):
            reader = orders.Reader(source, oid)
            reader("alice", "get_order", oid)
            reader("alice", "get_logistics", oid)
            with closing(orders.connect()) as db:
                other = db.execute("SELECT alias FROM records WHERE source=? AND subject!=? LIMIT 1",
                                   (source, reader.subject)).fetchone()[0]
            try:
                reader("alice", "get_order", other)
            except Blocked:
                continue
            raise AssertionError("错误地读到了其他客户订单")
    links = {}
    for source in ("tau-en", "tau-zh"):
        matched = absent = 0
        for alias, expected in tau.training_links(source):
            if alias is None:
                absent += 1
                continue
            reader = orders.Reader(source, alias)
            if reader("alice", "get_order", alias)["状态"] != expected:
                raise ValueError("任务对应的订单状态不匹配")
            matched += 1
        links[source] = dict(matched=matched, absent=absent)
    return {"orders": sources, "tau": stats, "olist": counts, "cross_customer": "blocked",
            "training_order_references": links}


def install(tau_dir=None, olist_zip=None):
    """工作台初始化与外部数据命令共享导入、版本校验和索引检查。"""
    tau.install(tau_dir)
    olist.install(olist_zip)
    orders.build()
    return check()


def execute(args):
    if args.command == "import":
        return install(args.tau_dir, args.olist_zip)
    if args.command == "check":
        return check()
    if args.command == "tasks":
        tau.verify(tau.ROOT)
        tasks = list(tau.tasks(args.source))
        if args.task:
            item = next((r for r in tasks if r["id"] == args.task), None)
            if item is None:
                raise ValueError("该编号不在训练划分中")
            return item
        return {"source": args.source, "split": "train", "ids": [r["id"] for r in tasks]}
    if args.command == "mapped":
        reader = MappedSource(args.config, owner=args.owner, as_of=args.as_of)
        if args.knowledge:
            if reader.kind != "orders":
                raise ValueError("只有订单库可另挂资料库")
            docs = MappedSource(args.knowledge, owner=args.owner, as_of=args.as_of)
            if not docs.documents:
                raise ValueError("附加资料必须是文档或记录")
            reader.documents = docs.documents
        if not args.live:
            if not reader.orders:
                return {"documents": len(reader.documents), "hits": reader.knowledge().candidates(args.question)}
            result = {"records": len(reader.orders), "alias": args.order,
                      "order": reader("alice", "get_order", args.order)}
            if reader.documents:
                result["hits"] = reader.knowledge().candidates(args.question)
            return result
    else:
        reader = orders.Reader(args.source, args.order)
    if not args.live:
        return {"aliases": reader.aliases(), "order": reader("alice", "get_order", args.order),
                "shipping": reader("alice", "get_logistics", args.order)}
    use_project_key()
    model = DeepSeek()
    with closing(model.client):
        return consult(reader, args.question, model)


def logged(args, folder=LOGS):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / f"{time_ns()}-{args.command}.jsonl"
    with path.open("x", encoding="utf-8") as out:
        event = dict(command=args.command, created_ns=time_ns(), data_version=orders.VERSION)
        for key in ("source", "order", "live"):
            if hasattr(args, key):
                event[key] = getattr(args, key)
        if args.command != "mapped" and getattr(args, "question", None):
            event["question"] = redact(args.question)
        print(dump(event), file=out, flush=True)
        try:
            result = execute(args)
        except Exception as exc:
            print(dump({"error": type(exc).__name__}), file=out, flush=True)
            raise
        # 自带数据可能含个人字段。默认保留运行轨迹和统计，不把正文写进日志。
        logged_result = {k: v for k, v in result.items() if k != "scenario"}
        if args.command == "mapped":
            allowed = {"documents", "alias", "route", "outcome", "usage", "seconds", "failed", "quality"}
            logged_result = {k: v for k, v in result.items() if k in allowed}
            if isinstance(result.get("records"), int):
                logged_result["records"] = result["records"]
            if "hits" in result:
                logged_result["hits"] = len(result["hits"])
        print(dump({"result": logged_result}), file=out, flush=True)
    print(path)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    loader = subs.add_parser("import", help="按锁文件导入 τ² 零售和 Olist，已有数据直接复用")
    loader.add_argument("--tau-dir", type=Path, help="包含 LICENSE 和 data/tau2 的本地目录")
    loader.add_argument("--olist-zip", type=Path)
    subs.add_parser("check", help="校验数据、订单与跨客户隔离")
    tasks = subs.add_parser("tasks", help="列出训练任务编号，不输出判分信息")
    tasks.add_argument("source", choices=("tau-en", "tau-zh"))
    tasks.add_argument("--task", help="本地查看单个训练场景，使用上游原始编号，不自动提交给模型")
    query = subs.add_parser("query", help="按别名选择评测客户，默认离线查看订单")
    query.add_argument("source", choices=orders.SOURCES)
    query.add_argument("order", help="用来绑定模拟客户的五位订单别名")
    query.add_argument("--live", action="store_true", help="调用 DeepSeek，发送问题与查到的必要字段，按量计费")
    query.add_argument("--question")
    mapped = subs.add_parser("mapped", help="按本地映射加载自定义订单、记录或文档")
    mapped.add_argument("config", type=Path)
    mapped.add_argument("--owner", help="在本地绑定模拟客户，不发给模型")
    mapped.add_argument("--as-of", type=date.fromisoformat)
    mapped.add_argument("--knowledge", type=Path, help="为订单追加独立的公开或同客户资料")
    mapped.add_argument("--order", default="00001")
    mapped.add_argument("--question", required=True, help="默认只查看检索证据")
    mapped.add_argument("--live", action="store_true", help="显式允许发送问题和命中字段给 DeepSeek")
    args = parser.parse_args()
    if args.command == "query":
        if args.live and not args.question:
            args.question = f"核对订单{args.order}的商品、状态、支付总额和币种。"
        if args.question and not args.live:
            parser.error("自由提问需显式添加 --live，离线查询只需指定订单")
    logged(args)


if __name__ == "__main__":
    main()
