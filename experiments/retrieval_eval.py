"""Independent retrieval benchmark: never sends gold labels to the retriever."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from harness.knowledge import Knowledge, LocalEmbedding, cosine


def load_cases(path, kb):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    available = {d.metadata["source"] for d in kb.docs}
    seen = set()
    if not rows:
        raise ValueError("empty retrieval case set")
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"id", "query", "rewrite", "sources"}
                or not all(isinstance(row[k], str) and row[k].strip() for k in ("id", "query", "rewrite"))
                or not isinstance(row["sources"], list) or not row["sources"]
                or not all(isinstance(s, str) for s in row["sources"])
                or row["id"] in seen or not set(row["sources"]) <= available):
            raise ValueError("invalid/duplicate retrieval case or unknown gold source")
        seen.add(row["id"])
    return rows, hashlib.sha256(raw).hexdigest()


def dense(kb, query):
    vector = kb.embed(query)
    scores = [(cosine(vector, v), i) for i, v in enumerate(kb.vectors)]
    return [dict(source=kb.docs[i].metadata["source"]) for _, i in
            sorted(scores, key=lambda x: -x[0])[:3]]


def evaluate(cases, methods):
    """Score the actual top three returned chunks, even if they repeat a source."""
    report = {}
    for label, (query_key, retrieve) in methods.items():
        rows = []
        for case in cases:
            start = perf_counter()
            error = None
            try:
                hits = [item["source"] for item in retrieve(case[query_key])[:3]]
            except Exception as exc:
                hits, error = [], type(exc).__name__
            elapsed = (perf_counter()-start)*1000
            gold = set(case["sources"])
            count = len(set(hits) & gold)
            rank = next((i for i, hit in enumerate(hits, 1) if hit in gold), None)
            rows.append(dict(id=case["id"], hits=hits, relevant_hits=count, relevant=len(gold),
                             recall=count/len(gold), reciprocal_rank=1/rank if rank else 0,
                             all_recalled=count==len(gold), ms=elapsed, error=error))
        times = sorted(row["ms"] for row in rows)
        report[label] = dict(cases=len(rows), recall_at_3=sum(r["recall"] for r in rows)/len(rows),
            micro_recall_at_3=sum(r["relevant_hits"] for r in rows)/sum(r["relevant"] for r in rows),
            complete_recall_rate=sum(r["all_recalled"] for r in rows)/len(rows),
            mrr_at_3=sum(r["reciprocal_rank"] for r in rows)/len(rows),
            median_ms=median(times), p95_ms=times[max(0, (95*len(times)+99)//100-1)],
            failures=sum(r["error"] is not None for r in rows), rows=rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="private JSONL, pre-labelled; see experiments/README.md")
    parser.add_argument("--folder", type=Path, help="optional folder of public Markdown policy documents")
    parser.add_argument("--local-embedding", help="explicitly opt in to a local embedding model; no downloads")
    parser.add_argument("--local-port", type=int, default=11434)
    parser.add_argument("--bge", action="store_true", help="optional installed BGE backend")
    parser.add_argument("--output", type=Path, help="write output to a private ignored path")
    args = parser.parse_args()
    start = perf_counter()
    kb = Knowledge(args.folder)
    build = {"default": (perf_counter()-start)*1000}
    cases, fingerprint = load_cases(args.cases, kb)
    methods = {
        "bm25_raw": ("query", lambda q: kb.search(q, lexical=True)),
        "bm25_manual_rewrite": ("rewrite", lambda q: kb.search(q, lexical=True)),
        "hybrid_raw": ("query", kb.candidates),
        "hybrid_manual_rewrite": ("rewrite", kb.candidates),
    }
    if args.bge:
        from harness.embeddings import BGE
        embed = BGE()
        start = perf_counter()
        semantic = Knowledge(args.folder, embed=embed)
        build["bge"] = (perf_counter()-start)*1000
        methods.update(bge_dense=("query", lambda q: dense(semantic, q)),
                       bge_hybrid=("query", semantic.candidates))
    if args.local_embedding:
        # The caller explicitly chooses a loopback service. Only use public policy text.
        start = perf_counter()
        local = Knowledge(args.folder, embed=LocalEmbedding(args.local_embedding, args.local_port))
        build["local_embedding"] = (perf_counter()-start)*1000
        methods.update(local_dense=("query", lambda q: dense(local, q)),
                       local_hybrid=("query", local.candidates))
    corpus = [{"source": d.metadata["source"], "text": d.page_content} for d in kb.docs]
    report = dict(protocol="retrieval-v1", dataset_sha256=fingerprint, language=kb.language,
        corpus_sha256=hashlib.sha256(json.dumps(corpus, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        chunks=len(kb.docs), index_ms=build, metrics=evaluate(cases, methods),
        note="Manual rewrites exclude rewrite-model cost; report as an oracle/diagnostic, not an online Agent score.")
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
