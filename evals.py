"""Retrieval evaluation. Compares keyword / semantic / hybrid (/ +rerank) on a labeled query set.

Labels are rule-based ("weak labels"): a job is relevant to a query if its title matches `title_regex`
(and optionally `text_regex` / `location`), or you can hand-label with `relevant_ids`.
Metrics: Precision@k, MRR, nDCG@k (binary relevance).

Usage: python -m jobmatch.evals [--k 10]"""
import argparse
import json
import math
import re
from pathlib import Path

from . import config
from .embeddings import get_embedder
from .retrieval import Index

DEFAULT_QUERIES = Path(__file__).resolve().parent.parent / "data" / "eval_queries.json"


def relevant_indices(q, rows):
    if q.get("relevant_ids"):
        ids = set(q["relevant_ids"])
        return {i for i, r in enumerate(rows) if r["id"] in ids}
    title = re.compile(q["title_regex"], re.I)
    text = re.compile(q["text_regex"], re.I) if q.get("text_regex") else None
    loc = q.get("location", "").lower()
    out = set()
    for i, r in enumerate(rows):
        blob = f"{r['title']} {r['description']} {r['skills']}"
        if title.search(r["title"] or "") and (not text or text.search(blob)) and (not loc or loc in (r["location"] or "").lower()):
            out.add(i)
    return out


def metrics(ranked, relevant, k):
    top = ranked[:k]
    hits = [1 if i in relevant else 0 for i in top]
    precision = sum(hits) / k
    mrr = next((1 / (p + 1) for p, h in enumerate(hits) if h), 0.0)
    dcg = sum(h / math.log2(p + 2) for p, h in enumerate(hits))
    ideal = sum(1 / math.log2(p + 2) for p in range(min(len(relevant), k)))
    return {"precision": precision, "mrr": mrr, "ndcg": dcg / ideal if ideal else 0.0}


def run_eval(index=None, queries_path=DEFAULT_QUERIES, k=10):
    index = index or Index()
    index.ensure_fresh()
    queries = json.loads(Path(queries_path).read_text())
    modes = [("keyword", "keyword", False), ("semantic", "semantic", False), ("hybrid", "hybrid", False)]
    if config.RERANK:
        modes.append(("hybrid+rerank", "hybrid", True))
    per_mode, skipped, detail = {m[0]: [] for m in modes}, [], []
    for q in queries:
        rel = relevant_indices(q, index.rows)
        if not rel:
            skipped.append(q["id"])
            continue
        row = {"id": q["id"], "query": q["query"], "n_relevant": len(rel)}
        for name, mode, rr in modes:
            m = metrics(index.rank(q["query"], mode, k, rerank=rr), rel, k)
            per_mode[name].append(m)
            row[name] = {a: round(b, 3) for a, b in m.items()}
        detail.append(row)
    summary = {name: {key: round(sum(x[key] for x in ms) / len(ms), 3) for key in ("precision", "mrr", "ndcg")}
               for name, ms in per_mode.items() if ms}
    return {"k": k, "n_queries": len(detail), "skipped_no_relevant_jobs": skipped,
            "embedder": get_embedder().name,
            "summary": summary, "per_query": detail}


def to_markdown(res):
    lines = [f"Embedder: {res['embedder']} | queries: {res['n_queries']} | k={res['k']}", "",
             "| Method | Precision@k | MRR | nDCG@k |", "|---|---|---|---|"]
    lines += [f"| {n} | {m['precision']} | {m['mrr']} | {m['ndcg']} |" for n, m in res["summary"].items()]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--queries", default=str(DEFAULT_QUERIES))
    a = ap.parse_args()
    idx = Index()
    if idx.size() == 0:
        raise SystemExit("No jobs in the DB. Run: python -m jobmatch.ingest data/sample_jobs.csv")
    res = run_eval(idx, queries_path=a.queries, k=a.k)
    print(to_markdown(res))
    Path("data/eval_results.json").write_text(json.dumps(res, indent=2))
    print("\nSaved data/eval_results.json")
