"""Keyword (BM25), semantic (embeddings) and hybrid (Reciprocal Rank Fusion) search over the jobs index."""
import re
import threading
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from . import config
from .db import db, get_meta
from .embeddings import get_embedder
from .ingest import doc_text

RRF_K = 60          # standard RRF constant
CANDIDATES = 100    # how deep each retriever goes before fusion
RERANK_DEPTH = 30


def _norm(tok):
    tok = tok.rstrip(".")
    return tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok  # crude plural stemming: APIs -> api


def tokenize(text):
    return [_norm(t) for t in re.findall(r"[a-z0-9][a-z0-9+#.]*", (text or "").lower())]


@lru_cache(maxsize=1)
def _cross_encoder(model_name):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


class Index:
    def __init__(self):
        self._lock = threading.Lock()
        self._sig = None
        self.rows, self.matrix, self.bm25, self.docs = [], np.zeros((0, 1), np.float32), None, []

    # ---- loading / freshness -------------------------------------------------
    def ensure_fresh(self):
        with db() as conn:
            sig = (config.DB_PATH, conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
        if sig != self._sig:
            with self._lock:
                self._load(sig)

    def _load(self, sig):
        with db() as conn:
            stored = get_meta(conn, "embedder")
            data = conn.execute("SELECT j.*, e.vec FROM jobs j JOIN embeddings e ON e.job_id=j.id ORDER BY j.id").fetchall()
        if data and stored != get_embedder().name:
            raise ValueError(f"Index built with '{stored}' but EMBEDDER is '{get_embedder().name}'. Re-ingest.")
        self.rows = [{k: r[k] for k in r.keys() if k != "vec"} for r in data]
        self.matrix = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in data]) if data else np.zeros((0, 1), np.float32)
        self.docs = [doc_text({k: (r[k] or "") for k in ("title", "company", "location", "work_type", "description", "skills")}) for r in data]
        self.bm25 = BM25Okapi([tokenize(d) for d in self.docs]) if data else None
        self._loc = [(r["location"] or "").lower() for r in self.rows]
        self._wt = [(r["work_type"] or "").lower() for r in self.rows]
        self._sig = sig

    def size(self):
        self.ensure_fresh()
        return len(self.rows)

    # ---- ranking ---------------------------------------------------------------
    def _mask(self, filters):
        mask = np.ones(len(self.rows), dtype=bool)
        f = filters or {}
        if f.get("location"):
            loc = f["location"].lower()
            mask &= np.array([loc in x for x in self._loc], dtype=bool)
        if f.get("work_type"):
            wt = f["work_type"].lower()
            mask &= np.array([wt in x for x in self._wt], dtype=bool)
        return mask

    @staticmethod
    def _top(scores, mask, k, floor=None):
        s = np.where(mask, scores, -np.inf)
        if floor is not None:
            s = np.where(s > floor, s, -np.inf)
        return [int(i) for i in np.argsort(-s)[:k] if np.isfinite(s[i])]

    def rank(self, query, mode="hybrid", k=10, filters=None, rerank=None):
        """Returns row indices, best first. mode: keyword | semantic | hybrid."""
        self.ensure_fresh()
        if not self.rows:
            return []
        mask = self._mask(filters)
        kw = lambda n: self._top(self.bm25.get_scores(tokenize(query)), mask, n, floor=0.0)
        sem = lambda n: self._top(self.matrix @ get_embedder().encode([query])[0], mask, n)
        if mode == "keyword":
            return kw(k)
        if mode == "semantic":
            return sem(k)
        if mode != "hybrid":
            raise ValueError("mode must be keyword, semantic or hybrid")
        fused = {}
        for ranking in (kw(CANDIDATES), sem(CANDIDATES)):
            for pos, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + pos + 1)
        ordered = sorted(fused, key=fused.get, reverse=True)
        if (config.RERANK if rerank is None else rerank) and ordered:
            head = ordered[:RERANK_DEPTH]
            ce = _cross_encoder(config.RERANK_MODEL).predict([(query, self.docs[i][:1000]) for i in head])
            head = [i for _, i in sorted(zip(ce, head), key=lambda t: -t[0])]
            ordered = head + ordered[RERANK_DEPTH:]
        return ordered[:k]

    def search(self, query, mode="hybrid", k=10, filters=None, rerank=None):
        idxs = self.rank(query, mode, k, filters, rerank)
        out = []
        for pos, i in enumerate(idxs):
            r = self.rows[i]
            out.append({"job_id": r["id"], "title": r["title"], "company": r["company"], "location": r["location"],
                        "work_type": r["work_type"], "skills": r["skills"], "url": r["url"],
                        "snippet": (r["description"] or "")[:280], "rank": pos + 1})
        return out

    def get(self, job_id):
        self.ensure_fresh()
        return next((r for r in self.rows if r["id"] == job_id), None)
