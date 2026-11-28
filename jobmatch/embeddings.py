"""Embedding backends. Both return L2-normalised float32 matrices, so dot product = cosine similarity."""
from functools import lru_cache

import numpy as np

from . import config


class HashEmbedder:
    """Lexical hashing fallback. NO model download needed. For smoke tests/CI only: it does not
    understand synonyms, so use sentence-transformers (EMBEDDER=st) for real semantic search."""
    name = "hash-2048"
    dim = 2048

    def __init__(self):
        from sklearn.feature_extraction.text import HashingVectorizer
        self._v = HashingVectorizer(n_features=self.dim, ngram_range=(1, 2), alternate_sign=False,
                                    norm="l2", token_pattern=r"[A-Za-z0-9+#]{2,}")

    def encode(self, texts):
        return self._v.transform(texts).toarray().astype(np.float32)


class STEmbedder:
    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self._m = SentenceTransformer(model_name)
        self.name = model_name
        self.dim = self._m.get_sentence_embedding_dimension()

    def encode(self, texts):
        return self._m.encode(texts, batch_size=64, normalize_embeddings=True,
                              show_progress_bar=False).astype(np.float32)


@lru_cache(maxsize=4)
def _make(kind, model):
    if kind == "hash":
        return HashEmbedder()
    if kind == "st":
        return STEmbedder(model)
    raise ValueError(f"Unknown EMBEDDER '{kind}' (use 'st' or 'hash')")


def get_embedder():
    return _make(config.EMBEDDER, config.ST_MODEL)
