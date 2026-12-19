"""Part D retrieval: corpus, embeddings, persisted cosine ChromaDB collection, four retrievers.

Free path used by default: TF-IDF vectors with cosine similarity as the dense stand-in (the hub is not reachable in the
reference environment). Set USE_LOCAL_MODELS=1 to use all-MiniLM-L6-v2 and a cross-encoder instead.
"""
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHROMA_DIR = ROOT / "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K = 60


def load_corpus():
    docs = json.load(open(ROOT / "data" / "help_center.json"))
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
             "category": d["doc_id"].split("-")[1]} for d in docs]          # two letters after ZPOL-


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())          # ZPOL-GC-04 -> zpol, gc, 04


class Embedder:
    """Normalised embeddings. Same object embeds documents and queries."""
    def __init__(self, corpus_strings):
        self.use_st = os.environ.get("USE_LOCAL_MODELS") == "1"
        self.model = None
        if self.use_st:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(EMBED_MODEL)
            except Exception as e:
                print("embedding model unavailable, using TF-IDF stand-in:", repr(e)[:100]); self.use_st = False
        if not self.use_st:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(stop_words="english").fit(corpus_strings)
        self.name = EMBED_MODEL if self.use_st else "TF-IDF stand-in (word unigrams, English stop words, L2-normalised)"

    def encode(self, texts):
        if self.use_st:
            return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=float)
        return self.vec.transform(list(texts)).toarray()


class BM25:
    """Okapi BM25 (k1 = 1.5, b = 0.75) with idf = ln(1 + (N - n + 0.5) / (n + 0.5)) so idf is never negative."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg = self.len.mean(); N = len(docs)
        df = Counter(t for c in self.tf for t in c)
        self.idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query):
        q = set(tokenize(query)); out = np.zeros(len(self.tf))
        for i, c in enumerate(self.tf):
            for t in q:
                if t in c:
                    f = c[t]
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


def rrf(rank_lists, k=RRF_K):
    """Reciprocal rank fusion: score = sum 1/(k + rank) over the lists in which the document appears."""
    score = Counter()
    for lst in rank_lists:
        for rank, doc in enumerate(lst, start=1):
            score[doc] += 1.0 / (k + rank)
    return sorted(score, key=lambda d: (-score[d], d))


def build_index(verbose=False):
    """(Re)build the persisted cosine Chroma collection. Returns facts used by the Part D report."""
    import chromadb
    corpus = load_corpus()
    strings = [d["indexed"] for d in corpus]
    emb = Embedder(strings)
    vecs = emb.encode(strings)
    norms = np.linalg.norm(vecs, axis=1)
    assert vecs.shape == (len(corpus), vecs.shape[1]) and np.all(np.abs(norms - 1) < 1e-6), "vectors must have unit length"
    if emb.use_st:
        assert vecs.shape[1] == 384
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    col.add(ids=[d["doc_id"] for d in corpus], embeddings=vecs.tolist(), documents=strings,
            metadatas=[{"category": d["category"]} for d in corpus])
    return {"count": col.count(), "dim": int(vecs.shape[1]), "min_norm": float(norms.min()), "max_norm": float(norms.max()),
            "embedder": emb.name, "max_len_text": max(len(d["text"]) for d in corpus), "max_len_indexed": max(len(s) for s in strings)}


class Retrievers:
    def __init__(self):
        import chromadb
        self.corpus = load_corpus()
        self.by_id = {d["doc_id"]: d for d in self.corpus}
        self.strings = [d["indexed"] for d in self.corpus]
        self.emb = Embedder(self.strings)
        self.bm25 = BM25(self.strings)
        self.col = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(COLLECTION)
        self.cross = None
        if os.environ.get("USE_LOCAL_MODELS") == "1":
            try:
                from sentence_transformers import CrossEncoder
                self.cross = CrossEncoder(CROSS_MODEL)
            except Exception as e:
                print("cross-encoder unavailable; re-ranked row equals the hybrid row:", repr(e)[:100])

    def dense_scored(self, query, n=10, where=None):
        """Top-n (doc_id, cosine similarity) from the Chroma collection. The whole (tiny) collection is requested, documents with no
        similarity at all are dropped (as in BM25) and ties are broken by doc_id, so the ranking is deterministic and does not depend on
        the order in which an approximate index returns equal-distance documents."""
        qv = self.emb.encode([query])
        if np.linalg.norm(qv) == 0:
            return []
        res = self.col.query(query_embeddings=qv.tolist(), n_results=self.col.count(), where=where)
        scored = [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0]) if 1.0 - d > 1e-9]   # cosine space: similarity = 1 - distance
        return sorted(scored, key=lambda t: (-round(t[1], 9), t[0]))[:n]

    def dense(self, query, n=10):
        return [i for i, _ in self.dense_scored(query, n)]

    def bm25_rank(self, query, n=10):
        s = self.bm25.scores(query)
        order = [i for i in np.argsort(-s, kind="stable") if s[i] > 0][:n]            # only documents with a positive score
        return [self.corpus[i]["doc_id"] for i in order]

    def hybrid(self, query, n=10):
        return rrf([self.dense(query, 10), self.bm25_rank(query, 10)])[:n]

    def reranked(self, query, n=10):
        cand = self.hybrid(query, 10)
        if self.cross is None or not cand:
            return cand                                                              # fallback: identical to the hybrid row
        sc = self.cross.predict([(query, self.by_id[d]["indexed"]) for d in cand])
        return [d for _, d in sorted(zip(-np.asarray(sc), cand))][:n]

    def get(self, name):
        return {"dense": self.dense, "bm25": self.bm25_rank, "hybrid": self.hybrid, "reranked": self.reranked}[name]
