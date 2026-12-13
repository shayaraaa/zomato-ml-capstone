"""Search over the 18 help-centre policies: dense (ChromaDB), BM25, hybrid RRF and cross-encoder re-ranking.

Every retriever and the guardrail see each document as the same string: "<doc_id>: <text>".
"""
import json
import re

import numpy as np

DOCS_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
EMBED_DIM = 384
RRF_K = 60

_cache = {}


def load_docs():
    docs = json.load(open(DOCS_PATH, encoding="utf-8"))
    return [{"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
             "category": d["doc_id"].split("-")[1]} for d in docs]


def embedder():
    if "emb" not in _cache:
        from sentence_transformers import SentenceTransformer
        _cache["emb"] = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _cache["emb"]


def embed(texts):
    """One model for documents and questions, unit-length vectors."""
    return embedder().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)


def chroma_collection(reset=False):
    import chromadb
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    # cosine distance is NOT Chroma's default (l2), so it is set explicitly
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index():
    docs = load_docs()
    vecs = embed([d["indexed"] for d in docs])
    assert vecs.shape == (len(docs), EMBED_DIM)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-6)
    col = chroma_collection(reset=True)
    col.add(ids=[d["doc_id"] for d in docs], documents=[d["indexed"] for d in docs],
            embeddings=vecs.tolist(), metadatas=[{"category": d["category"]} for d in docs])
    return col, vecs


def _collection():
    if "col" not in _cache:
        _cache["col"] = chroma_collection()
    return _cache["col"]


def dense_search(question, k=10, where=None):
    """(a) Dense search. Returns [(doc_id, similarity)] with similarity = 1 - cosine distance."""
    q = embed([question])[0]
    res = _collection().query(query_embeddings=[q.tolist()], n_results=k, where=where)
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _bm25():
    if "bm25" not in _cache:
        from rank_bm25 import BM25Okapi
        docs = load_docs()
        _cache["bm25"] = (BM25Okapi([tokenize(d["indexed"]) for d in docs]), [d["doc_id"] for d in docs])
    return _cache["bm25"]


def bm25_search(question, k=10):
    """(b) BM25 keyword search, positive scores only."""
    bm, ids = _bm25()
    scores = bm.get_scores(tokenize(question))
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return [(ids[i], float(scores[i])) for i in order if scores[i] > 0][:k]


def hybrid_search(question, k=10):
    """(c) Reciprocal rank fusion of the top 10 dense and top 10 BM25 results: sum of 1 / (60 + rank)."""
    fused = {}
    for results in (dense_search(question, 10), bm25_search(question, 10)):
        for rank, (doc_id, _) in enumerate(results, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda t: (-t[1], t[0]))[:k]


def reranker():
    if "ce" not in _cache:
        from sentence_transformers import CrossEncoder
        _cache["ce"] = CrossEncoder(RERANK_MODEL, device="cpu")
    return _cache["ce"]


def rerank_search(question, k=10):
    """(d) Hybrid top 10 re-ordered by a cross-encoder."""
    by_id = {d["doc_id"]: d["indexed"] for d in load_docs()}
    cands = [doc_id for doc_id, _ in hybrid_search(question, 10)]
    scores = reranker().predict([(question, by_id[c]) for c in cands])
    ranked = sorted(zip(cands, scores), key=lambda t: (-t[1], t[0]))
    return [(c, float(s)) for c, s in ranked][:k]


METHODS = {"dense": dense_search, "bm25": bm25_search, "hybrid": hybrid_search, "rerank": rerank_search}
