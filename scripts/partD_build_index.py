"""Part D step 2: build the persisted ChromaDB index of the 18 help-centre policies.

Run from the repository root:  PYTHONPATH=. python scripts/partD_build_index.py
Rebuilds chroma_store/ (not committed) and saves its numbers to experiments/partD/index.json.
"""
import json
import os

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import retrieval

os.makedirs("experiments/partD", exist_ok=True)
docs = retrieval.load_docs()
col, vecs = retrieval.build_index()
norms = np.linalg.norm(vecs, axis=1)
print(f"Embedded {len(docs)} documents with {retrieval.EMBED_MODEL}: vector size {vecs.shape[1]}, "
      f"unit length within {np.max(np.abs(norms - 1)):.2e}")

longest_text = max(docs, key=lambda d: len(d["text"]))
longest_indexed = max(docs, key=lambda d: len(d["indexed"]))
print(f"Longest text: {len(longest_text['text'])} chars ({longest_text['doc_id']}); "
      f"longest indexed string: {len(longest_indexed['indexed'])} chars")

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks = [splitter.split_text(d["indexed"]) for d in docs]
whole = sum(1 for d, c in zip(docs, chunks) if len(c) == 1 and c[0] == d["indexed"])
assert whole == len(docs)
print(f"Recursive splitter (chunk size 300): {whole} of {len(docs)} documents stay whole")

count = col.count()
space = col.metadata.get("hnsw:space")
assert count == 18 and space == "cosine"
filtered_q = "How long does it take to get my money back?"
filtered = retrieval.dense_search(filtered_q, k=3, where={"category": "RF"})
unfiltered = retrieval.dense_search(filtered_q, k=3)
print(f"Collection '{retrieval.COLLECTION}': count={count}, distance={space}")
print(f"Filtered query (category = RF) '{filtered_q}': {[(i, round(s, 4)) for i, s in filtered]}")
print(f"Same query unfiltered: {[(i, round(s, 4)) for i, s in unfiltered]}")

json.dump({
    "model": retrieval.EMBED_MODEL, "dim": int(vecs.shape[1]), "max_norm_error": float(np.max(np.abs(norms - 1))),
    "longest_text": len(longest_text["text"]), "longest_text_id": longest_text["doc_id"],
    "longest_indexed": len(longest_indexed["indexed"]), "whole_after_split": whole, "n_docs": len(docs),
    "count": count, "space": space, "filtered_query": filtered_q,
    "filtered": filtered, "unfiltered": unfiltered,
    "categories": sorted({d["category"] for d in docs}),
}, open("experiments/partD/index.json", "w"), indent=1)
print("Saved experiments/partD/index.json")
