"""Part D step 3: compare dense, BM25, hybrid (RRF) and cross-encoder re-ranked search on the golden set.

Run from the repository root (after partD_build_index.py):  PYTHONPATH=. python scripts/partD_retrieval_eval.py
Saves experiments/partD/retrieval.json and models/rag_retriever.json (the best method by MRR).
"""
import json
import os

import pandas as pd

from app import retrieval

os.makedirs("experiments/partD", exist_ok=True)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
docs = {d["doc_id"]: d for d in retrieval.load_docs()}
STOP = {"the", "a", "an", "i", "my", "is", "to", "of", "for", "can", "do", "what", "how", "be", "and", "on", "in",
        "it", "are", "does", "with", "there", "no", "until", "when", "which", "you", "me", "get", "all", "one",
        "both", "from", "at", "by", "or", "not", "if", "has", "have", "after", "before", "within", "will"}

rows = []
for g in golden:
    row = {"question": g["question"], "expected": g["expected_doc_id"]}
    for name, fn in retrieval.METHODS.items():
        ids = [d for d, _ in fn(g["question"], 10)]
        row[name] = ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else "miss"
        row[f"{name}_top1"] = ids[0] if ids else "-"
    q_tok = set(retrieval.tokenize(g["question"])) - STOP
    d_tok = set(retrieval.tokenize(docs[g["expected_doc_id"]]["indexed"])) - STOP
    row["shared_terms"] = sorted(q_tok & d_tok)
    rows.append(row)
df = pd.DataFrame(rows)

summary = []
for name in retrieval.METHODS:
    ranks = df[name]
    hit3 = sum(1 for r in ranks if r != "miss" and r <= 3) / len(ranks)
    mrr = sum(1 / r for r in ranks if r != "miss") / len(ranks)
    summary.append({"method": name, "hit_rate_at_3": hit3, "mrr": mrr,
                    "misses": int(sum(r == "miss" for r in ranks))})
summary = pd.DataFrame(summary)
print(df[["expected"] + list(retrieval.METHODS)].to_string())
print(summary.round(4).to_string(index=False))

best = summary.sort_values(["mrr", "hit_rate_at_3"], ascending=False).iloc[0]
json.dump({"method": best["method"], "mrr": float(best["mrr"]), "hit_rate_at_3": float(best["hit_rate_at_3"])},
          open("models/rag_retriever.json", "w"), indent=1)
print(f"Best retriever by MRR: {best['method']} (MRR {best['mrr']:.4f}, Hit@3 {best['hit_rate_at_3']:.4f})")

json.dump({"rows": rows, "summary": summary.to_dict(orient="records"), "best": best["method"],
           "reranker": retrieval.RERANK_MODEL}, open("experiments/partD/retrieval.json", "w"), indent=1, default=str)
print("Saved experiments/partD/retrieval.json")
