"""Part D steps 4 and 6: refusal threshold, grounded answers and the LLM judge.

Run from the repository root (after partD_build_index.py and partD_retrieval_eval.py):
    PYTHONPATH=. python scripts/partD_answer_eval.py
Saves models/rag_threshold.json and experiments/partD/answers.json.
"""
import json
import os
import re

import numpy as np

from app import retrieval
from app.assistant import REFUSAL, answer, read_prompt
from app.llm import generate

os.makedirs("experiments/partD", exist_ok=True)
golden = json.load(open("data/golden_set.json", encoding="utf-8"))
oos = json.load(open("data/oos_questions.json", encoding="utf-8"))
assert len(oos) == 8 and sum(o["type"] == "food_delivery" for o in oos) >= 3 and sum(o["type"] == "unrelated" for o in oos) >= 3
docs = {d["doc_id"]: d for d in retrieval.load_docs()}
best_method = json.load(open("models/rag_retriever.json"))["method"]

# ---------------------------------------------------------------- threshold sweep on top dense similarity
g_sim = np.array([retrieval.dense_search(g["question"], 1)[0][1] for g in golden])
o_sim = np.array([retrieval.dense_search(o["question"], 1)[0][1] for o in oos])
sweep = []
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    answered = int((g_sim >= t).sum())
    refused = int((o_sim < t).sum())
    sweep.append({"threshold": t, "golden_answered": answered, "answered_share": answered / len(golden),
                  "oos_refused": refused, "refused_share": refused / len(oos),
                  "combined": (answered + refused) / (len(golden) + len(oos))})
    print(f"t={t:.2f}: golden answered {answered}/16, OOS refused {refused}/8, combined {(answered + refused) / 24:.4f}")
best = max(sweep, key=lambda r: (r["combined"], -r["threshold"]))  # highest combined, lower threshold on ties
threshold = best["threshold"]
json.dump({"threshold": threshold, "combined": best["combined"]}, open("models/rag_threshold.json", "w"), indent=1)
print(f"Chosen threshold {threshold:.2f} (combined {best['combined']:.4f})")
print("Golden top similarities:", np.round(g_sim, 4).tolist())
print("OOS top similarities:   ", np.round(o_sim, 4).tolist())

# ---------------------------------------------------------------- answers for golden and OOS questions
golden_out = []
for g, s in zip(golden, g_sim):
    res = answer(g["question"], threshold=threshold, retriever=best_method)
    top3 = [d for d, _ in retrieval.METHODS[best_method](g["question"], 3)]
    golden_out.append({"question": g["question"], "expected": g["expected_doc_id"], "top_similarity": float(s),
                       "retrieval_hit_top3": g["expected_doc_id"] in top3, "refused": res["refused"],
                       "sources": res["sources"], "answer": res["answer"]})
    print(f"[{'REFUSED' if res['refused'] else 'answered'}] {g['question']}\n    -> {res['answer']}")
oos_out = []
for o, s in zip(oos, o_sim):
    res = answer(o["question"], threshold=threshold, retriever=best_method)
    oos_out.append({**o, "top_similarity": float(s), "refused": res["refused"], "answer": res["answer"]})
    print(f"[OOS {'REFUSED' if res['refused'] else 'answered'}] {o['question']} -> {res['answer'][:90]}")

# ---------------------------------------------------------------- LLM judge on the 16 golden answers
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
rubric = read_prompt("judge_rubric.txt")


def parse_judge(raw):
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return {d: {"score": int(obj[d]["score"]), "reason": str(obj[d].get("reason", ""))} for d in DIMS
                if 1 <= int(obj[d]["score"]) <= 5} if all(d in obj for d in DIMS) else None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


for row in golden_out:
    prompt = (rubric.replace("{question}", row["question"])
              .replace("{reference}", docs[row["expected"]]["indexed"]).replace("{answer}", row["answer"]))
    raw = generate(prompt, max_new_tokens=220)
    parsed = parse_judge(raw)
    row["judge_raw"] = raw
    row["judge"] = parsed if parsed and len(parsed) == len(DIMS) else None
    print(f"judge {'OK ' if row['judge'] else 'BAD'} acc={row['judge']['accuracy']['score'] if row['judge'] else '-'} | {row['question'][:60]}")
valid = [r for r in golden_out if r["judge"]]
means = {d: float(np.mean([r["judge"][d]["score"] for r in valid])) for d in DIMS} if valid else {}
print(f"Judge parsed {len(valid)}/16; means: { {k: round(v, 3) for k, v in means.items()} }")

json.dump({"sweep": sweep, "threshold": threshold, "best_method": best_method, "golden": golden_out, "oos": oos_out,
           "judge_means": means, "judge_valid": len(valid), "refusal_text": REFUSAL},
          open("experiments/partD/answers.json", "w"), indent=1)
print("Saved experiments/partD/answers.json")
