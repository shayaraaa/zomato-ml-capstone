"""Part D step 1: ticket triage with zero-shot and few-shot prompts on a local LLM.

Run from the repository root:  PYTHONPATH=. python scripts/partD_triage.py
Saves experiments/partD/triage.json (used by partD_report.py).
"""
import json
import os
import re
import time

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from app.assistant import LABELS, classify_ticket, read_prompt

os.makedirs("experiments/partD", exist_ok=True)
tickets = pd.read_csv("data/tickets.csv")
evalset = tickets.sample(100, random_state=42)
print(f"Evaluation tickets: {len(evalset)}; class counts {evalset.category.value_counts().to_dict()}")

prompts = {"zero_shot": read_prompt("triage_zero_shot.txt"), "few_shot": read_prompt("triage_few_shot.txt")}

# Few-shot examples: one per category, and their TEXT must not appear among the evaluation tickets
examples = [m.strip() for m in re.findall(r"^Ticket: (.+)$", prompts["few_shot"], flags=re.M) if "{ticket}" not in m]
ex_labels = re.findall(r'^\{"category": "(\w+)"\}$', prompts["few_shot"], flags=re.M)
assert len(examples) == 6 and sorted(ex_labels) == sorted(LABELS)
eval_texts = {t.strip().lower() for t in evalset.text}
assert not any(e.lower() in eval_texts for e in examples), "few-shot example text found in evaluation tickets"
overlap_all = sum(e.lower() in {t.strip().lower() for t in tickets.text} for e in examples)
print(f"Few-shot examples: 6, one per category; none appear in the 100 evaluation tickets "
      f"(text comparison; {overlap_all} appear anywhere in tickets.csv)")

results = {}
for name, prompt in prompts.items():
    t0 = time.time()
    preds, raws = [], []
    for text in evalset.text:
        label, raw = classify_ticket(text, prompt)
        preds.append(label)
        raws.append(raw)
    y = evalset.category.tolist()
    p = [x if x is not None else "invalid" for x in preds]
    acc = sum(a == b for a, b in zip(y, p)) / len(y)
    invalid = p.count("invalid") / len(p)
    prec = precision_score(y, p, labels=LABELS, average=None, zero_division=0)
    rec = recall_score(y, p, labels=LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y, p, labels=LABELS)
    results[name] = {"accuracy": acc, "invalid_rate": invalid, "precision": dict(zip(LABELS, prec.tolist())),
                     "recall": dict(zip(LABELS, rec.tolist())), "confusion": cm.tolist(),
                     "predictions": p, "raw_examples": raws[:5], "seconds": time.time() - t0}
    print(f"{name}: accuracy={acc:.3f} invalid={invalid:.3f} ({time.time() - t0:.0f}s)")
    print("  precision:", {k: round(v, 3) for k, v in results[name]["precision"].items()})
    print("  recall:   ", {k: round(v, 3) for k, v in results[name]["recall"].items()})
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())

json.dump({"n": len(evalset), "ticket_ids": evalset.ticket_id.tolist(), "true": evalset.category.tolist(),
           "texts": evalset.text.tolist(), "examples": examples, "labels": LABELS, "results": results},
          open("experiments/partD/triage.json", "w"), indent=1)
print("Saved experiments/partD/triage.json")
