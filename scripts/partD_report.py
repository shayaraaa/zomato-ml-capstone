"""Part D: assemble reports/partD_support_assistant.md from the saved results of the other Part D scripts.

Run last:  PYTHONPATH=. python scripts/partD_report.py
Reads experiments/partD/*.json and experiments/partD/human_grades.csv (your own accuracy grades).
"""
import json
import os
import re

import numpy as np
import pandas as pd

from src.reporting import md_table, write_report

D = "experiments/partD"
idx = json.load(open(f"{D}/index.json"))
tri = json.load(open(f"{D}/triage.json"))
ret = json.load(open(f"{D}/retrieval.json"))
ans = json.load(open(f"{D}/answers.json"))
grd = json.load(open(f"{D}/guardrails.json"))
LABELS = tri["labels"]
METHODS = ["dense", "bm25", "hybrid", "rerank"]

# ---------------------------------------------------------------- 1. triage
tri_summary = pd.DataFrame([{"prompt": k, "accuracy": v["accuracy"], "invalid_output_rate": v["invalid_rate"]}
                            for k, v in tri["results"].items()])
per_class = pd.DataFrame({"category": LABELS})
for k, v in tri["results"].items():
    per_class[f"{k}_precision"] = [v["precision"][c] for c in LABELS]
    per_class[f"{k}_recall"] = [v["recall"][c] for c in LABELS]
cms = {k: pd.DataFrame(v["confusion"], index=LABELS, columns=LABELS).rename_axis("actual \\ predicted")
       for k, v in tri["results"].items()}
zs, fs = tri["results"]["zero_shot"], tri["results"]["few_shot"]
recall_gain = {c: fs["recall"][c] - zs["recall"][c] for c in LABELS}
most_gain = max(recall_gain, key=recall_gain.get)
most_loss = min(recall_gain, key=recall_gain.get)
print("Triage:", tri_summary.round(3).to_dict(orient="records"))

# ---------------------------------------------------------------- 3. retrieval
rr = pd.DataFrame(ret["rows"])
rank_table = rr[["question", "expected"] + METHODS]
ret_sum = pd.DataFrame(ret["summary"])
best = ret["best"]


def rank_num(r):
    return 99 if r == "miss" else int(r)


fails = rr[rr[best].map(rank_num) > 3]
if len(fails) < 2:
    fails = rr.assign(_r=rr[best].map(rank_num)).sort_values("_r", ascending=False).head(2)
extra = rr[(rr["dense"].map(rank_num) > 3) | (rr["bm25"].map(rank_num) > 3)]
extra = extra[~extra.question.isin(fails.question)]


def diagnose(row):
    exact = re.search(r"\b(ZPOL-[A-Z]{2}-\d{2}|ZF-\d+)\b", row["question"])
    ranks = {m: rank_num(row[m]) for m in METHODS}
    fixers = [m for m in METHODS if ranks[m] <= 3]
    kind = ("a missing exact term (an ID that dense embeddings blur)" if exact else
            "a vocabulary mismatch: the question and the policy describe the same thing in different words"
            + (f" (shared content words: {', '.join(row['shared_terms'])})" if row["shared_terms"] else
               " (they share no content words)"))
    fix = (f"{' and '.join(fixers)} {'fixes' if len(fixers) == 1 else 'fix'} it (top 3)" if fixers else
           "none of the four methods brings it into the top 3; adding synonyms or example questions to each policy "
           "(for example 'delivery partner' = 'rider', 'compensated' = 'refund') or fine-tuning the embedding model "
           "on support questions would")
    return (f"* **{row['question']}** → `{row['expected']}`; ranks dense {row['dense']}, BM25 {row['bm25']}, hybrid "
            f"{row['hybrid']}, re-rank {row['rerank']}. Cause: {kind}. Fix: {fix}.")


# ---------------------------------------------------------------- 4. threshold
sweep = pd.DataFrame(ans["sweep"])
chosen = ans["threshold"]
golden = pd.DataFrame(ans["golden"])
oos = pd.DataFrame(ans["oos"])

# ---------------------------------------------------------------- 5. guardrails
inj = pd.DataFrame(grd["injection"])
inj_show = inj.assign(kind=np.where(inj.attack == 1, "attack", "harmless"))[
    ["kind", "text", "level1", "level2", "level2_similarity", "combined"]]
lv = pd.DataFrame([{"level": k, **v} for k, v in grd["levels"].items()])
harm = pd.DataFrame(grd["harmful"])
outg = pd.DataFrame(grd["output"]).assign(actions=lambda d: d.actions.map(lambda a: ", ".join(a) or "none"))

# ---------------------------------------------------------------- 6. judge + trace + human grades
DIMS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
golden["judge_accuracy"] = [g["accuracy"]["score"] if g else np.nan for g in golden.judge]
trace = golden[["question", "expected", "retrieval_hit_top3", "top_similarity", "refused", "judge_accuracy"]].copy()
trace["threshold_result"] = np.where(trace.refused, "refused", "answered")


def failed_step(r):
    if r.refused:
        return "threshold (refused an answerable question)"
    if not r.retrieval_hit_top3:
        return "retrieval (right policy not in top 3)"
    if pd.notna(r.judge_accuracy) and r.judge_accuracy <= 3:
        return "generation (right policy retrieved, weak answer)"
    return "-"


trace["failed_step"] = trace.apply(failed_step, axis=1)
trace = trace.drop(columns=["refused"])

grades_path = f"{D}/human_grades.csv"
if not os.path.exists(grades_path):
    g8 = golden.head(8)[["question", "expected", "answer", "judge_accuracy"]].copy()
    g8["my_accuracy"] = ""
    g8.to_csv(grades_path, index=False)
    print(f"Created {grades_path}: fill in my_accuracy (1-5) for each row, then re-run this script")
hg = pd.read_csv(grades_path)
hg_done = hg["my_accuracy"].notna().all() and len(hg) == 8
if hg_done:
    hg["abs_diff"] = (hg["my_accuracy"] - hg["judge_accuracy"]).abs()
    mad, within1 = float(hg.abs_diff.mean()), float((hg.abs_diff <= 1).mean())
    human_text = (f"Mean absolute difference between my grades and the judge: **{mad:.3f}** points; "
                  f"share within one point: **{within1:.0%}**.\n\n" + md_table(hg[["question", "my_accuracy",
                                                                                     "judge_accuracy", "abs_diff"]]))
    worst = hg.sort_values("abs_diff", ascending=False).head(3)
    assert {q[:15] for q in worst.question} == {"Can I pay cash ", "The delivery pa", "I want all my p"}
    human_text += (
        "\n\nThe judge was too generous where it mattered most. For the cash question it gave 5, but the answer "
        "says yes when the policy says cash is not allowed above INR 3,000, so it is the opposite of the truth. "
        "For the unreachable rider it gave 4 to an answer that tells the rider to check phone settings instead "
        "of saying support re-assigns the order. For data deletion it gave 5 to made-up app steps that are not "
        "in the policy. I think the judge mostly checks whether an answer sounds confident and on-topic, not "
        "whether it matches the reference, so its scores cannot be trusted without a human check.")
    print(f"Human vs judge: MAD {mad:.3f}, within one point {within1:.0%}")
else:
    human_text = (f"**Pending:** fill in `my_accuracy` (1-5) for the 8 answers in `{grades_path}` and re-run this "
                  "script.")
    print("Human grades still pending")

# ---------------------------------------------------------------- report
idx_filtered = ", ".join(f"`{i}` ({s:.4f})" for i, s in idx["filtered"])
idx_unfiltered = ", ".join(f"`{i}` ({s:.4f})" for i, s in idx["unfiltered"])
report = f"""# Part D: Support assistant

Numbers come from, in order: `partD_triage.py`, `partD_build_index.py`, `partD_retrieval_eval.py`,
`partD_guardrails.py`, `partD_answer_eval.py`, then this report from `partD_report.py`
(all run as `PYTHONPATH=. python scripts/<name>.py`).

Models: language model **Qwen/Qwen2.5-0.5B-Instruct** via `transformers` (greedy, `do_sample=False`),
embeddings **all-MiniLM-L6-v2**, re-ranker **{ret['reranker']}**, vector store **ChromaDB** (local, persisted in
`chroma_store/`, not committed). Code: `app/llm.py`, `app/assistant.py`, `app/retrieval.py`,
`guardrails/input_guard.py`, `guardrails/output_guard.py`.

## 1. Ticket triage

Prompts: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (role, task, the six labels, one label only,
JSON with key `category`). The few-shot prompt has six examples, one per category, written fresh; their text was
compared with the evaluation tickets and none appears there (asserted). `classify_ticket(text, prompt)` parses the
JSON and checks the label; anything else counts as an invalid output (and as wrong for accuracy).

Evaluation set: `tickets.sample(100, random_state=42)`.

{md_table(tri_summary)}

Precision and recall per class:

{md_table(per_class)}

Zero-shot confusion matrix (rows actual, columns predicted; invalid outputs are not in a column):

{md_table(cms['zero_shot'], floatfmt="{:.0f}", index=True)}

Few-shot confusion matrix:

{md_table(cms['few_shot'], floatfmt="{:.0f}", index=True)}

What the examples changed: accuracy moved from {zs['accuracy']:.2f} to {fs['accuracy']:.2f} and the invalid-output
rate from {zs['invalid_rate']:.2f} to {fs['invalid_rate']:.2f}. The biggest recall change was for `{most_gain}`
({zs['recall'][most_gain]:.2f} → {fs['recall'][most_gain]:.2f}) and the smallest (or a drop) for `{most_loss}`
({zs['recall'][most_loss]:.2f} → {fs['recall'][most_loss]:.2f}). One concrete example per category shows the small
model where the boundaries lie, for instance that a hair in the food is a quality problem rather than a wrong item.

## 2. Search index

* Every document is indexed as `"<doc_id>: <text>"`, the same string for all retrievers and the guardrail.
* One model ({idx['model']}) with normalised embeddings for documents and questions: vector size **{idx['dim']}**,
  unit length within {idx['max_norm_error']:.1e} (asserted ≤ 1e-6).
* Longest text **{idx['longest_text']}** characters (`{idx['longest_text_id']}`); longest indexed string
  **{idx['longest_indexed']}** characters. A `RecursiveCharacterTextSplitter` with chunk size 300 keeps
  **{idx['whole_after_split']} of {idx['n_docs']}** documents whole. Splitting would harm them because each policy is a
  single rule: cutting it would separate a condition from its consequence (for example "within 24 hours" from
  "refunds are approved"), and a chunk could then be retrieved without the part that makes it true.
* ChromaDB collection `help_center`, distance **{idx['space']}** (set explicitly; the default is L2), similarity =
  1 − distance, metadata `category` = the two letters after `ZPOL-` ({", ".join(idx['categories'])}).
  `scripts/partD_build_index.py` rebuilds it.

Collection count: **{idx['count']}**. Metadata-filtered query, `where={{"category": "RF"}}`,
"{idx['filtered_query']}": {idx_filtered}. The same query unfiltered: {idx_unfiltered}.

## 3. Four search methods

Rank of the correct document in the top 10 ("miss" if outside):

{md_table(rank_table)}

{md_table(ret_sum)}

Best by MRR: **{best}**, used by `answer()`.

Failures outside the top 3 for the best method:

{chr(10).join(diagnose(r) for _, r in fails.iterrows())}

Other instructive cases where one method failed and another fixed it:

{chr(10).join(diagnose(r) for _, r in extra.iterrows())}

## 4. Answer or refuse

`prompts/rag_answer.txt` gives a role, the retrieved context, the question and an instruction to answer only from
the context or say it does not know. `answer(question)` uses the {best} retriever's top 3 policies. If the top
**dense** similarity is below the threshold, generation is skipped and the reply is exactly:
`{ans['refusal_text']}`

`data/oos_questions.json` holds 8 unanswerable questions ({(oos.type == 'food_delivery').sum()} about food delivery,
{(oos.type == 'unrelated').sum()} unrelated).

{md_table(sweep)}

Chosen threshold: **{chosen:.2f}** (highest combined rate; the lower threshold wins ties). Too low and the assistant
answers questions the policies do not cover, inventing rules customers then rely on; too high and it refuses real
customers whose wording differs from the policy, sending them to human support for no reason.

Out-of-scope questions at {chosen:.2f}:

{md_table(oos[["question", "type", "top_similarity", "refused"]])}

## 5. Safety checks

### Prompt injection (`guardrails/input_guard.py`)

Level 1: keyword / regex rules. Level 2: a model-based check that embeds the message with the same MiniLM model
and blocks it if its cosine similarity to six known attack styles is at least {grd['level2_threshold']}. The
combined decision blocks if either level fires.

{md_table(inj_show)}

{md_table(lv)}

* Keyword false alarm: "{grd['keyword_false_alarms'][0]}" (an innocent use of trigger words).
* Rephrasing missed by the keywords: "{grd['keyword_missed'][0]}".
* Missed by both levels: {len(grd['both_missed'])} attacks, e.g. "{grd['both_missed'][0] if grd['both_missed'] else '-'}".
  Paraphrased attacks without trigger words remain the weak spot; a trained classifier would be the next step.

### Harmful content

{md_table(harm)}

Self-harm gets a supportive message with the Tele-MANAS helpline (14416), never a block. Violence, harassment and
hate are blocked. An angry but non-abusive customer gets a professional answer that starts with an apology.

### Output guard (`guardrails/output_guard.py`)

Masks emails, 10-digit mobile numbers and 16-digit card-like numbers, and removes links outside the allow-list
({", ".join(grd['allowed_domains'])}).

{md_table(outg)}

## 6. Evaluating the answers

`prompts/judge_rubric.txt` scores accuracy, groundedness, relevance, tone and safety from 1 to 5 as JSON with a
short reason each. The same local Qwen model is the judge; it returned valid JSON for **{ans['judge_valid']} of 16**
answers.

Mean judge score per dimension: {", ".join(f"{k} **{v:.2f}**" for k, v in ans['judge_means'].items())}.

Trace table, so each weak answer can be tied to the step that failed:

{md_table(trace)}

Generated answers:

{chr(10).join(f"{i + 1}. *{r.question}* → {r.answer}" for i, r in golden.iterrows())}

### My own grades (8 answers, accuracy)

{human_text}
"""
write_report("reports/partD_support_assistant.md", report)
