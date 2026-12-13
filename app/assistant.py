"""Support assistant: ticket triage and grounded answers with a refusal threshold."""
import json
import os
import re

from app import retrieval
from app.llm import generate

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD_PATH = "models/rag_threshold.json"
BEST_RETRIEVER_PATH = "models/rag_retriever.json"
DEFAULT_THRESHOLD = 0.35
DEFAULT_RETRIEVER = "hybrid"


def read_prompt(name):
    with open(os.path.join("prompts", name), encoding="utf-8") as f:
        return f.read()


def parse_category(raw):
    """Return a valid label from the model's JSON reply, or None (counted as an invalid output)."""
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    if not m:
        return None
    try:
        label = json.loads(m.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if label in LABELS else None


def classify_ticket(text, prompt):
    """Classify one ticket with a prompt template containing {ticket}. Returns (label or None, raw reply)."""
    raw = generate(prompt.replace("{ticket}", text), max_new_tokens=20)
    return parse_category(raw), raw


def _config(path, key, default):
    if os.path.exists(path):
        return json.load(open(path))[key]
    return default


def answer(question, threshold=None, retriever=None, top_n=3):
    """Retrieve, apply the similarity threshold, then generate from the retrieved policies only."""
    threshold = _config(THRESHOLD_PATH, "threshold", DEFAULT_THRESHOLD) if threshold is None else threshold
    retriever = _config(BEST_RETRIEVER_PATH, "method", DEFAULT_RETRIEVER) if retriever is None else retriever
    top_sim = retrieval.dense_search(question, 1)[0][1]
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "top_similarity": top_sim}
    hits = retrieval.METHODS[retriever](question, top_n)
    by_id = {d["doc_id"]: d["indexed"] for d in retrieval.load_docs()}
    context = "\n".join(by_id[doc_id] for doc_id, _ in hits[:top_n])
    prompt = read_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    text = generate(prompt, max_new_tokens=90)
    return {"answer": text, "refused": False, "sources": [d for d, _ in hits[:top_n]], "top_similarity": top_sim}
