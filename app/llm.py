"""Local language model (Qwen 2.5, 0.5B instruct) through transformers, greedy decoding only."""
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
_TOKENIZER = None
_MODEL = None


def load_llm():
    """Load the tokenizer and model once per process."""
    global _TOKENIZER, _MODEL
    if _MODEL is None:
        torch.manual_seed(42)
        torch.set_num_threads(os.cpu_count() or 1)
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_ID)
        _MODEL = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
        _MODEL.eval()
    return _TOKENIZER, _MODEL


def generate(prompt, max_new_tokens=80):
    """Send one user message and return the model's reply text (deterministic: do_sample=False)."""
    tok, model = load_llm()
    messages = [{"role": "user", "content": prompt}]
    # transformers 5.x: return_dict=True, then pass the dict as **inputs
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.eos_token_id)
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()
