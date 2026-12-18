# Zomato-style Order Intelligence: ML Capstone

One machine-learning system for a fictional food-delivery company. It cleans order data, predicts delivery
time and cancellations, groups customers, spots odd orders, recommends restaurants and answers support
questions from policy documents. All data is synthetic and produced by `data/generate_data.py`.

## Setup used

* Windows 11, Python **3.12.10** in a virtual environment (`.venv`).
* Exact package versions are pinned in `requirements.txt`. pandas is pinned to 2.3.3 so the generator
  produces the reference counts (pandas 3 changes string handling).

```bash
py -3.12 -m venv .venv            # macOS/Linux: python3.12 -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Commands in order

Run everything from the repository root. On Windows PowerShell set the path once with `$env:PYTHONPATH="."`;
on macOS/Linux prefix each command with `PYTHONPATH=.`.

| # | Command | One-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | 12,400 order rows (400 duplicates), cancel rate 0.0653, 19,694 ratings |
| 2 | `python scripts/partA_data_audit.py` | 11,960 clean rows; 9,568 train / 2,392 test; report `reports/partA_data_audit.md` |
| 3 | `python scripts/partB_eta_model.py` | Lasso ETA model, test RMSE 5.58 min vs baseline 14.75 (62% lower); 13 runs logged |
| 4 | `python scripts/partB_cancel_model.py` | Logistic regression, CV PR-AUC 0.263 ± 0.033; cost threshold 0.11; test PR-AUC 0.331 |
| 5 | `python scripts/partB_neural_challenger.py` | MLP stops at epoch 21 (best 13); test PR-AUC 0.278, so the Stage 2 model is kept |
| 6 | `python scripts/partC_customer_intelligence.py` | 3 customer segments (Dunn 0.334); isolation forest F1 0.975; recommender RMSE 1.006 vs 1.175 |
| 7 | `python scripts/partD_build_index.py` | ChromaDB collection of 18 policies (cosine), 384-dim unit vectors |
| 8 | `python scripts/partD_triage.py` | Zero-shot vs few-shot ticket triage on 100 tickets (local Qwen 2.5 0.5B, ~20 min on CPU) |
| 9 | `python scripts/partD_retrieval_eval.py` | Dense / BM25 / hybrid / re-rank compared; re-rank best (MRR 0.863, Hit@3 0.875) |
| 10 | `python scripts/partD_guardrails.py` | Injection guard combined precision 0.75 / recall 0.60; output guard masks email, phone, card, links |
| 11 | `python scripts/partD_answer_eval.py` | Refusal threshold sweep, 16 grounded answers and LLM judge (~15 min on CPU) |
| 12 | `python scripts/partD_report.py` | Writes `reports/partD_support_assistant.md` |
| 13 | `python tests/api_checks.py` | 33 API checks pass: 200/422 cases, five test rows match offline within 1e-9, injection refused |
| 14 | `python mlops/pipeline_gates.py` | 10 of 10 release gates pass (`--demo-failure` blocks the release and exits 1) |
| 15 | `python mlops/drift.py` | No drift train vs test; shifted copy: distance PSI 4.90 and weather PSI 0.23 (significant) |
| 16 | `python scripts/partE_load_test.py` | 200 requests, all 200; P50 / P95 / P99 latency; 20 log lines |
| 17 | `python scripts/partE_responsible_ai.py` | Fairness by city (selection ratio 0.67), privacy table, risk bands |
| 18 | `python scripts/partE_report.py` | Re-runs 13-15, writes `docs/verification_log.md`, both model cards and the Part E report |

First run downloads the models (about 1.3 GB) into the Hugging Face cache. Set `HF_HUB_OFFLINE=1` afterwards to skip
the online check.

## Data files

### Columns in `orders.csv`

| Column | Meaning |
|---|---|
| `order_id`, `customer_id`, `restaurant_id` | Identifiers; the last two join to the other files |
| `order_ts` | Order time as text, in two formats |
| `city` | City, with mixed case, stray spaces and "Bangalore" |
| `items` | Number of items |
| `order_value_inr` | Basket value; some rows look like `INR 1,240` |
| `distance_km` | Restaurant-to-customer distance |
| `prep_time_min` | Kitchen preparation time |
| `rider_load` | Orders the rider already has |
| `weather` | `clear`, `rain`, `heavy_rain` or the text `NA` |
| `payment_mode`, `promo_used` | Payment type; promo used (0/1) |
| `delivery_time_min` | Target for the delivery-time model |
| `cancelled` | Target for the cancellation model (0/1) |
| `refund_issued` | Recorded after the outcome, so it leaks the answer |

### Other files

* `restaurants.csv`: 240 restaurants with cuisine, rating, average prep time and price tier.
* `customers.csv`: 1,800 customers with city, monthly orders, average order value, promo share and late-night share.
* `interactions.csv`: 19,694 ratings of 80 restaurants; `user_id` is **not** `customer_id`.
* `tickets.csv`: 600 support tickets in six categories.
* `help_center.json`: 18 policy documents.
* `golden_set.json`: 16 questions, each with the policy that answers it.
* `anomaly_truth.csv`: IDs of the 120 planted odd orders, used only for scoring in Part C.
* `train.csv` / `test.csv`: cleaned 80/20 split with `is_value_outlier`, missing values kept.
* `train_imputed.csv` / `test_imputed.csv`: same split with gaps filled from training statistics.

## Repository layout

| Folder | Contents |
|---|---|
| `data/` | Generator, its eight files, the split and imputed files |
| `src/` | `cleaning.py`, `features.py` and other importable modules |
| `scripts/` | One or more runnable scripts per part (`partA_*.py` ... `partE_*.py`) |
| `reports/` | One Markdown report per part |
| `models/` | Saved pipelines, threshold, neural network and assistant settings (each under 25 MB) |
| `experiments/` | `experiment_log.csv`, threshold sweep and per-part result files |
| `prompts/` | Triage, answer and judge prompts |
| `app/` | FastAPI app (`main.py`), retrieval, LLM and assistant code |
| `guardrails/` | `input_guard.py` and `output_guard.py` |
| `mlops/` | `pipeline_gates.py`, `monitoring.py`, `drift.py` |
| `tests/` | `api_checks.py` |
| `docs/` | Verification log, two model cards, decisions and risk register |

Not committed: `logs/predictions.jsonl` (written by the API) and `chroma_store/` (rebuilt by command 7).

## Running the API

```bash
# from the repository root, with the virtual environment active
python scripts/partD_build_index.py          # once; only needed for /support/ask
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open <http://localhost:8000/docs> to try every endpoint in the browser, or:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict/eta -H "Content-Type: application/json" -d '{"restaurant_id": 61, "order_ts": "2026-01-22 18:56:00", "city": "Hyderabad", "items": 3, "order_value_inr": 566.0, "distance_km": 3.63, "rider_load": 1.0, "weather": "rain", "payment_mode": "card", "promo_used": 0}'
```

The same body works for `/predict/cancel-risk`. `distance_km`, `rider_load` and `weather` may be left out; the
pipeline fills them with training values. `prep_time_min` is refused because it is not known at order time.
`/support/ask` takes `{"question": "..."}`; the first answered question loads the language model (about 40 s on a
laptop CPU). Each prediction adds one line to `logs/predictions.jsonl`; `GET /metrics` shows counts and latency.

With Docker: `docker build -t fooddash-api .` then `docker run --rm -p 8000:8000 fooddash-api`.

## Tool choices and fallbacks

| Need | Choice | Why | Fallback |
|---|---|---|---|
| Tabular models | scikit-learn pipelines, imbalanced-learn, XGBoost | One pipeline object from raw rows to prediction, reused by the API | Random forest, already in every comparison, if XGBoost will not install |
| Neural network | PyTorch (CPU wheels) | Small MLP, trains in seconds on CPU | None needed; it is not served |
| Explanations | SHAP `TreeExplainer` | Exact values for tree models | Logistic-regression coefficients |
| Language model | Qwen 2.5 0.5B Instruct, local, greedy decoding | Free, no API key, runs on a laptop CPU | Another small instruct model by changing `MODEL_ID` in `app/llm.py` |
| Embeddings / re-ranking | all-MiniLM-L6-v2, ms-marco-MiniLM-L-6-v2 cross-encoder | Small, fast on CPU | Dense search only (no re-ranker) |
| Vector store | ChromaDB (persistent, cosine) | Simple local store with metadata filters | The assistant refuses and `/info` shows why |
| Keyword search | rank-bm25 | Pure Python | Dense search |
| API | FastAPI + Pydantic + Uvicorn | Request validation and docs page for free | None |
| Packaging | Docker, `python:3.12-slim`, CPU-only torch | Small image, same versions | Virtual environment + `requirements.txt` (Docker was not available on the development laptop) |
