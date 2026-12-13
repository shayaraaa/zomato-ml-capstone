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
