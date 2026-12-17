# Part E: Serving and responsible AI

All numbers below come from `scripts/partE_load_test.py`, `scripts/partE_responsible_ai.py` and
`scripts/partE_report.py` (which re-runs `tests/api_checks.py`, `mlops/pipeline_gates.py` and `mlops/drift.py`).
Full outputs are in `docs/verification_log.md`.

## 1. API (`app/main.py`)

| endpoint | returns |
|---|---|
| `GET /` | welcome message |
| `GET /health` | `{"status": "ok"}` |
| `GET /info` | model names, versions, threshold, request fields and model features |
| `POST /predict/eta` | `eta_minutes`, `model_version` |
| `POST /predict/cancel-risk` | `cancel_probability`, `flag`, `threshold`, `model_version` |
| `POST /support/ask` | `answer`, `refused`, `sources`, `guardrails` (input decision, threshold result, output actions) |
| `GET /metrics` | monitor summary (extra) |

* Pydantic validation: `items` 1-100, `city` one of the five cities, `weather` only clear / rain / heavy_rain (or
  left out, then imputed), `payment_mode` one of four, `promo_used` 0 or 1, positive distance and value, a
  parsable `order_ts`, a known `restaurant_id`, and no extra fields (so the leaky `prep_time_min` is rejected).
* Models load once at start-up in the FastAPI lifespan. Both endpoints call the saved Part B pipelines, so serving
  runs the same `build_features` as training. The LLM loads once, on the first answered question (decision D3).
* `/support/ask` runs input guard -> similarity threshold (0.3)
  -> retrieval (rerank) and generation -> output guard.
* `tests/api_checks.py`: 33 checks pass,
  including five complete test rows that match the offline pipelines within 1e-9 for both models and an
  injection attempt that is refused.

## 2. Packaging

`requirements.txt` pins every package; `.gitignore` covers caches, virtual environments, `chroma_store/` and
`logs/`; `.dockerignore` keeps the context small. The `Dockerfile` uses `python:3.12-slim`, `WORKDIR /app`,
installs requirements before copying code, installs CPU-only PyTorch and starts Uvicorn on 0.0.0.0:8000.
Docker: not available on this machine, stated in the verification log.

## 3. Release gates (`mlops/pipeline_gates.py`)

The real models pass all 10 gates (exit code 0). The deliberate failure fails 2 gates, the constant
`promo_used` column and the PR-AUC of a base-rate model, and exits with code 1.

The 5% floor can be changed through `--min-minority` because some outcomes are naturally rarer than 5%, and a fixed limit would reject a perfectly good model just because the event it predicts doesn't happen often (our cancel class is 6.54%, so it passes today).

## 4. Logging and monitoring

One JSON line per prediction in `logs/predictions.jsonl` with only timestamp, model version, endpoint,
prediction, confidence (cancellation probability, or top retrieval similarity for support) and latency. No
request body, question text, ids or keys. `mlops/monitoring.py` counts predictions and errors, the share
flagged in the last 100 cancellation calls (0.11) and latency.

| requests | P50 ms | P95 ms | P99 ms | mean ms |
|---|---|---|---|---|
| 200 | 69.15 | 299.38 | 524.33 | 98.63 |

Across 200 requests the average was 99 ms, but one customer in every hundred waited 524 ms or more (P99), and that slow tail is what people actually notice and complain about, while the average smooths it away.

## 5. Drift (`mlops/drift.py`)

Shifted copy: `distance_km` + 4 and heavy rain raised from 184 to 598 of 2,392 rows
(25%, seed 42). PSI uses 10 training-quantile bins (duplicate edges dropped; `bins_used` shows what remained).

Train vs test:

| feature | model_feature | ks_stat | ks_p | psi | bins_used | status |
|---|---|---|---|---|---|---|
| items | yes | 0.0080 | 0.9996 | 0.0009 | 7 | no drift |
| order_value_inr | yes | 0.0133 | 0.8861 | 0.0018 | 10 | no drift |
| distance_km | yes | 0.0142 | 0.8471 | 0.0025 | 10 | no drift |
| prep_time_min | not a model feature | 0.0144 | 0.8324 | 0.0025 | 10 | no drift |
| rider_load | yes | 0.0048 | 1.0000 | 0.0010 | 6 | no drift |
| promo_used | yes | 0.0080 | 0.9996 | 0.0003 | 2 | no drift |
| weather | yes |  |  | 0.0007 | 4 | no drift |

Train vs shifted test:

| feature | model_feature | ks_stat | ks_p | psi | bins_used | status |
|---|---|---|---|---|---|---|
| items | yes | 0.0080 | 0.9996 | 0.0009 | 7 | no drift |
| order_value_inr | yes | 0.0133 | 0.8861 | 0.0018 | 10 | no drift |
| distance_km | yes | 0.6178 | 0.0000 | 4.9036 | 10 | significant |
| prep_time_min | not a model feature | 0.0144 | 0.8324 | 0.0025 | 10 | no drift |
| rider_load | yes | 0.0048 | 1.0000 | 0.0010 | 6 | no drift |
| promo_used | yes | 0.0080 | 0.9996 | 0.0003 | 2 | no drift |
| weather | yes |  |  | 0.2326 | 4 | significant |

Nothing in the normal comparison is above 0.1. The shifted distance has PSI
4.90 and weather
0.23, both significant. `prep_time_min` is monitored even
though the model does not use it.

**Retraining rule:** We retrain on the latest data whenever any model feature goes above PSI 0.2, or two features stay between 0.1 and 0.2 for two weeks in a row, and the new model replaces the live one only after it passes every release gate; on normal test data every PSI stayed below 0.1, while the shifted copy pushed distance to 4.90 and weather to 0.23, which would trigger a retrain. If a column the model doesn't use drifts, such as prep_time_min, we look into what changed, but that alone is not a reason to retrain.

## 6. Responsible AI

### Fairness by city (threshold 0.11, test set)

| city | orders | actual_cancellations | selection_rate | tpr | fpr | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1622 | 0.4848 | 0.1402 | 0.1905 |
| Delhi | 450 | 25 | 0.1356 | 0.4800 | 0.1153 | 0.1967 |
| Hyderabad | 426 | 29 | 0.1526 | 0.6552 | 0.1159 | 0.2923 |
| Mumbai | 525 | 29 | 0.2019 | 0.6207 | 0.1774 | 0.1698 |
| Pune | 473 | 41 | 0.1480 | 0.5122 | 0.1134 | 0.3000 |

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.0663 |
| equal-opportunity difference (max - min TPR) | 0.1752 |
| selection ratio (lowest / highest selection rate) | 0.6714 **below 0.80** |

The model flags Mumbai orders most often (20.2%) and Delhi orders least often (13.6%). That's a demographic parity difference of 0.066 and a selection ratio of 0.67. Because 0.67 is below the 0.80 rule of thumb, the check raises a flag. The share of real cancellations caught (TPR) also varies, from 0.48 in Bengaluru and Delhi to 0.66 in Hyderabad, which gives an equal-opportunity difference of 0.175. These numbers need to be read carefully, though. Each city has only 25 to 41 actual cancellations in the test set. In Delhi, for example, catching or missing a single cancellation moves TPR by 4 points. So the TPR gaps could easily change with a different sample, and they aren't solid evidence that any city is treated unfairly yet. Part of the gap has a plain explanation: city is one of the model's inputs, and the mix of payment modes differs between cities. COD orders get cancelled much more often, so cities with more COD naturally get flagged more. The honest conclusion is that the flag deserves monitoring as more data comes in, not that bias has been proven.

**Proposed fix:** One possible fix is a separate threshold for each city, chosen on the training data: Bengaluru 0.09, Delhi 0.10, Hyderabad 0.10, Mumbai 0.13 and Pune 0.09. On the test set it barely helps fairness, with the equal-opportunity difference only moving from 0.175 to 0.170. It does lower the cost per 1,000 orders from 5443 to 5242. The trade-off is that the company would be deliberately treating customers differently based on their city. That decision would need a clear justification and a review. On top of that, each city's threshold is based on very few cancellations, so the thresholds themselves may not be stable. Given such a small fairness gain, I would collect more data first and revisit this before switching.

### Privacy

Every column or key in the eight data files:

| file | column | class | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | a unique key that points to one customer's single order |
| orders.csv | customer_id | direct identifier | a unique key that points to one person |
| orders.csv | restaurant_id | quasi-identifier | where someone ordered from; with time and city it narrows down a person |
| orders.csv | order_ts | quasi-identifier | exact time of an order; combined with city and restaurant it can single someone out |
| orders.csv | city | quasi-identifier | location; harmless alone, identifying in combination |
| orders.csv | items | non-identifying | basket size alone says nothing about who ordered |
| orders.csv | order_value_inr | quasi-identifier | unusual amounts (e.g. 39,937) can point to one order |
| orders.csv | distance_km | quasi-identifier | distance from a known restaurant hints at the home location |
| orders.csv | prep_time_min | non-identifying | kitchen time, about the restaurant not the person |
| orders.csv | rider_load | non-identifying | about the rider's queue, not the customer |
| orders.csv | weather | non-identifying | same for everyone in the city at that time |
| orders.csv | payment_mode | quasi-identifier | habit that slightly narrows a group (e.g. COD users) |
| orders.csv | promo_used | non-identifying | very common yes/no flag |
| orders.csv | delivery_time_min | non-identifying | outcome of the delivery, not a personal trait |
| orders.csv | cancelled | non-identifying | outcome flag |
| orders.csv | refund_issued | non-identifying | outcome flag |
| restaurants.csv | restaurant_id | non-identifying | identifies a business, not a person |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| customers.csv | customer_id | direct identifier | a unique key that points to one person |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders | quasi-identifier | behaviour profile; rare values stand out |
| customers.csv | avg_order_value_inr | quasi-identifier | spending profile; rare values stand out |
| customers.csv | promo_share | quasi-identifier | behaviour profile |
| customers.csv | late_night_share | quasi-identifier | reveals daily routine |
| interactions.csv | user_id | direct identifier | a unique key that points to one person |
| interactions.csv | restaurant_id | quasi-identifier | a set of rated restaurants is close to a fingerprint |
| interactions.csv | rating | quasi-identifier | personal opinions; together with restaurants they can re-identify someone |
| tickets.csv | ticket_id | direct identifier | points to one customer's complaint |
| tickets.csv | text | direct identifier | free text can contain names, phone numbers or addresses |
| tickets.csv | category | non-identifying | one of six labels |
| help_center.json | doc_id | non-identifying | public policy id |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | written test questions, no real customer |
| golden_set.json | expected_doc_id | non-identifying | policy id |
| anomaly_truth.csv | order_id | direct identifier | a unique key that points to one customer's order |

Counts: non-identifying 18, quasi-identifier 13, direct identifier 7.

Decision: the logs should keep no identifiers, not even pseudonymised ones. The data across our 8 files has 38 columns: 7 directly identify a person, 13 could identify someone when combined with other data, and 18 are non-identifying. The logs currently store only 6 fields: time, model version, endpoint, prediction, confidence and latency. These are all we need to watch the model's health. We can track volume, flag rates, confidence and speed without knowing who placed any order. Adding even a coded ID or a quasi-identifier like location would let someone link a log line back to a real customer. That adds privacy risk and creates a breach target, while making monitoring no better. Logs also tend to be kept longer and shared more widely than the main database. That's one more reason to keep them free of anything personal.

* **Pseudonymisation:** We replace names and other direct identifiers with a code, such as a keyed hash, so the data can only be traced back to a person by someone who also holds the separate key or lookup table.
* **Anonymisation:** We remove or change the data so thoroughly that no one could reasonably identify a person from it, even by combining it with other sources, and the change cannot be reversed.

### Human oversight

Three bands from the Stage 2 cost sweep (`experiments/cancel_threshold_sweep.csv`, out-of-fold shares) checked on
the test set:

| band | probability | orders_per_1000_oof | orders_per_1000_test | cancel_rate_in_band_test | action_cost_per_1000_inr |
|---|---|---|---|---|---|
| no action | [0.00, 0.11) | 838.8378 | 838.6288 | 0.0354 | 0.0000 |
| confirmation message | [0.11, 0.30) | 134.6154 | 128.7625 | 0.1494 | 0.0000 |
| human call | >= 0.30 | 26.5468 | 32.6087 | 0.5128 | 796.4047 |

The model's risk score sorts orders into three bands, and each band gets a response that fits its risk:

* **Below 0.11 (no action):** This covers 839 orders per 1,000, with a cancel rate of only 3.5%. 0.11 was the cheapest single threshold in our sweep, so it makes sense not to disturb these customers at all.
* **0.11 to 0.30 (confirmation message):** This covers 135 orders per 1,000, of which 14.9% cancel. These customers get an automatic in-app "Do you still want this order?" prompt. It costs almost nothing and may catch a change of mind before a rider is sent.
* **0.30 and above (human call):** This covers only 27 orders per 1,000, but more than half of them (51.3%) cancel. Here a person calls the customer. We assumed INR 30 per call; this figure is our own estimate, not from the brief. On that basis the calls add INR 796 per 1,000 orders. They are only worth it if they prevent at least 49% of the cancellations in this band. If calls turn out to save fewer than that, the band should fall back to the cheaper confirmation message.

## 7. Git history and README

Work is committed part by part on `main` with descriptive messages; unfinished experiments are not committed.
Code lives in modules (`src/`, `app/`, `guardrails/`, `mlops/`); scripts only call them. The README lists every
command in order with its one-line result, the tool choices and fallbacks, and how to run the API.
