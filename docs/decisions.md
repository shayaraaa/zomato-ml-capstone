# Decisions and risk register

Each decision has its context, the decision itself and its consequence. Numbers come from the part scripts and
reports linked in each entry.

## D1. Drop `prep_time_min`, keep `rider_load` (Part B, used again in Part E)

* **Context:** `prep_time_min` correlates 0.37 with delivery time (Part A), but the real kitchen time is only known
  once the food is ready, after the ETA has been promised. `rider_load` is known to the dispatcher when the order
  is placed.
* **Decision:** train without `prep_time_min` (use the restaurant's `avg_prep_min` instead) and keep `rider_load`.
  The API schema forbids extra fields, so a request that sends `prep_time_min` gets a 422.
* **Consequence:** the ETA model is a little less accurate than a leaky one could look offline, but its test RMSE
  (5.58 min, 62% below the 14.75 baseline) is what it will really get in production.

## D2. Lasso for ETA and plain logistic regression for cancellation risk

* **Context:** random forest and XGBoost were tried for both tasks (`experiments/experiment_log.csv`,
  `reports/partB_cancel_risk.md`). For ETA they were not better than Lasso on validation; for cancellation the
  five approaches were within one standard deviation of each other in cross-validated PR-AUC.
* **Decision:** ship the simplest model that is as good as the others: Lasso (ETA) and logistic regression with
  threshold 0.11 chosen on out-of-fold costs (cancellation). The neural challenger (Part B Stage 3) was not shipped.
* **Consequence:** both models are tiny (under 0.01 MB), fast (P50 about 70 ms per API call including feature
  building) and explainable through their coefficients. We give up a possible small gain from tuned trees.

## D3. Load the LLM lazily and keep the support assistant optional

* **Context:** the brief asks for models to load once at start-up. The prediction models are kilobytes, but the
  local LLM is about 1 GB and slows start-up; inside a container it may also not be downloadable.
* **Decision:** ETA and cancellation pipelines, the threshold, the embedding model and the Chroma index load
  once at start-up. The LLM loads once, on the first question that passes the guards, and stays in memory.
  If the index or embedding model is missing, `/support/ask` refuses and `/info` shows the reason.
* **Consequence:** the API starts in seconds and the prediction endpoints never depend on the assistant. The first
  answered question is slow (about 38 s on this laptop); later ones are faster.

## D4. Logs hold no identifiers at all

* **Context:** monitoring needs counts, flags and latency, not who placed an order.
* **Decision:** each log line holds only timestamp, model version, endpoint, prediction, confidence and latency.
  No order id, customer id, question text or request body is written, not even pseudonymised.
* **Consequence:** a single bad prediction cannot be traced back to its request from the log. If that becomes
  necessary, a keyed hash of `order_id` (key stored outside the logs) can be added later.

## Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Input drift (new city, longer distances, monsoon) makes ETAs too optimistic | Medium | High | `mlops/drift.py` weekly; retrain rule in the Part E report | ML engineer |
| R2 | Cancellation flags fall unevenly across cities (selection ratio 0.67 < 0.80) | High | Medium | Per-city review each month; flags only trigger messages or calls, never penalties | Product + ML |
| R3 | Support assistant states a wrong policy (e.g. says cash is allowed above INR 3,000) | Medium | High | Similarity threshold, grounding prompt, show sources, human escalation for money questions | Support lead |
| R4 | Prompt injection gets past both guard levels (4 of 10 test attacks did) | Medium | Medium | The assistant has no tools that move money; add new attack phrasings to the level-2 examples | ML engineer |
| R5 | Personal data leaks through logs or answers | Low | High | No identifiers in logs (D4); output guard masks emails, cards and phone numbers | Engineering |
| R6 | A broken model is released | Low | High | `mlops/pipeline_gates.py` blocks the release on any failed gate | ML engineer |
