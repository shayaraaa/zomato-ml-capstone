"""Part E: run the API checks, release gates and drift check, then write the verification log, both model cards
and reports/partE_serving_and_responsible_ai.md.

Run after scripts/partE_load_test.py and scripts/partE_responsible_ai.py:
    PYTHONPATH=. python scripts/partE_report.py
"""
import json
import os
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from mlops.drift import compare, make_shifted
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLUMNS
from src.reporting import file_mb, md_table, write_report

PY = sys.executable
ENV = {**os.environ, "PYTHONPATH": ".", "PYTHONWARNINGS": "ignore", "TRANSFORMERS_VERBOSITY": "error",
       "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
NOISE = ("Loading weights", "Could not reach the Hub", "Warning: You are sending unauthenticated")


def run(args):
    p = subprocess.run([PY, *args], capture_output=True, text=True, env=ENV, encoding="utf-8")
    out = "\n".join(line for line in (p.stdout + p.stderr).splitlines()
                    if line.strip() and not line.startswith(NOISE))
    return p.returncode, out


def fence(text):
    return "```text\n" + text.strip() + "\n```"


# ---------------------------------------------------------------- run the checks
code_api, out_api = run(["tests/api_checks.py"])
assert code_api == 0, out_api
code_pass, out_pass = run(["mlops/pipeline_gates.py"])
code_fail, out_fail = run(["mlops/pipeline_gates.py", "--demo-failure"])
assert code_pass == 0 and code_fail == 1
code_drift, out_drift = run(["mlops/drift.py"])
assert code_drift == 0, out_drift
print("API checks:", out_api.splitlines()[-1])
print("Gates: pass run exit", code_pass, "| deliberate failure exit", code_fail)

load = json.load(open("experiments/partE/load_test.json"))
rai = json.load(open("experiments/partE/responsible_ai.json"))
lat = load["summary"]["latency"]
docker = shutil.which("docker")

train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
shifted, hr_target, hr_before = make_shifted(test)
normal, drifted = compare(train, test), compare(train, shifted)

eta_meta, cancel_meta = json.load(open("models/eta_meta.json")), json.load(open("models/cancel_meta.json"))
threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
final = pd.read_csv("experiments/experiment_log.csv").set_index("run_id").loc["FINAL"]
proba = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
flag = (proba >= threshold).astype(int)
c_prec, c_rec = precision_score(test.cancelled, flag), recall_score(test.cancelled, flag)
c_roc = roc_auc_score(test.cancelled, proba)
c_pr = average_precision_score(test.cancelled, proba)
assert abs(c_pr - cancel_meta["test_pr_auc"]) < 1e-12

# ---------------------------------------------------------------- my interpretation (own words)
# Numbers quoted in these paragraphs are checked against the computed values below, so a re-run that
# changes a number fails loudly instead of leaving stale text.
OWN_WORDS = {
    'E1': (
        'The 5% floor can be changed through `--min-minority` because some outcomes are naturally rarer than '
        "5%, and a fixed limit would reject a perfectly good model just because the event it predicts doesn't "
        'happen often (our cancel class is 6.54%, so it passes today).'
    ),
    'E2': (
        'Across 200 requests the average was {mean} ms, but one customer in every hundred waited {p99} ms or '
        'more (P99), and that slow tail is what people actually notice and complain about, while the average '
        'smooths it away.'
    ),
    'E3': (
        'We retrain on the latest data whenever any model feature goes above PSI 0.2, or two features stay '
        'between 0.1 and 0.2 for two weeks in a row, and the new model replaces the live one only after it '
        'passes every release gate; on normal test data every PSI stayed below 0.1, while the shifted copy '
        'pushed distance to 4.90 and weather to 0.23, which would trigger a retrain. If a column the model '
        "doesn't use drifts, such as prep_time_min, we look into what changed, but that alone is not a reason "
        'to retrain.'
    ),
    'E4': (
        "The model flags Mumbai orders most often (20.2%) and Delhi orders least often (13.6%). That's a "
        'demographic parity difference of 0.066 and a selection ratio of 0.67. Because 0.67 is below the 0.80 '
        'rule of thumb, the check raises a flag. The share of real cancellations caught (TPR) also varies, '
        'from 0.48 in Bengaluru and Delhi to 0.66 in Hyderabad, which gives an equal-opportunity difference '
        'of 0.175. These numbers need to be read carefully, though. Each city has only 25 to 41 actual '
        'cancellations in the test set. In Delhi, for example, catching or missing a single cancellation '
        "moves TPR by 4 points. So the TPR gaps could easily change with a different sample, and they aren't "
        'solid evidence that any city is treated unfairly yet. Part of the gap has a plain explanation: city '
        "is one of the model's inputs, and the mix of payment modes differs between cities. COD orders get "
        'cancelled much more often, so cities with more COD naturally get flagged more. The honest conclusion '
        'is that the flag deserves monitoring as more data comes in, not that bias has been proven.'
    ),
    'E5': (
        'One possible fix is a separate threshold for each city, chosen on the training data: Bengaluru 0.09, '
        'Delhi 0.10, Hyderabad 0.10, Mumbai 0.13 and Pune 0.09. On the test set it barely helps fairness, '
        'with the equal-opportunity difference only moving from 0.175 to 0.170. It does lower the cost per '
        '1,000 orders from 5443 to 5242. The trade-off is that the company would be deliberately treating '
        'customers differently based on their city. That decision would need a clear justification and a '
        "review. On top of that, each city's threshold is based on very few cancellations, so the thresholds "
        'themselves may not be stable. Given such a small fairness gain, I would collect more data first and '
        'revisit this before switching.'
    ),
    'E6': (
        'Decision: the logs should keep no identifiers, not even pseudonymised ones. The data across our 8 '
        'files has 38 columns: 7 directly identify a person, 13 could identify someone when combined with '
        'other data, and 18 are non-identifying. The logs currently store only 6 fields: time, model version, '
        "endpoint, prediction, confidence and latency. These are all we need to watch the model's health. We "
        'can track volume, flag rates, confidence and speed without knowing who placed any order. Adding even '
        'a coded ID or a quasi-identifier like location would let someone link a log line back to a real '
        'customer. That adds privacy risk and creates a breach target, while making monitoring no better. '
        "Logs also tend to be kept longer and shared more widely than the main database. That's one more "
        'reason to keep them free of anything personal.'
    ),
    'E7_pseudo': (
        'We replace names and other direct identifiers with a code, such as a keyed hash, so the data can '
        'only be traced back to a person by someone who also holds the separate key or lookup table.'
    ),
    'E7_anon': (
        'We remove or change the data so thoroughly that no one could reasonably identify a person from it, '
        'even by combining it with other sources, and the change cannot be reversed.'
    ),
    'E8_intro': (
        "The model's risk score sorts orders into three bands, and each band gets a response that fits its "
        'risk:'
    ),
    'E8_low': (
        'This covers 839 orders per 1,000, with a cancel rate of only 3.5%. 0.11 was the cheapest single '
        'threshold in our sweep, so it makes sense not to disturb these customers at all.'
    ),
    'E8_mid': (
        'This covers 135 orders per 1,000, of which 14.9% cancel. These customers get an automatic in-app "Do '
        'you still want this order?" prompt. It costs almost nothing and may catch a change of mind before a '
        'rider is sent.'
    ),
    'E8_high': (
        'This covers only 27 orders per 1,000, but more than half of them (51.3%) cancel. Here a person calls '
        'the customer. We assumed INR 30 per call; this figure is our own estimate, not from the brief. On '
        'that basis the calls add INR 796 per 1,000 orders. They are only worth it if they prevent at least '
        '49% of the cancellations in this band. If calls turn out to save fewer than that, the band should '
        'fall back to the cheaper confirmation message.'
    ),
}
import re
def _sentences(t):
    return [x for x in re.split(r'(?<=[.!?])\s+(?=[A-Z])', t) if x]
assert [len(_sentences(OWN_WORDS[k])) for k in ('E1', 'E2', 'E3', 'E7_pseudo', 'E7_anon')] == [1, 1, 2, 1, 1]
assert round(train.cancelled.mean() * 100, 2) == 6.54
# latency changes from run to run, so E2 takes its two numbers from this run's load test
OWN_WORDS['E2'] = OWN_WORDS['E2'].format(mean=f"{lat['mean_ms']:.0f}", p99=f"{lat['p99_ms']:.0f}")
assert load['n_requests'] == 200
assert (normal.psi < 0.1).all() and [round(drifted.set_index('feature').loc[f, 'psi'], 2) for f in ('distance_km', 'weather')] == [4.90, 0.23]
_f = pd.DataFrame(rai['fairness']).set_index('city'); _fs, _fx = rai['fairness_summary'], rai['fix_summary']
assert [round(_f.selection_rate[c] * 100, 1) for c in ('Mumbai', 'Delhi')] == [20.2, 13.6]
assert (round(_fs['demographic_parity_difference'], 3), round(_fs['selection_ratio'], 2), round(_fs['equal_opportunity_difference'], 3)) == (0.066, 0.67, 0.175)
assert [round(_f.tpr[c], 2) for c in ('Bengaluru', 'Delhi', 'Hyderabad')] == [0.48, 0.48, 0.66] and _f.tpr.idxmax() == 'Hyderabad'
assert (_f.actual_cancellations.min(), _f.actual_cancellations.max(), _f.actual_cancellations['Delhi']) == (25, 41, 25)
assert rai['fix_thresholds'] == {'Bengaluru': 0.09, 'Delhi': 0.1, 'Hyderabad': 0.1, 'Mumbai': 0.13, 'Pune': 0.09}
assert round(_fx['equal_opportunity_difference'], 3) == 0.170 and (round(rai['cost_base']), round(rai['cost_fix'])) == (5443, 5242)
_pc = pd.DataFrame(rai['privacy'])['class'].value_counts()
assert (len(rai['privacy']), _pc['direct identifier'], _pc['quasi-identifier'], _pc['non-identifying']) == (38, 7, 13, 18)
_b = pd.DataFrame(rai['bands']).set_index('band')
assert [round(x) for x in _b.orders_per_1000_oof] == [839, 135, 27]
assert [round(x * 100, 1) for x in _b.cancel_rate_in_band_test] == [3.5, 14.9, 51.3]
assert round(_b.action_cost_per_1000_inr['human call']) == 796 and round(rai['break_even_save_rate'] * 100) == 49 and rai['call_cost'] == 30

# ---------------------------------------------------------------- verification log
answered = [s for s in load["support"] if not s["refused"]]
docker_text = (f"Docker found at `{docker}`; run the commands below and paste the `/health` result." if docker else
               "**Docker was not available on this machine** (Windows 11, Docker Desktop not installed), so the image "
               "was not built here. The commands a reviewer can run are:")
verification = f"""# Verification log

Everything below is printed by `PYTHONPATH=. python scripts/partE_report.py`, which re-runs each check.
Machine: Windows 11, Python {sys.version.split()[0]}, CPU only.

## 1. API checks (`tests/api_checks.py`)

`with TestClient(app) as client:` runs the start-up code. Exit code {code_api}.

{fence(out_api)}

## 2. Docker

{docker_text}

```text
docker build -t fooddash-api .
docker run --rm -p 8000:8000 fooddash-api
curl http://localhost:8000/health        # expected: {{"status":"ok"}}
```

The image installs CPU-only PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`). `chroma_store/` is
not copied, so inside the container `/support/ask` refuses and `/info` shows why
(`models.support.status`); the prediction endpoints do not need it. Building the index in the image is one
optional `RUN` line in the Dockerfile.

## 3. Release gates (`mlops/pipeline_gates.py`)

Passing run (exit code {code_pass}):

{fence(out_pass)}

Deliberate failure, `--demo-failure` (the cancellation model replaced by one that always predicts the base rate,
and `promo_used` frozen to 0 upstream). Exit code {code_fail}:

{fence(out_fail)}

## 4. Latency and logging (`scripts/partE_load_test.py`)

{load['n_requests']} requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`), all returned 200; errors
counted by the monitor: {load['summary']['errors']}.

| P50 ms | P95 ms | P99 ms | mean ms |
|---|---|---|---|
| {lat['p50_ms']:.2f} | {lat['p95_ms']:.2f} | {lat['p99_ms']:.2f} | {lat['mean_ms']:.2f} |

Share flagged in the last 100 cancellation predictions: {load['summary']['flagged_share_last_100_cancel']:.2f}.

{OWN_WORDS["E2"]}

Three support questions were then sent: answered = {len(answered)}, refused = {len(load['support']) - len(answered)}
(one out-of-scope, one injection). 20 sample lines from `logs/predictions.jsonl` (17 first, 3 last):

{fence(chr(10).join(load['sample_log_lines']))}

## 5. Drift (`mlops/drift.py`)

{fence(out_drift)}
"""
write_report("docs/verification_log.md", verification)

# ---------------------------------------------------------------- model cards
eta_seg = pd.DataFrame(rai["eta_segments"])
cancel_seg = pd.DataFrame(rai["cancel_segments"])
card_eta = f"""# Model card: delivery-time estimate (ETA)

* **Model:** Lasso regression (alpha {eta_meta['params']['alpha']:.5f}) after `build_features`, median imputation,
  scaling and one-hot encoding. Version `{eta_meta['version']}`, file `models/eta_pipeline.joblib`
  ({file_mb('models/eta_pipeline.joblib'):.3f} MB). Served at `POST /predict/eta`.
* **Intended use:** the minutes shown to a customer when they place an order, and planning rider capacity.
  Not for judging riders or restaurants, and not for orders outside the five cities.
* **Inputs:** {', '.join(RAW_INPUT_COLUMNS)}. `prep_time_min` is deliberately excluded (known only after cooking).

## Training data

`data/train.csv`: {len(train):,} cleaned orders from Jan-Apr 2026 in five cities (synthetic, generator seed 2026),
80/20 stratified split with seed 42. Data version (SHA-256 of train.csv) `{eta_meta['data_version'][:16]}...`.
Features: {len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical.

## Metrics (test set, {len(test):,} orders, used once)

| metric | value |
|---|---|
| RMSE (min) | {final.test_rmse:.4f} |
| MAE (min) | {final.test_mae:.4f} |
| R2 | {final.test_r2:.4f} |
| Baseline RMSE (always the training mean) | {eta_meta['baseline_test_rmse']:.4f} |

By segment (mean error = predicted minus actual; negative means the ETA was too short):

{md_table(eta_seg)}

## Limitations

* Pune has the highest error (RMSE {eta_seg.set_index('segment').loc['city = Pune', 'rmse']:.2f}). Orders with
  missing weather are under-estimated by {abs(eta_seg.set_index('segment').loc['weather = missing', 'mean_error']):.1f}
  min on average, but there are only {int(eta_seg.set_index('segment').loc['weather = missing', 'orders'])} of them.
* A missing distance is filled with the training median, so those ETAs are much less accurate (Part B).
* Linear model: it cannot learn interactions we did not build by hand.
* Synthetic data; real traffic, festivals and new cities are not represented.

## Ethics

An ETA that is regularly too short in one area makes those customers wait longer than promised. Errors by city
are reviewed with each retrain. The model never sees customer identity.
"""
write_report("docs/model_card_eta.md", card_eta)

fair = pd.DataFrame(rai["fairness"])
card_cancel = f"""# Model card: cancellation risk

* **Model:** logistic regression after `build_features`, imputation, scaling and one-hot encoding; flag when the
  probability is at least {threshold} (chosen on out-of-fold training costs: missed cancellation INR 120,
  false alarm INR 15). Version `{cancel_meta['version']}`, file `models/cancel_pipeline.joblib`
  ({file_mb('models/cancel_pipeline.joblib'):.3f} MB). Served at `POST /predict/cancel-risk`.
* **Intended use:** decide which orders get a confirmation message or a call from support before the order is
  dispatched. Not for refusing service, blocking payment methods or rating customers.
* **Inputs:** the same request fields as the ETA model.

## Training data

`data/train.csv`: {len(train):,} orders, {int(train.cancelled.sum())} cancelled ({train.cancelled.mean():.2%}).

## Metrics (test set, {len(test):,} orders, {int(test.cancelled.sum())} cancellations)

| metric | value |
|---|---|
| PR-AUC | {c_pr:.4f} (no-skill {test.cancelled.mean():.4f}) |
| ROC-AUC | {c_roc:.4f} |
| Precision at {threshold} | {c_prec:.4f} |
| Recall at {threshold} | {c_rec:.4f} |
| Share flagged | {flag.mean():.4f} |

By segment:

{md_table(cancel_seg)}

Fairness by city at the threshold (more in the Part E report):

{md_table(fair)}

## Limitations

* Weak signal: most flagged orders are not cancelled (precision {c_prec:.2f}).
* Each city has only 25-41 test cancellations, so per-city numbers move a lot with a few orders.
* Payment mode is a strong input; COD customers are flagged more often.

## Ethics

A flag must only lead to a helpful action (a message or a call), never to a penalty, because the model is wrong
more often than right on flagged orders and the flags fall unevenly across cities (selection ratio
{rai['fairness_summary']['selection_ratio']:.2f}).
"""
write_report("docs/model_card_cancel_risk.md", card_cancel)

# ---------------------------------------------------------------- Part E report
priv = pd.DataFrame(rai["privacy"])
bands = pd.DataFrame(rai["bands"])
fs, fx = rai["fairness_summary"], rai["fix_summary"]
fix_th = ", ".join(f"{k} {v:.2f}" for k, v in rai["fix_thresholds"].items())
n_drift = normal.round(4)
d_drift = drifted.round(4)
report = f"""# Part E: Serving and responsible AI

All numbers below come from `scripts/partE_load_test.py`, `scripts/partE_responsible_ai.py` and
`scripts/partE_report.py` (which re-runs `tests/api_checks.py`, `mlops/pipeline_gates.py` and `mlops/drift.py`).
Full outputs are in `docs/verification_log.md`.

## 1. API (`app/main.py`)

| endpoint | returns |
|---|---|
| `GET /` | welcome message |
| `GET /health` | `{{"status": "ok"}}` |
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
* `/support/ask` runs input guard -> similarity threshold ({json.load(open('models/rag_threshold.json'))['threshold']})
  -> retrieval ({json.load(open('models/rag_retriever.json'))['method']}) and generation -> output guard.
* `tests/api_checks.py`: {out_api.splitlines()[-1].replace('All ', '').replace(' checks passed.', '')} checks pass,
  including five complete test rows that match the offline pipelines within 1e-9 for both models and an
  injection attempt that is refused.

## 2. Packaging

`requirements.txt` pins every package; `.gitignore` covers caches, virtual environments, `chroma_store/` and
`logs/`; `.dockerignore` keeps the context small. The `Dockerfile` uses `python:3.12-slim`, `WORKDIR /app`,
installs requirements before copying code, installs CPU-only PyTorch and starts Uvicorn on 0.0.0.0:8000.
Docker: {'available' if docker else 'not available on this machine, stated in the verification log'}.

## 3. Release gates (`mlops/pipeline_gates.py`)

The real models pass all 10 gates (exit code {code_pass}). The deliberate failure fails 2 gates, the constant
`promo_used` column and the PR-AUC of a base-rate model, and exits with code {code_fail}.

{OWN_WORDS["E1"]}

## 4. Logging and monitoring

One JSON line per prediction in `logs/predictions.jsonl` with only timestamp, model version, endpoint,
prediction, confidence (cancellation probability, or top retrieval similarity for support) and latency. No
request body, question text, ids or keys. `mlops/monitoring.py` counts predictions and errors, the share
flagged in the last 100 cancellation calls ({load['summary']['flagged_share_last_100_cancel']:.2f}) and latency.

| requests | P50 ms | P95 ms | P99 ms | mean ms |
|---|---|---|---|---|
| {load['n_requests']} | {lat['p50_ms']:.2f} | {lat['p95_ms']:.2f} | {lat['p99_ms']:.2f} | {lat['mean_ms']:.2f} |

{OWN_WORDS["E2"]}

## 5. Drift (`mlops/drift.py`)

Shifted copy: `distance_km` + 4 and heavy rain raised from {hr_before} to {hr_target} of {len(test):,} rows
(25%, seed 42). PSI uses 10 training-quantile bins (duplicate edges dropped; `bins_used` shows what remained).

Train vs test:

{md_table(n_drift)}

Train vs shifted test:

{md_table(d_drift)}

Nothing in the normal comparison is above 0.1. The shifted distance has PSI
{drifted.set_index('feature').loc['distance_km', 'psi']:.2f} and weather
{drifted.set_index('feature').loc['weather', 'psi']:.2f}, both significant. `prep_time_min` is monitored even
though the model does not use it.

**Retraining rule:** {OWN_WORDS["E3"]}

## 6. Responsible AI

### Fairness by city (threshold {threshold}, test set)

{md_table(fair)}

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | {fs['demographic_parity_difference']:.4f} |
| equal-opportunity difference (max - min TPR) | {fs['equal_opportunity_difference']:.4f} |
| selection ratio (lowest / highest selection rate) | {fs['selection_ratio']:.4f} {'**below 0.80**' if fs['selection_ratio_below_0_80'] else ''} |

{OWN_WORDS["E4"]}

**Proposed fix:** {OWN_WORDS["E5"]}

### Privacy

Every column or key in the eight data files:

{md_table(priv)}

Counts: {', '.join(f"{k} {v}" for k, v in priv['class'].value_counts().items())}.

{OWN_WORDS["E6"]}

* **Pseudonymisation:** {OWN_WORDS["E7_pseudo"]}
* **Anonymisation:** {OWN_WORDS["E7_anon"]}

### Human oversight

Three bands from the Stage 2 cost sweep (`experiments/cancel_threshold_sweep.csv`, out-of-fold shares) checked on
the test set:

{md_table(bands)}

{OWN_WORDS["E8_intro"]}

* **Below {threshold} (no action):** {OWN_WORDS["E8_low"]}
* **{threshold} to {rai['high_band']:.2f} (confirmation message):** {OWN_WORDS["E8_mid"]}
* **{rai['high_band']:.2f} and above (human call):** {OWN_WORDS["E8_high"]}

## 7. Git history and README

Work is committed part by part on `main` with descriptive messages; unfinished experiments are not committed.
Code lives in modules (`src/`, `app/`, `guardrails/`, `mlops/`); scripts only call them. The README lists every
command in order with its one-line result, the tool choices and fallbacks, and how to run the API.
"""
write_report("reports/partE_serving_and_responsible_ai.md", report)
