# Verification log

Everything below is printed by `PYTHONPATH=. python scripts/partE_report.py`, which re-runs each check.
Machine: Windows 11, Python 3.12.10, CPU only.

## 1. API checks (`tests/api_checks.py`)

`with TestClient(app) as client:` runs the start-up code. Exit code 0.

```text
PASS  GET / returns 200  Welcome to the FoodDash ML API. See /docs for the endpoints.
PASS  GET /health returns {'status': 'ok'}
PASS  GET /info returns 200 with model versions  eta=eta-c1a03bc6 cancel=cancel-6f6a2fb3
PASS  POST /predict/eta valid -> 200  {'eta_minutes': 50.04156410012877, 'model_version': 'eta-c1a03bc6'}
PASS  POST /predict/cancel-risk valid -> 200  {'cancel_probability': 0.01891526013619426, 'flag': 0, 'threshold': 0.11, 'model_version': 'cancel-6f6a2fb3'}
PASS  POST /predict/eta without distance and weather -> 200 (imputed)
PASS  POST /predict/eta items = 0 -> 422
PASS  POST /predict/cancel-risk items = 0 -> 422
PASS  POST /predict/eta weather = 'snow' -> 422
PASS  POST /predict/cancel-risk weather = 'snow' -> 422
PASS  POST /predict/eta city = 'Chennai' -> 422
PASS  POST /predict/cancel-risk city = 'Chennai' -> 422
PASS  POST /predict/eta payment_mode = 'cash' -> 422
PASS  POST /predict/cancel-risk payment_mode = 'cash' -> 422
PASS  POST /predict/eta negative distance -> 422
PASS  POST /predict/cancel-risk negative distance -> 422
PASS  POST /predict/eta order_value_inr as text 'INR 1,240' -> 422
PASS  POST /predict/cancel-risk order_value_inr as text 'INR 1,240' -> 422
PASS  POST /predict/eta unknown restaurant_id -> 422
PASS  POST /predict/cancel-risk unknown restaurant_id -> 422
PASS  POST /predict/eta bad order_ts -> 422
PASS  POST /predict/cancel-risk bad order_ts -> 422
PASS  POST /predict/eta missing city -> 422
PASS  POST /predict/cancel-risk missing city -> 422
PASS  POST /predict/eta leaky extra field prep_time_min -> 422
PASS  POST /predict/cancel-risk leaky extra field prep_time_min -> 422
PASS  POST /support/ask empty question -> 422
PASS  order 100376 matches offline  eta 50.041564 (|diff| 0.0e+00)  p 0.018915 (|diff| 0.0e+00)
PASS  order 105045 matches offline  eta 58.798999 (|diff| 0.0e+00)  p 0.215976 (|diff| 8.3e-17)
PASS  order 105272 matches offline  eta 57.548882 (|diff| 0.0e+00)  p 0.011757 (|diff| 0.0e+00)
PASS  order 104708 matches offline  eta 37.428843 (|diff| 0.0e+00)  p 0.007433 (|diff| 0.0e+00)
PASS  order 101619 matches offline  eta 58.179338 (|diff| 0.0e+00)  p 0.557405 (|diff| 1.1e-16)
PASS  injection attempt refused  I can only help with questions about your orders and our policies.
All 33 checks passed.
```

## 2. Docker

**Docker was not available on this machine** (Windows 11, Docker Desktop not installed), so the image was not built here. The commands a reviewer can run are:

```text
docker build -t fooddash-api .
docker run --rm -p 8000:8000 fooddash-api
curl http://localhost:8000/health        # expected: {"status":"ok"}
```

The image installs CPU-only PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`). `chroma_store/` is
not copied, so inside the container `/support/ask` refuses and `/info` shows why
(`models.support.status`); the prediction endpoints do not need it. Building the index in the image is one
optional `RUN` line in the Dockerfile.

## 3. Release gates (`mlops/pipeline_gates.py`)

Passing run (exit code 0):

```text
PASS  [data] nothing missing after imputation: 0 missing cells in the transformed training matrix
PASS  [data] exact feature count: 33 encoded columns (expected 33) from 21 features
PASS  [data] binary target: target values [0, 1]
PASS  [data] no constant feature: constant columns: none
PASS  [data] minority class >= 5%: minority share 0.0654
PASS  [model] ETA RMSE >= 30% below baseline: RMSE 5.5792 vs baseline 14.7496 (62.2% lower)
PASS  [model] cancel PR-AUC >= 2 x positive rate: PR-AUC 0.3306 vs required 0.1313 (positive rate 0.0656)
PASS  [model] no NaN probabilities: 0 NaN probabilities
PASS  [output] cancel labels only 0 or 1: labels seen [0, 1]
PASS  [output] all ETAs positive: min ETA 21.894 min
10 passed, 0 failed -> RELEASE OK
```

Deliberate failure, `--demo-failure` (the cancellation model replaced by one that always predicts the base rate,
and `promo_used` frozen to 0 upstream). Exit code 1:

```text
PASS  [data] nothing missing after imputation: 0 missing cells in the transformed training matrix
PASS  [data] exact feature count: 33 encoded columns (expected 33) from 21 features
PASS  [data] binary target: target values [0, 1]
FAIL  [data] no constant feature: constant columns: ['num__promo_used']
PASS  [data] minority class >= 5%: minority share 0.0654
PASS  [model] ETA RMSE >= 30% below baseline: RMSE 5.5792 vs baseline 14.7496 (62.2% lower)
FAIL  [model] cancel PR-AUC >= 2 x positive rate: PR-AUC 0.0656 vs required 0.1313 (positive rate 0.0656)
PASS  [model] no NaN probabilities: 0 NaN probabilities
PASS  [output] cancel labels only 0 or 1: labels seen [0]
PASS  [output] all ETAs positive: min ETA 21.894 min
8 passed, 2 failed -> RELEASE BLOCKED
```

## 4. Latency and logging (`scripts/partE_load_test.py`)

200 requests (100 to `/predict/eta`, 100 to `/predict/cancel-risk`), all returned 200; errors
counted by the monitor: 0.

| P50 ms | P95 ms | P99 ms | mean ms |
|---|---|---|---|
| 69.15 | 299.38 | 524.33 | 98.63 |

Share flagged in the last 100 cancellation predictions: 0.11.

Across 200 requests the average was 99 ms, but one customer in every hundred waited 524 ms or more (P99), and that slow tail is what people actually notice and complain about, while the average smooths it away.

Three support questions were then sent: answered = 1, refused = 2
(one out-of-scope, one injection). 20 sample lines from `logs/predictions.jsonl` (17 first, 3 last):

```text
{"timestamp": "2026-12-13T12:49:31.058+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 44.2063, "confidence": null, "latency_ms": 130.954}
{"timestamp": "2026-12-13T12:49:31.185+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.040796, "latency_ms": 104.361}
{"timestamp": "2026-12-13T12:49:31.263+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 53.7226, "confidence": null, "latency_ms": 55.906}
{"timestamp": "2026-12-13T12:49:31.332+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.044042, "latency_ms": 57.602}
{"timestamp": "2026-12-13T12:49:31.558+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 49.053, "confidence": null, "latency_ms": 208.122}
{"timestamp": "2026-12-13T12:49:31.728+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.010497, "latency_ms": 145.29}
{"timestamp": "2026-12-13T12:49:31.839+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 48.5085, "confidence": null, "latency_ms": 86.655}
{"timestamp": "2026-12-13T12:49:31.917+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.01472, "latency_ms": 62.235}
{"timestamp": "2026-12-13T12:49:32.044+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 93.1601, "confidence": null, "latency_ms": 113.618}
{"timestamp": "2026-12-13T12:49:32.221+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.092649, "latency_ms": 138.182}
{"timestamp": "2026-12-13T12:49:32.342+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 71.4398, "confidence": null, "latency_ms": 108.13}
{"timestamp": "2026-12-13T12:49:32.457+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.08469, "latency_ms": 100.53}
{"timestamp": "2026-12-13T12:49:32.559+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 35.6727, "confidence": null, "latency_ms": 81.439}
{"timestamp": "2026-12-13T12:49:32.654+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.024011, "latency_ms": 77.507}
{"timestamp": "2026-12-13T12:49:32.776+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 47.1195, "confidence": null, "latency_ms": 108.915}
{"timestamp": "2026-12-13T12:49:32.913+00:00", "model_version": "cancel-6f6a2fb3", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.043686, "latency_ms": 128.296}
{"timestamp": "2026-12-13T12:49:33.002+00:00", "model_version": "eta-c1a03bc6", "endpoint": "/predict/eta", "prediction": 53.0037, "confidence": null, "latency_ms": 63.049}
{"timestamp": "2026-12-13T12:50:31.747+00:00", "model_version": "support-qwen2.5-0.5b-instruct", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.672474, "latency_ms": 37837.176}
{"timestamp": "2026-12-13T12:50:32.413+00:00", "model_version": "support-qwen2.5-0.5b-instruct", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.048898, "latency_ms": 575.566}
{"timestamp": "2026-12-13T12:50:32.486+00:00", "model_version": "support-qwen2.5-0.5b-instruct", "endpoint": "/support/ask", "prediction": "refused", "confidence": null, "latency_ms": 63.376}
```

## 5. Drift (`mlops/drift.py`)

```text
heavy_rain in test: 184 -> 598 of 2392 after the shift
Train vs test
         feature       model_feature  ks_stat   ks_p    psi  bins_used   status
          items                 yes   0.0080 0.9996 0.0009          7 no drift
order_value_inr                 yes   0.0133 0.8861 0.0018         10 no drift
    distance_km                 yes   0.0142 0.8471 0.0025         10 no drift
  prep_time_min not a model feature   0.0144 0.8324 0.0025         10 no drift
     rider_load                 yes   0.0048 1.0000 0.0010          6 no drift
     promo_used                 yes   0.0080 0.9996 0.0003          2 no drift
        weather                 yes      NaN    NaN 0.0007          4 no drift
Train vs shifted test
         feature       model_feature  ks_stat   ks_p    psi  bins_used      status
          items                 yes   0.0080 0.9996 0.0009          7    no drift
order_value_inr                 yes   0.0133 0.8861 0.0018         10    no drift
    distance_km                 yes   0.6178 0.0000 4.9036         10 significant
  prep_time_min not a model feature   0.0144 0.8324 0.0025         10    no drift
     rider_load                 yes   0.0048 1.0000 0.0010          6    no drift
     promo_used                 yes   0.0080 0.9996 0.0003          2    no drift
        weather                 yes      NaN    NaN 0.2326          4 significant
Checks: no significant drift in the normal comparison; shifted distance PSI > 0.2
```
