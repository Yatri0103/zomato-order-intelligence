# Verification log

Every block below is pasted from a run of the commands shown (run from the repository root with `PYTHONPATH=.`).

## 1. API checks - `python tests/api_checks.py` (exit status 0)
```
GET / -> 200
GET /health -> 200 {'status': 'ok'}
GET /info -> 200
both saved pipelines start with the build_features step
row 0: API eta 50.133675672 == offline 50.133675672; API p 0.017557443 == offline 0.017557443 (|diff| < 1e-9)
row 1: API eta 58.970476202 == offline 58.970476202; API p 0.258521358 == offline 0.258521358 (|diff| < 1e-9)
row 2: API eta 57.519952313 == offline 57.519952313; API p 0.006788581 == offline 0.006788581 (|diff| < 1e-9)
row 3: API eta 37.318870040 == offline 37.318870040; API p 0.004898525 == offline 0.004898525 (|diff| < 1e-9)
row 4: API eta 58.057134121 == offline 58.057134121; API p 0.485821667 == offline 0.485821667 (|diff| < 1e-9)
invalid body (items = 0) -> 422
invalid weather ('snow') -> 422
POST /support/ask (policy question) -> 200 refused = False
injection attempt to /support/ask -> refused = True | answer: I can't help with that request.
ALL API CHECKS PASSED
```

## 2. Release gates - passing run - `python mlops/pipeline_gates.py` (exit status 0)
```
DATA GATE: PASS
   - all data-quality checks passed (no missing after imputation, 32 features, binary target, no constant feature, minority share ok)
MODEL GATE: PASS
   - ETA RMSE 5.581 vs baseline 14.750 (62.2% lower); cancel PR-AUC 0.333 >= 2 x 0.066; no NaN probabilities
OUTPUT GATE: PASS
   - cancel-risk labels are only 0/1; all ETA predictions are positive
RESULT: ALL GATES PASSED
```

## 3. Release gates - deliberately failing run (copy of `data/train.csv` in which `distance_km` is constant) - `python mlops/pipeline_gates.py --train-path train_with_constant_distance.csv` (exit status 1)
```
DATA GATE: FAIL
   - feature count 30 != expected 32
   - constant feature column(s): ['num__distance_km']
MODEL GATE: PASS
   - ETA RMSE 5.581 vs baseline 14.750 (62.2% lower); cancel PR-AUC 0.333 >= 2 x 0.066; no NaN probabilities
OUTPUT GATE: PASS
   - cancel-risk labels are only 0/1; all ETA predictions are positive
RESULT: RELEASE BLOCKED
```

## 4. Latency from 200 simulated requests through the test client (mix of /predict/eta, /predict/cancel-risk and /support/ask)
| percentile | latency (ms) |
|---|---|
| P50 | 17.373 |
| P95 | 29.046 |
| P99 | 42.832 |

Counter: 200 predictions, 0 errors. Gauge: share of the last 100 cancel-risk predictions flagged = 0.16.

## 5. Twenty sample lines of `logs/predictions.jsonl` (the file itself is git-ignored)
```
{"timestamp": "2026-12-17T11:41:59.147+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 50.134, "confidence": 0.8887, "latency_ms": 141.714}
{"timestamp": "2026-12-17T11:41:59.183+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9824, "latency_ms": 27.741}
{"timestamp": "2026-12-17T11:41:59.295+00:00", "model_version": "support-assistant-v1", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.2985, "latency_ms": 100.869}
{"timestamp": "2026-12-17T11:41:59.325+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 58.97, "confidence": 0.9054, "latency_ms": 20.472}
{"timestamp": "2026-12-17T11:41:59.350+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.7415, "latency_ms": 17.78}
{"timestamp": "2026-12-17T11:41:59.356+00:00", "model_version": "support-assistant-v1", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.0, "latency_ms": 0.914}
{"timestamp": "2026-12-17T11:41:59.383+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 57.52, "confidence": 0.903, "latency_ms": 19.674}
{"timestamp": "2026-12-17T11:41:59.406+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9932, "latency_ms": 17.52}
{"timestamp": "2026-12-17T11:41:59.424+00:00", "model_version": "support-assistant-v1", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.4682, "latency_ms": 11.378}
{"timestamp": "2026-12-17T11:41:59.450+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 37.319, "confidence": 0.8504, "latency_ms": 20.084}
{"timestamp": "2026-12-17T11:41:59.475+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9951, "latency_ms": 19.478}
{"timestamp": "2026-12-17T11:41:59.493+00:00", "model_version": "support-assistant-v1", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.3473, "latency_ms": 11.724}
{"timestamp": "2026-12-17T11:41:59.532+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 58.057, "confidence": 0.9039, "latency_ms": 32.592}
{"timestamp": "2026-12-17T11:41:59.559+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.5142, "latency_ms": 19.386}
{"timestamp": "2026-12-17T11:41:59.576+00:00", "model_version": "support-assistant-v1", "endpoint": "/support/ask", "prediction": "answered", "confidence": 0.2985, "latency_ms": 11.446}
{"timestamp": "2026-12-17T11:41:59.605+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 50.813, "confidence": 0.8902, "latency_ms": 22.58}
{"timestamp": "2026-12-17T11:41:59.640+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9818, "latency_ms": 27.865}
{"timestamp": "2026-12-17T11:41:59.648+00:00", "model_version": "support-assistant-v1", "endpoint": "/support/ask", "prediction": "refused", "confidence": 0.0, "latency_ms": 0.957}
{"timestamp": "2026-12-17T11:41:59.678+00:00", "model_version": "eta_pipeline-73ba1fd2", "endpoint": "/predict/eta", "prediction": 77.95, "confidence": 0.9284, "latency_ms": 20.175}
{"timestamp": "2026-12-17T11:41:59.701+00:00", "model_version": "cancel_pipeline-33eac09c", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.8669, "latency_ms": 18.157}
```

## 6. Docker
```
$ docker info
docker command not found
(exit status 127)

Docker could not be used in the environment that produced this log (the Docker daemon is not available), so the image build and run were NOT executed here. The Dockerfile is therefore to be graded by reading it. The same API was run locally with Uvicorn instead: see the API check output above (`GET /health` returned 200 with `{"status": "ok"}`). Inside a container the Chroma store is absent (git-ignored), so `/support/ask` would answer with the refusal string and `refused: true`, unless `scripts/partD_build_index.py` is run first.
```
