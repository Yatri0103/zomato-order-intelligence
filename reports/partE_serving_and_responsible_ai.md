# Part E - Serving, MLOps, monitoring and responsible AI

All figures come from `scripts/partE_serving.py`; verbatim outputs are in `docs/verification_log.md`.

## 1. API

`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Request bodies are validated with Pydantic (items >= 1, weather in {clear, rain, heavy_rain}, city and payment mode restricted to their allowed values). Models are loaded once at start-up. Both saved pipelines start with `build_features` through `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so the training restaurant frequency counts live inside the pipeline and serving cannot drift from training. `tests/api_checks.py` asserts: every endpoint returns 200 for valid input, `items = 0` returns 422, API and offline ETA / cancel probability agree to within 1e-9 for five test rows without missing model inputs, and an injection attempt to `/support/ask` is refused (exit status 0; output in the verification log).

## 2. Packaging

`requirements.txt` pins every imported package (and the CPU PyTorch index), `.gitignore` excludes `__pycache__/`, virtual environments, `chroma_store/` and `logs/predictions.jsonl`, `.dockerignore` keeps data and logs out of the image, and the `Dockerfile` starts from `python:3.12-slim`, sets `/app`, copies and installs requirements before copying the code (dependency layer cached) and starts Uvicorn on `0.0.0.0:8000`. Docker evidence or the statement that Docker was unavailable is in the verification log.

## 3. Release gates

`mlops/pipeline_gates.py` implements a data-quality gate (no missing after imputation, exactly 32 features, binary target, no constant feature, minority share at least 5%), a model gate (ETA test RMSE at least 30% below baseline, cancel PR-AUC at least twice the positive rate, no NaN probabilities) and an output gate (cancel labels only 0/1, ETA predictions positive); it exits non-zero on failure. Passing run:

```
DATA GATE: PASS
   - all data-quality checks passed (no missing after imputation, 32 features, binary target, no constant feature, minority share ok)
MODEL GATE: PASS
   - ETA RMSE 5.581 vs baseline 14.750 (62.2% lower); cancel PR-AUC 0.333 >= 2 x 0.066; no NaN probabilities
OUTPUT GATE: PASS
   - cancel-risk labels are only 0/1; all ETA predictions are positive
RESULT: ALL GATES PASSED
```

Failing run (constant `distance_km`), exit status 1:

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

The 5 percent minority-share limit is configurable (`--min-minority-share`) and is relaxed for a naturally rare event because a genuinely rare outcome (here 6.5%, in other products below 1%) is not a data defect and forcing a fixed minimum would block valid releases.

## 4. Structured logging and metrics

Every prediction writes one JSON line (timestamp, model version, endpoint, prediction, confidence, latency in ms) to `logs/predictions.jsonl`; never the request body, personal data or keys (asserted: each of the 200 lines has exactly these six keys). `mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution. 200 simulated requests:

| percentile | latency (ms) |
|---|---|
| P50 | 17.373 |
| P95 | 29.046 |
| P99 | 42.832 |

Counter: 200 predictions, 0 errors; gauge 0.16. The P99 matters more than the average because the slowest 1% of requests are what a customer notices at peak load and what breaches a latency promise, while the average hides them. Twenty sample log lines are pasted in the verification log.

## 5. Drift detection

Reference = `data/train.csv`. PSI uses 10 bins whose edges are the reference quantiles (duplicate edges dropped, 1e-4 added to empty bins); the bin count actually used is shown. Weather PSI is over clear, rain, heavy_rain and missing (missing weather: 193 of 9,568 reference rows and 46 of 2,392 test rows). `prep_time_min` is monitored as a data input but is not a model feature. Shifted copy: `distance_km` + 4 and rows relabelled `heavy_rain` (random, seed 42) so that it is exactly 25% of rows (184 of 2,392 before, 598 after, 414 rows relabelled).

### (a) train vs test

| input | model feature? | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0025 | no drift |
| prep_time_min | no (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes | 4 |  |  | 0.0007 | no drift |

### (b) train vs shifted test

| input | model feature? | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.9036 | significant drift |
| prep_time_min | no (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes | 4 |  |  | 0.2326 | significant drift |

Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. The unshifted comparison has no PSI above 0.2 and the shifted copy shows significant drift for `distance_km` (asserted in the script).

**Retraining rule:** retrain and re-run the release gates when PSI exceeds 0.2 on any model feature for two consecutive weekly checks, or when the monthly ETA RMSE (or cancel-risk PR-AUC) on freshly labelled orders worsens by more than 10% against the release figure. A 0.1 to 0.2 PSI only opens an investigation.

## 6. Responsible AI

### (i) Fairness by city (test set, threshold 0.13)

| city | orders | actual cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.135 | 0.424 | 0.115 | 0.200 |
| Delhi | 450 | 25 | 0.113 | 0.480 | 0.092 | 0.235 |
| Hyderabad | 426 | 29 | 0.136 | 0.655 | 0.098 | 0.328 |
| Mumbai | 525 | 29 | 0.173 | 0.655 | 0.145 | 0.209 |
| Pune | 473 | 41 | 0.112 | 0.512 | 0.074 | 0.396 |

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.061 |
| equal-opportunity difference (max - min true-positive rate) | 0.231 |
| selection ratio (lowest / highest selection rate) | 0.646 |

The selection ratio is 0.65, below the 0.80 flag level; demographic parity difference 0.061, equal-opportunity difference 0.231. A chi-square test of selection rate by city gives p = 0.032 (a difference larger than sampling noise alone would usually produce). Each city has only about 31 actual cancellations in the test set, so a true-positive rate near 0.5 has a 95% interval of roughly +/- 0.17; the equal-opportunity difference of 0.231 is within that uncertainty. The data generator has no direct city effect on cancellation, so any gap in selection rate comes from differences in the order mix per city (distance, weather, payment mode) or from noise. These numbers are a monitoring baseline, not proof of fairness or unfairness.

**Mitigation:** choose a separate threshold per city so that selection rates (or true-positive rates) match. Trade-off: it equalises one measure but raises total cost (thresholds are no longer cost-optimal everywhere), can worsen another fairness measure, and with so few positives per city the per-city thresholds would themselves be noisy.

### (ii) Privacy

| file | column / key | class | decision and reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | record locator that links to a person's order; never log it |
| orders.csv | customer_id | direct identifier | identifies a customer; excluded from models and logs |
| orders.csv | restaurant_id | non-identifying | business entity, not a person |
| orders.csv | order_ts | quasi-identifier | exact time plus city can single out an order; reduce to hour in features |
| orders.csv | city | quasi-identifier | coarse location; combines with time and value |
| orders.csv | items | non-identifying | basket size |
| orders.csv | order_value_inr | quasi-identifier | unusual baskets are recognisable |
| orders.csv | distance_km | quasi-identifier | reveals roughly where the customer lives |
| orders.csv | prep_time_min | non-identifying | kitchen process measure |
| orders.csv | rider_load | non-identifying | operational state |
| orders.csv | weather | non-identifying | environmental condition |
| orders.csv | payment_mode | non-identifying | category shared by many customers |
| orders.csv | promo_used | non-identifying | binary flag |
| orders.csv | delivery_time_min | non-identifying | outcome measure |
| orders.csv | cancelled | non-identifying | outcome label |
| orders.csv | refund_issued | non-identifying | outcome flag |
| customers.csv | customer_id | direct identifier | identifies a customer |
| customers.csv | city | quasi-identifier | coarse location |
| customers.csv | monthly_orders | quasi-identifier | behavioural fingerprint |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural fingerprint |
| customers.csv | promo_share | quasi-identifier | behavioural fingerprint |
| customers.csv | late_night_share | quasi-identifier | behavioural fingerprint, sensitive habits |
| restaurants.csv | restaurant_id | non-identifying | restaurant attribute, not personal data |
| restaurants.csv | cuisine | non-identifying | restaurant attribute, not personal data |
| restaurants.csv | rating | non-identifying | restaurant attribute, not personal data |
| restaurants.csv | avg_prep_min | non-identifying | restaurant attribute, not personal data |
| restaurants.csv | price_tier | non-identifying | restaurant attribute, not personal data |
| anomaly_truth.csv | order_id | direct identifier | evaluation labels only; keep out of any served system |
| interactions.csv | user_id | direct identifier | panel user id; ratings can be linked back to a person |
| interactions.csv | restaurant_id | non-identifying | business entity |
| interactions.csv | rating | quasi-identifier | a taste profile of ratings can re-identify a user |
| tickets.csv | ticket_id | direct identifier | record locator for a person's complaint |
| tickets.csv | text | quasi-identifier | free text can contain names, phone numbers or addresses; mask before storing |
| tickets.csv | category | non-identifying | label |
| help_center.json | doc_id | non-identifying | public policy identifier |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic evaluation question |
| golden_set.json | expected_doc_id | non-identifying | policy identifier |

**Prediction logs:** store *no identifiers at all* (decision DR-4). Pseudonymisation replaces an identifier with a consistent token that can be linked back with a key, so the data stay personal data; anonymisation removes identifiers irreversibly so a person can no longer be re-identified. Monitoring needs only aggregates, so anonymised logs are enough and safest.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations) and `docs/decisions.md` (four decision records and a risk register).

### (iv) Human oversight bands

Bands from the Stage 2 cost sweep: the lower limit is the cost-optimal threshold 0.13; the upper limit 0.36 is the smallest threshold above it where the training out-of-fold precision reaches 50% (0.50 at 0.36), i.e. flagged orders are at least as likely to be cancelled as not. Cost per order: INR 15 for a proactive confirmation message (the brief's false-positive cost), INR 45 for a human call (**an assumption, not a figure from the brief**), and INR 120 for each cancellation missed in the low band.

| band | probability range | action | orders per 1,000 | actual cancellation rate in band | cost INR per 1,000 orders |
|---|---|---|---|---|---|
| low risk | [0.00, 0.13) | no action | 864.967 | 0.035 | 3612.040 |
| medium risk | [0.13, 0.36) | proactive confirmation message | 109.950 | 0.198 | 1649.247 |
| high risk | [0.36, 1.00] | human support call | 25.084 | 0.550 | 1128.763 |

## 7. Version control and README

See the commit history on `main` and `README.md` (layout, reproduction commands in order with the one-line result each prints, free-path choices, how to run the API).
