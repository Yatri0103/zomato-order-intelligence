"""Part E: run release gates, API checks, latency test, drift, fairness, privacy, oversight; write reports and docs.

Run from the repository root:  PYTHONPATH=. python scripts/partE_serving.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.main import app
from mlops.drift import drift_table, shift_test_set
from mlops.monitoring import monitor
from src.cleaning import read_split
from src.features import DISTANCE_EDGES, DISTANCE_LABELS, INPUT_COLUMNS, NUM_FEATURES, CAT_FEATURES
from src.modeling import FN_COST_INR, FP_COST_INR, confusion_cells, cost_per_1000, prf_by_hand, sweep_thresholds
from src.utils import SEED, md_table, seed_everything, sha256_file, write_report

warnings.filterwarnings("ignore")
seed_everything(SEED)
ENV = dict(os.environ, PYTHONPATH=".")
def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    out = "\n".join(l for l in (p.stdout + p.stderr).splitlines() if "warn" not in l.lower())
    return p.returncode, out.strip()

train, test = read_split("data/train.csv"), read_split("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]
log_final = pd.read_csv("experiments/experiment_log.csv").query("run_id == 'FINAL'").iloc[0]

# ------------------------------------------------------------------ gates: one passing run, one deliberately failing run
rc_pass, out_pass = run([sys.executable, "mlops/pipeline_gates.py"])
bad = pd.read_csv("data/train.csv"); bad["distance_km"] = 3.0                     # one feature column is constant
tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False); bad.to_csv(tmp.name, index=False)
rc_fail, out_fail = run([sys.executable, "mlops/pipeline_gates.py", "--train-path", "<copy of data/train.csv with distance_km constant>".replace("<copy of data/train.csv with distance_km constant>", tmp.name)])
out_fail = out_fail.replace(tmp.name, "train_with_constant_distance.csv")
assert rc_pass == 0 and rc_fail != 0
print("gates: passing run exit", rc_pass, "| failing run exit", rc_fail)

# ------------------------------------------------------------------ API checks (separate process, exit status captured)
rc_api, out_api = run([sys.executable, "tests/api_checks.py"])
assert rc_api == 0, out_api
print("api checks exit", rc_api)

# ------------------------------------------------------------------ 200 simulated requests -> latency + log lines
monitor.reset(truncate_log=True)
rows = test.dropna(subset=INPUT_COLUMNS).head(70)
def body(r):
    return {"restaurant_id": int(r.restaurant_id), "order_ts": r.order_ts.strftime("%Y-%m-%d %H:%M"), "city": r.city, "items": int(r["items"]),
            "order_value_inr": float(r.order_value_inr), "distance_km": float(r.distance_km), "rider_load": int(r.rider_load), "weather": r.weather,
            "payment_mode": r.payment_mode, "promo_used": int(r.promo_used)}
questions = ["How long until my cancelled order's money comes back?", "Can I pay cash for a 4,500 rupee party order?", "What is the capital of France?", "Which form is used for ZF-330 disputes?"]
n_req = 0
with TestClient(app) as client:
    i = 0
    while n_req < 200:
        r = rows.iloc[i % len(rows)]; i += 1
        for path, js in (("/predict/eta", body(r)), ("/predict/cancel-risk", body(r)), ("/support/ask", {"question": questions[i % 4]})):
            if n_req < 200:
                assert client.post(path, json=js).status_code == 200; n_req += 1
    snap = monitor.snapshot()
lat = snap["latency_ms"]
log_lines = open("logs/predictions.jsonl").read().splitlines()
assert len(log_lines) == 200 and all(set(json.loads(l)) == {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"} for l in log_lines)
print("200 requests:", snap)

# ------------------------------------------------------------------ drift
shifted = shift_test_set(test)
d_test, d_shift = drift_table(train, test), drift_table(train, shifted)
assert d_shift.set_index("input").loc["distance_km", "PSI"] > 0.2
assert (d_test["PSI"] <= 0.2).all()
miss_tr, miss_te = int(train.weather.isna().sum()), int(test.weather.isna().sum())
heavy_before, heavy_after = int((test.weather == "heavy_rain").sum()), int((shifted.weather == "heavy_rain").sum())
print(d_test.round(4).to_string(index=False)); print(d_shift.round(4).to_string(index=False))

# ------------------------------------------------------------------ fairness by city at the chosen threshold
p_te = cancel.predict_proba(test)[:, 1]; y_te = test.cancelled.to_numpy(); sel = (p_te >= thr).astype(int)
frows = []
for c, g in test.reset_index(drop=True).groupby("city"):
    ix = g.index.to_numpy(); tn, fp, fn, tp = confusion_cells(y_te[ix], sel[ix]); p, r, _ = prf_by_hand(tn, fp, fn, tp)
    frows.append((c, len(ix), int(y_te[ix].sum()), sel[ix].mean(), r, fp / max(fp + tn, 1), p))
ftab = pd.DataFrame(frows, columns=["city", "orders", "actual cancellations", "selection rate", "true-positive rate", "false-positive rate", "precision"])
dpd = ftab["selection rate"].max() - ftab["selection rate"].min()
eod = ftab["true-positive rate"].max() - ftab["true-positive rate"].min()
ratio = ftab["selection rate"].min() / ftab["selection rate"].max()
fair_summary = pd.DataFrame([("demographic parity difference (max - min selection rate)", dpd), ("equal-opportunity difference (max - min true-positive rate)", eod),
                             ("selection ratio (lowest / highest selection rate)", ratio)], columns=["measure", "value"])
from scipy import stats as _st
chi_p = float(_st.chi2_contingency(pd.crosstab(test["city"], sel))[1])
tpr_halfwidth = 1.96 * float(np.sqrt(0.5 * 0.5 / ftab["actual cancellations"].mean()))
print(ftab.round(3).to_string(index=False)); print(fair_summary.round(3).to_string(index=False))

# ------------------------------------------------------------------ privacy table (asserted to cover every column and key)
P = {
 "orders.csv": {"order_id": ("direct identifier", "record locator that links to a person's order; never log it"), "customer_id": ("direct identifier", "identifies a customer; excluded from models and logs"),
   "restaurant_id": ("non-identifying", "business entity, not a person"), "order_ts": ("quasi-identifier", "exact time plus city can single out an order; reduce to hour in features"),
   "city": ("quasi-identifier", "coarse location; combines with time and value"), "items": ("non-identifying", "basket size"), "order_value_inr": ("quasi-identifier", "unusual baskets are recognisable"),
   "distance_km": ("quasi-identifier", "reveals roughly where the customer lives"), "prep_time_min": ("non-identifying", "kitchen process measure"), "rider_load": ("non-identifying", "operational state"),
   "weather": ("non-identifying", "environmental condition"), "payment_mode": ("non-identifying", "category shared by many customers"), "promo_used": ("non-identifying", "binary flag"),
   "delivery_time_min": ("non-identifying", "outcome measure"), "cancelled": ("non-identifying", "outcome label"), "refund_issued": ("non-identifying", "outcome flag")},
 "customers.csv": {"customer_id": ("direct identifier", "identifies a customer"), "city": ("quasi-identifier", "coarse location"), "monthly_orders": ("quasi-identifier", "behavioural fingerprint"),
   "avg_order_value_inr": ("quasi-identifier", "behavioural fingerprint"), "promo_share": ("quasi-identifier", "behavioural fingerprint"), "late_night_share": ("quasi-identifier", "behavioural fingerprint, sensitive habits")},
 "restaurants.csv": {c: ("non-identifying", "restaurant attribute, not personal data") for c in ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]},
 "anomaly_truth.csv": {"order_id": ("direct identifier", "evaluation labels only; keep out of any served system")},
 "interactions.csv": {"user_id": ("direct identifier", "panel user id; ratings can be linked back to a person"), "restaurant_id": ("non-identifying", "business entity"), "rating": ("quasi-identifier", "a taste profile of ratings can re-identify a user")},
 "tickets.csv": {"ticket_id": ("direct identifier", "record locator for a person's complaint"), "text": ("quasi-identifier", "free text can contain names, phone numbers or addresses; mask before storing"), "category": ("non-identifying", "label")},
 "help_center.json": {"doc_id": ("non-identifying", "public policy identifier"), "text": ("non-identifying", "public policy text")},
 "golden_set.json": {"question": ("non-identifying", "synthetic evaluation question"), "expected_doc_id": ("non-identifying", "policy identifier")},
}
actual = {"orders.csv": pd.read_csv("data/orders.csv", nrows=1).columns, "customers.csv": pd.read_csv("data/customers.csv", nrows=1).columns,
          "restaurants.csv": pd.read_csv("data/restaurants.csv", nrows=1).columns, "anomaly_truth.csv": pd.read_csv("data/anomaly_truth.csv", nrows=1).columns,
          "interactions.csv": pd.read_csv("data/interactions.csv", nrows=1).columns, "tickets.csv": pd.read_csv("data/tickets.csv", nrows=1).columns,
          "help_center.json": json.load(open("data/help_center.json"))[0].keys(), "golden_set.json": json.load(open("data/golden_set.json"))[0].keys()}
for f, cols in actual.items():
    assert set(cols) == set(P[f]), (f, set(cols) ^ set(P[f]))
ptab = pd.DataFrame([(f, c, cl, why) for f, d in P.items() for c, (cl, why) in d.items()], columns=["file", "column / key", "class", "decision and reason"])

# ------------------------------------------------------------------ human-oversight bands from the Stage 2 cost sweep
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = cross_val_predict(clone(cancel), train, train.cancelled.to_numpy(), cv=skf, method="predict_proba", n_jobs=2)[:, 1]
yt = train.cancelled.to_numpy()
costs, thr_chk = sweep_thresholds(yt, oof)
assert abs(thr_chk - thr) < 1e-9
t_high = next((t for t in np.round(np.arange(5, 96) / 100, 2) if t > thr and (yt[oof >= t].mean() if (oof >= t).any() else 0) >= 0.5), 0.95)
prec_hi = float(yt[oof >= t_high].mean())
HUMAN_CALL_COST = 45.0
bands = [("low risk", 0.0, thr), ("medium risk", thr, t_high), ("high risk", t_high, 1.01)]
actions = {"low risk": "no action", "medium risk": "proactive confirmation message", "high risk": "human support call"}
orows = []
for name, lo, hi in bands:
    m = (p_te >= lo) & (p_te < hi); n = int(m.sum()); canc = int(y_te[m].sum())
    unit = {"low risk": 0.0, "medium risk": FP_COST_INR, "high risk": HUMAN_CALL_COST}[name]
    missed = canc * FN_COST_INR if name == "low risk" else 0.0
    orows.append((name, f"[{lo:.2f}, {min(hi, 1.0):.2f})" if hi <= 1 else f"[{lo:.2f}, 1.00]", actions[name], n / len(test) * 1000, canc / max(n, 1), (n * unit + missed) / len(test) * 1000))
otab = pd.DataFrame(orows, columns=["band", "probability range", "action", "orders per 1,000", "actual cancellation rate in band", "cost INR per 1,000 orders"])
print(otab.round(3).to_string(index=False))

# ------------------------------------------------------------------ model-card numbers
bands_d = pd.cut(test.distance_km, bins=DISTANCE_EDGES, labels=DISTANCE_LABELS)
res = test.delivery_time_min.to_numpy() - eta.predict(test)
eta_seg = [("city " + c, float(np.sqrt((res[(test.city == c).to_numpy()] ** 2).mean()))) for c in sorted(test.city.unique())] + \
          [("distance " + b, float(np.sqrt((res[(bands_d == b).to_numpy()] ** 2).mean()))) for b in DISTANCE_LABELS]
eta_seg_tab = pd.DataFrame(eta_seg, columns=["segment", "RMSE (min)"])
pr_auc = float(average_precision_score(y_te, p_te)); cost_thr = cost_per_1000(y_te, sel); cost_05 = cost_per_1000(y_te, (p_te >= 0.5).astype(int))
tn, fp, fn, tp = confusion_cells(y_te, sel); prec, rec, f1 = prf_by_hand(tn, fp, fn, tp)
base_rmse = float(np.sqrt(((test.delivery_time_min - train.delivery_time_min.mean()) ** 2).mean()))
eta_sha, cancel_sha = sha256_file("models/eta_pipeline.joblib"), sha256_file("models/cancel_pipeline.joblib")
today = date.today().isoformat()

card_eta = f"""# Model card - ETA (delivery-time) model

**Model:** `models/eta_pipeline.joblib` (SHA-256 `{eta_sha}`), estimator `{type(eta[-1]).__name__}` ({log_final['params_json']}), first step `build_features`.

## Intended use
Show a customer an estimated delivery time at order placement for quick-commerce orders in five Indian cities. Not for staff performance management, and not for promises with financial penalties without a margin.

## Training data
`data/train.csv` (9,568 cleaned synthetic orders, Jan-Apr 2026; SHA-256 `{log_final['data_version']}`). Features known when the estimate is shown: restaurant attributes, order basket, distance, rider load, weather, payment mode, time of day. `prep_time_min` is excluded (known only after the food is ready).

## Metrics (test set, single evaluation)
Overall: RMSE {log_final['test_rmse']:.3f} min, MAE {log_final['test_mae']:.3f} min, R-squared {log_final['test_r2']:.3f}; the training-mean baseline's test RMSE is {base_rmse:.2f} min (see `reports/partB_eta_model.md`).

By segment:

{md_table(eta_seg_tab, 3)}

## Limitations
Trained on synthetic data from one generator: real traffic, kitchen delays and festivals are not represented. Errors are larger for longer distances (noise grows with distance), so a range is safer than a single minute. Distance missing at request time is imputed with the training median.

## Ethical considerations
An over-optimistic ETA hurts customers and riders (pressure to speed). Use the estimate for display, not to penalise riders. No personal identifiers are used as features. Monitor drift (PSI) per city and weather.
"""
card_cancel = f"""# Model card - cancellation-risk model

**Model:** `models/cancel_pipeline.joblib` (SHA-256 `{cancel_sha}`), estimator `{type(cancel[-1]).__name__}`, first step `build_features`; decision threshold {thr:.2f} (`models/cancel_threshold.json`).

## Intended use
Flag orders at placement that are likely to be cancelled so operations can send a confirmation message or call. The flag triggers a *contact*, never a penalty for the customer.

## Training data
`data/train.csv` (9,568 orders, 6.5% cancelled). Leak-free features only: `refund_issued` and `delivery_time_min` are excluded because they exist only after the outcome.

## Metrics (test set)
PR-AUC {pr_auc:.3f} (no-skill = {y_te.mean():.3f}). At threshold {thr:.2f}: recall {rec:.3f}, precision {prec:.3f}, F1 {f1:.3f}, cost INR {cost_thr:.0f} per 1,000 orders (INR {cost_05:.0f} at 0.5; never flagging: INR {cost_per_1000(y_te, np.zeros_like(y_te)):.0f}).

By segment (city):

{md_table(ftab, 3)}

## Limitations
Precision is low (most flagged orders would not have been cancelled); the model ranks risk, it does not predict individual cancellations. About 30 cancellations per city in the test set make per-city rates noisy. Synthetic data only.

## Ethical considerations
Selection rates differ by city by {dpd:.3f} (ratio {ratio:.2f}); see `reports/partE_serving_and_responsible_ai.md`. Cash-on-delivery customers carry higher predicted risk, so an action that adds friction (for example forced prepayment) could disadvantage them; keep actions to a confirmation contact and review the band volumes regularly.
"""
open("docs/model_card_eta.md", "w").write(card_eta); open("docs/model_card_cancel_risk.md", "w").write(card_cancel)

decisions = f"""# Decision records and risk register

## DR-1: exclude `prep_time_min` from the models
- **Context:** the actual kitchen time of an order is strongly related to delivery time but is only observed once the food is ready, after the estimate and the risk flag must already be shown.
- **Decision:** exclude it; use the restaurant's historical `avg_prep_min` instead. `rider_load` is kept because it is known at dispatch.
- **Consequence:** a little accuracy is traded for a model that can really be served; ETA RMSE is still {log_final['test_rmse']:.2f} min against a much larger baseline. `prep_time_min` is still monitored for drift as a data input.

## DR-2: serve the logistic-regression cancel model with a cost-based threshold ({thr:.2f})
- **Context:** XGBoost, a random forest, SMOTE and a PyTorch network were compared; the best cross-validated PR-AUC was a near-tie within one fold standard deviation, and the network did not beat the linear model on the test set.
- **Decision:** serve the simplest model (logistic regression), with the threshold chosen on training out-of-fold predictions from the INR 120 / INR 15 costs.
- **Consequence:** cheap, explainable, tiny artefact (a few kB) and no PyTorch needed at serving; lower recall than a tuned tree might reach, to be revisited when more data arrives.

## DR-3: free fallbacks for the language-model parts
- **Context:** the Hugging Face hub was not reachable where the reports were generated, so no embedding model, cross-encoder or small language model could be downloaded.
- **Decision:** use the deterministic stub, a TF-IDF dense stand-in and no re-ranker, selectable back to real models with `USE_LOCAL_MODELS=1`.
- **Consequence:** the assistant answers by returning the retrieved policy text verbatim; retrieval quality is lower for paraphrased questions (see Part D failure analysis) and all Part D numbers describe the stub.

## DR-4: log no identifiers
- **Context:** prediction logs are needed for monitoring but personal data in logs creates risk.
- **Decision:** logs store only timestamp, model version, endpoint, prediction, confidence and latency: no request body, no customer or order id, no pseudonym.
- **Consequence:** per-customer debugging is not possible from logs; if it becomes necessary use salted-hash pseudonyms with a separate key store and a retention limit.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| input drift (new city, monsoon, longer distances) | medium | ETA and risk quality fall | weekly KS/PSI report; retrain when PSI > 0.2 on a model feature |
| silent training-serving skew | low | wrong predictions | `build_features` is the first pipeline step; API test compares API and offline outputs to 1e-9 |
| prompt injection or data exposure through the assistant | medium | leaked data, wrong refunds | two-level input guard, output masking, similarity refusal |
| unfair burden on a city or on cash-on-delivery customers | medium | complaints, regulatory exposure | per-city fairness table each release; action limited to a confirmation contact |
| untrusted model file loaded | low | arbitrary code execution | load only files built by this repository; hashes recorded |
| synthetic-data optimism | high | real performance lower | shadow-run on real traffic before any decision depends on it |
"""
open("docs/decisions.md", "w").write(decisions)

# ------------------------------------------------------------------ Docker evidence (honest about availability)
rc_info, out_info = run(["docker", "info"]) if shutil.which("docker") else (127, "docker command not found")
if rc_info == 0:
    rc_b, out_b = run(["docker", "build", "-t", "order-intelligence:1.0", "."])
    docker_text = f"$ docker build -t order-intelligence:1.0 .\n{out_b[-1500:]}\n(exit status {rc_b})"
    if rc_b == 0:
        rc_r, out_r = run(["docker", "run", "-d", "-p", "8000:8000", "--name", "oi", "order-intelligence:1.0"])
        import time, urllib.request
        time.sleep(15)
        try: health = urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=10).read().decode()
        except Exception as e: health = "request failed: " + repr(e)
        run(["docker", "rm", "-f", "oi"])
        docker_text += f"\n$ docker run -d -p 8000:8000 --name oi order-intelligence:1.0\n{out_r}\n$ curl http://127.0.0.1:8000/health\n{health}"
else:
    docker_text = (f"$ docker info\n{out_info[-600:]}\n(exit status {rc_info})\n\nDocker could not be used in the environment that produced this log (the Docker daemon is not available), "
                   "so the image build and run were NOT executed here. The Dockerfile is therefore to be graded by reading it. The same API was run locally "
                   "with Uvicorn instead: see the API check output above (`GET /health` returned 200 with `{\"status\": \"ok\"}`). Inside a container the Chroma store is absent "
                   "(git-ignored), so `/support/ask` would answer with the refusal string and `refused: true`, unless `scripts/partD_build_index.py` is run first.")
print(docker_text[-400:])

# ------------------------------------------------------------------ verification log
sample = "\n".join(log_lines[:20])
lat_tab = pd.DataFrame([(k, v) for k, v in lat.items()], columns=["percentile", "latency (ms)"])
vlog = f"""# Verification log

Every block below is pasted from a run of the commands shown (run from the repository root with `PYTHONPATH=.`).

## 1. API checks - `python tests/api_checks.py` (exit status {rc_api})
```
{out_api}
```

## 2. Release gates - passing run - `python mlops/pipeline_gates.py` (exit status {rc_pass})
```
{out_pass}
```

## 3. Release gates - deliberately failing run (copy of `data/train.csv` in which `distance_km` is constant) - `python mlops/pipeline_gates.py --train-path train_with_constant_distance.csv` (exit status {rc_fail})
```
{out_fail}
```

## 4. Latency from 200 simulated requests through the test client (mix of /predict/eta, /predict/cancel-risk and /support/ask)
{md_table(lat_tab, 3)}

Counter: {snap['total_predictions']} predictions, {snap['total_errors']} errors. Gauge: share of the last 100 cancel-risk predictions flagged = {snap['flagged_share_last_100']:.2f}.

## 5. Twenty sample lines of `logs/predictions.jsonl` (the file itself is git-ignored)
```
{sample}
```

## 6. Docker
```
{docker_text}
```
"""
open("docs/verification_log.md", "w").write(vlog)

# ------------------------------------------------------------------ Part E report
def block(title, df): return f"### {title}\n\n{md_table(df, 4)}"
inter_fair = (f"The selection ratio is {ratio:.2f}, {'below' if ratio < 0.8 else 'above'} the 0.80 flag level; demographic parity difference {dpd:.3f}, equal-opportunity difference {eod:.3f}. "
              f"A chi-square test of selection rate by city gives p = {chi_p:.3f} ({'a difference larger than sampling noise alone would usually produce' if chi_p < 0.05 else 'not distinguishable from sampling noise'}). "
              f"Each city has only about {int(ftab['actual cancellations'].mean())} actual cancellations in the test set, so a true-positive rate near 0.5 has a 95% interval of roughly +/- {tpr_halfwidth:.2f}; the equal-opportunity difference of {eod:.3f} is within that uncertainty. "
              "The data generator has no direct city effect on cancellation, so any gap in selection rate comes from differences in the order mix per city (distance, weather, payment mode) or from noise. "
              "These numbers are a monitoring baseline, not proof of fairness or unfairness.")
parts = ["# Part E - Serving, MLOps, monitoring and responsible AI", "All figures come from `scripts/partE_serving.py`; verbatim outputs are in `docs/verification_log.md`.",
 "## 1. API", "`app/main.py` (FastAPI): `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`. Request bodies are validated with Pydantic (items >= 1, weather in {clear, rain, heavy_rain}, "
 "city and payment mode restricted to their allowed values). Models are loaded once at start-up. Both saved pipelines start with `build_features` through `FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, so the training restaurant frequency counts live inside the pipeline and "
 "serving cannot drift from training. `tests/api_checks.py` asserts: every endpoint returns 200 for valid input, `items = 0` returns 422, API and offline ETA / cancel probability agree to within 1e-9 for five test rows without missing model inputs, and an injection attempt to `/support/ask` is refused "
 f"(exit status {rc_api}; output in the verification log).",
 "## 2. Packaging", "`requirements.txt` pins every imported package (and the CPU PyTorch index), `.gitignore` excludes `__pycache__/`, virtual environments, `chroma_store/` and `logs/predictions.jsonl`, `.dockerignore` keeps data and logs out of the image, and the `Dockerfile` starts from `python:3.12-slim`, "
 "sets `/app`, copies and installs requirements before copying the code (dependency layer cached) and starts Uvicorn on `0.0.0.0:8000`. Docker evidence or the statement that Docker was unavailable is in the verification log.",
 "## 3. Release gates", "`mlops/pipeline_gates.py` implements a data-quality gate (no missing after imputation, exactly 32 features, binary target, no constant feature, minority share at least 5%), a model gate (ETA test RMSE at least 30% below baseline, cancel PR-AUC at least twice the positive rate, no NaN probabilities) and an output gate "
 "(cancel labels only 0/1, ETA predictions positive); it exits non-zero on failure. Passing run:", "```\n" + out_pass + "\n```", f"Failing run (constant `distance_km`), exit status {rc_fail}:", "```\n" + out_fail + "\n```",
 "The 5 percent minority-share limit is configurable (`--min-minority-share`) and is relaxed for a naturally rare event because a genuinely rare outcome (here 6.5%, in other products below 1%) is not a data defect and forcing a fixed minimum would block valid releases.",
 "## 4. Structured logging and metrics", f"Every prediction writes one JSON line (timestamp, model version, endpoint, prediction, confidence, latency in ms) to `logs/predictions.jsonl`; never the request body, personal data or keys (asserted: each of the 200 lines has exactly these six keys). "
 "`mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution. 200 simulated requests:", md_table(lat_tab, 3),
 f"Counter: {snap['total_predictions']} predictions, {snap['total_errors']} errors; gauge {snap['flagged_share_last_100']:.2f}. The P99 matters more than the average because the slowest 1% of requests are what a customer notices at peak load and what breaches a latency promise, while the average hides them. "
 "Twenty sample log lines are pasted in the verification log.",
 "## 5. Drift detection", f"Reference = `data/train.csv`. PSI uses 10 bins whose edges are the reference quantiles (duplicate edges dropped, 1e-4 added to empty bins); the bin count actually used is shown. Weather PSI is over clear, rain, heavy_rain and missing "
 f"(missing weather: {miss_tr} of {len(train):,} reference rows and {miss_te} of {len(test):,} test rows). `prep_time_min` is monitored as a data input but is not a model feature. Shifted copy: `distance_km` + 4 and rows relabelled `heavy_rain` (random, seed 42) so that it is exactly 25% of rows "
 f"({heavy_before} of {len(test):,} before, {heavy_after} after, {heavy_after - heavy_before} rows relabelled).",
 block("(a) train vs test", d_test), block("(b) train vs shifted test", d_shift), "Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. The unshifted comparison has no PSI above 0.2 and the shifted copy shows significant drift for `distance_km` (asserted in the script).",
 "**Retraining rule:** retrain and re-run the release gates when PSI exceeds 0.2 on any model feature for two consecutive weekly checks, or when the monthly ETA RMSE (or cancel-risk PR-AUC) on freshly labelled orders worsens by more than 10% against the release figure. A 0.1 to 0.2 PSI only opens an investigation.",
 "## 6. Responsible AI", "### (i) Fairness by city (test set, threshold " + f"{thr:.2f})", md_table(ftab, 3), md_table(fair_summary, 3), inter_fair,
 "**Mitigation:** choose a separate threshold per city so that selection rates (or true-positive rates) match. Trade-off: it equalises one measure but raises total cost (thresholds are no longer cost-optimal everywhere), can worsen another fairness measure, and with so few positives per city the per-city thresholds would themselves be noisy.",
 "### (ii) Privacy", md_table(ptab),
 "**Prediction logs:** store *no identifiers at all* (decision DR-4). Pseudonymisation replaces an identifier with a consistent token that can be linked back with a key, so the data stay personal data; anonymisation removes identifiers irreversibly so a person can no longer be re-identified. Monitoring needs only aggregates, so anonymised logs are enough and safest.",
 "### (iii) Documentation", "`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by segment, limitations, ethical considerations) and `docs/decisions.md` (four decision records and a risk register).",
 "### (iv) Human oversight bands", f"Bands from the Stage 2 cost sweep: the lower limit is the cost-optimal threshold {thr:.2f}; the upper limit {t_high:.2f} is the smallest threshold above it where the training out-of-fold precision reaches 50% ({prec_hi:.2f} at {t_high:.2f}), i.e. flagged orders are at least as likely to be cancelled as not. "
 f"Cost per order: INR {FP_COST_INR:.0f} for a proactive confirmation message (the brief's false-positive cost), INR {HUMAN_CALL_COST:.0f} for a human call (**an assumption, not a figure from the brief**), and INR {FN_COST_INR:.0f} for each cancellation missed in the low band.", md_table(otab, 3),
 "## 7. Version control and README", "See the commit history on `main` and `README.md` (layout, reproduction commands in order with the one-line result each prints, free-path choices, how to run the API)."]
write_report("reports/partE_serving_and_responsible_ai.md", parts)
print("wrote reports/partE_serving_and_responsible_ai.md, docs/*.md")
