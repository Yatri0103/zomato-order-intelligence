"""Release gates: data-quality, model and output gates. Exits with a non-zero status if any gate fails.

Run:  PYTHONPATH=. python mlops/pipeline_gates.py [--train-path data/train.csv]
The minority-share limit is configurable (--min-minority-share) because a naturally rare event may legitimately sit below a fixed
percentage; it is relaxed for such cases instead of forcing artificial balance.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.cleaning import read_split
from src.features import feature_step, get_freq_counts, make_preprocessor
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FEATURE_COUNT = 32            # linear-family design: 16 numeric + 16 one-hot columns (drop="first")


def data_gate(train_path, min_minority_share=0.05):
    reasons = []
    train = read_split(train_path)
    y = train["cancelled"]
    prep = Pipeline([("features", feature_step(get_freq_counts(train))), ("prep", make_preprocessor(linear=True))]).fit(train, y)
    X = prep.transform(train)
    if np.isnan(X).any(): reasons.append("missing values remain after the pipeline's imputation")
    if X.shape[1] != EXPECTED_FEATURE_COUNT: reasons.append(f"feature count {X.shape[1]} != expected {EXPECTED_FEATURE_COUNT}")
    if not set(y.unique()) <= {0, 1} or y.nunique() != 2: reasons.append("cancelled is not a binary 0/1 target")
    const = [str(n) for n, s in zip(prep.named_steps["prep"].get_feature_names_out(), X.std(axis=0)) if s == 0]
    if const: reasons.append(f"constant feature column(s): {const}")
    share = float(y.mean()); share = min(share, 1 - share)
    if share < min_minority_share: reasons.append(f"minority-class share {share:.3f} < {min_minority_share}")
    return not reasons, reasons or ["all data-quality checks passed (no missing after imputation, 32 features, binary target, no constant feature, minority share ok)"]


def model_gate():
    reasons = []
    train, test = read_split(ROOT / "data" / "train.csv"), read_split(ROOT / "data" / "test.csv")
    eta, cancel = joblib.load(ROOT / "models" / "eta_pipeline.joblib"), joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    rmse = float(np.sqrt(mean_squared_error(test.delivery_time_min, eta.predict(test))))
    base = float(np.sqrt(mean_squared_error(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean()))))
    if rmse > 0.7 * base: reasons.append(f"ETA test RMSE {rmse:.3f} is not 30% below the baseline {base:.3f}")
    p = cancel.predict_proba(test)[:, 1]
    pos = float(test.cancelled.mean()); ap = float(average_precision_score(test.cancelled, p))
    if ap < 2 * pos: reasons.append(f"cancel-risk PR-AUC {ap:.3f} < 2 x positive rate {2 * pos:.3f}")
    if np.isnan(p).any(): reasons.append("NaN in predicted probabilities")
    return not reasons, reasons or [f"ETA RMSE {rmse:.3f} vs baseline {base:.3f} ({1 - rmse / base:.1%} lower); cancel PR-AUC {ap:.3f} >= 2 x {pos:.3f}; no NaN probabilities"]


def output_gate():
    reasons = []
    test = read_split(ROOT / "data" / "test.csv")
    eta, cancel = joblib.load(ROOT / "models" / "eta_pipeline.joblib"), joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    thr = json.load(open(ROOT / "models" / "cancel_threshold.json"))["threshold"]
    labels = (cancel.predict_proba(test)[:, 1] >= thr).astype(int)
    if not set(np.unique(labels)) <= {0, 1}: reasons.append("cancel-risk labels outside {0, 1}")
    if not (eta.predict(test) > 0).all(): reasons.append("non-positive ETA predictions")
    return not reasons, reasons or ["cancel-risk labels are only 0/1; all ETA predictions are positive"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-path", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    args = ap.parse_args(argv)
    ok_all = True
    for name, fn in [("DATA GATE", lambda: data_gate(args.train_path, args.min_minority_share)), ("MODEL GATE", model_gate), ("OUTPUT GATE", output_gate)]:
        ok, reasons = fn(); ok_all &= ok
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for r in reasons: print("   -", r)
    print("RESULT:", "ALL GATES PASSED" if ok_all else "RELEASE BLOCKED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
