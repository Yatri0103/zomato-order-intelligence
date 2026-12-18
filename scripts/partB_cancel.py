"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel.py
Model choice, resampling comparison and the threshold use training data only; the test set is used
for reporting figures after every choice is made.
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.cleaning import read_split
from src.features import INPUT_COLUMNS, build_features, feature_step, get_freq_counts, make_pipeline, make_preprocessor
from src.modeling import FN_COST_INR, FP_COST_INR, confusion_cells, cost_per_1000, prf_by_hand, sweep_thresholds
from src.utils import SEED, md_table, seed_everything, sha256_file, write_report

warnings.filterwarnings("ignore")
seed_everything(SEED)

train, test = read_split("data/train.csv"), read_split("data/test.csv")
y_tr, y_te = train["cancelled"].to_numpy(), test["cancelled"].to_numpy()
freq = get_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)          # same folds for every approach
mk = lambda model, linear: make_pipeline(model, freq, linear)
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
parts = ["# Part B, Stage 2 - Cancellation-risk classifier (rare event)",
         "All figures are printed by `scripts/partB_cancel.py` (seed 42). Model choice, the resampling comparison and the threshold are decided on "
         "training data only (stratified 5-fold CV, `shuffle=True, random_state=42`, identical folds for every approach); test figures are reporting figures."]

# ------------------------------------------------------------ task 9: framing
pos_tr, pos_te = int(y_tr.sum()), int(y_te.sum())
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
dummy_acc = float((dummy.predict(test) == y_te).mean())
noskill = float(y_te.mean())
print(f"positives train {pos_tr}/{len(y_tr)}, test {pos_te}/{len(y_te)}; 'never cancelled' accuracy {dummy_acc:.4f}; no-skill PR-AUC {noskill:.4f}")
cnt = pd.DataFrame([("train", len(y_tr), len(y_tr) - pos_tr, pos_tr, pos_tr / len(y_tr)), ("test", len(y_te), len(y_te) - pos_te, pos_te, pos_te / len(y_te))],
                   columns=["set", "orders", "not cancelled (0)", "cancelled (1, positive class)", "positive rate"])
parts += ["## 1. Framing and imbalance diagnostics",
          "Positive class = `cancelled == 1` (the order falls apart before delivery). Business costs: a missed cancellation (false negative) costs INR 120, "
          "a flag on an order that would have been completed (false positive) costs INR 15.", md_table(cnt, 4),
          f"A dummy classifier that always predicts 'never cancelled' scores accuracy **{dummy_acc:.4f}** on the test set, and a no-skill classifier has a precision-recall AUC equal "
          f"to the positive rate, **{noskill:.4f}**.",
          "Accuracy and ROC-AUC are poor headline metrics here because with about 6.5% positives a model that never flags anything is already about 93% accurate, and ROC-AUC "
          "is dominated by the huge number of true negatives, so it can look good while precision on the few flagged orders is poor. Precision-recall AUC looks only at the "
          "positive class (how many flagged orders are real and how many real cancellations are found), so it reflects the cost of the decision we actually care about."]

# ------------------------------------------------------------ task 10: leakage demo
prep_probe = make_preprocessor(linear=True)
Xtr_clean = Pipeline([("features", feature_step(freq)), ("prep", prep_probe)]).fit(train, y_tr)
A_tr, A_te = Xtr_clean.transform(train), Xtr_clean.transform(test)
leak_cols = ["refund_issued", "delivery_time_min"]
sc = StandardScaler().fit(train[leak_cols])
leak_tr, leak_te = np.column_stack([A_tr, sc.transform(train[leak_cols])]), np.column_stack([A_te, sc.transform(test[leak_cols])])
lr_leak = LogisticRegression(max_iter=2000).fit(leak_tr, y_tr)
leak_auc = roc_auc_score(y_te, lr_leak.predict_proba(leak_te)[:, 1])
clean_auc_probe = roc_auc_score(y_te, LogisticRegression(max_iter=2000).fit(A_tr, y_tr).predict_proba(A_te)[:, 1])
print(f"leakage demo ROC-AUC (with refund_issued + delivery_time_min) {leak_auc:.4f} vs leak-free {clean_auc_probe:.4f}")
reg = pd.DataFrame([
    ("order_id", "excluded", "identifier; no generalisable signal"),
    ("customer_id", "excluded", "high-cardinality identifier; personal-data risk"),
    ("cancelled", "target", "the label of this stage"),
    ("refund_issued", "excluded (new)", "set to 1 for every cancelled order, i.e. recorded after the outcome; it nearly equals the label"),
    ("delivery_time_min", "excluded (new)", "a delivery time only exists after the order is delivered; a cancelled order never gets a normal one, so it leaks the outcome"),
    ("prep_time_min", "excluded", "actual kitchen time is known only after the food is ready, not at order time; `avg_prep_min` of the restaurant is used instead"),
    ("rider_load", "KEPT", "orders already assigned to the rider is known when the order is placed and dispatched; same decision as Stage 1"),
    ("is_value_outlier", "excluded", "audit flag from Part A, redundant with order_value_inr"),
], columns=["column", "decision", "reason"])
parts += ["## 2. Leakage audit with evidence",
          f"A plain logistic regression given `refund_issued` and `delivery_time_min` in addition to the usual features reaches a test ROC-AUC of **{leak_auc:.4f}** "
          f"(the same model without them: {clean_auc_probe:.4f}; reporting figures). Such a result is too good to be true: `refund_issued` is recorded after the outcome "
          "(it is 1 for every cancelled order) and `delivery_time_min` only exists after delivery, so neither is available when the decision has to be made at order time. "
          "Both are removed and the leak-free feature set from Stage 1 (same `build_features`) is used for everything that follows.", md_table(reg)]

# ------------------------------------------------------------ task 11: logistic regression
def metrics_at(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_cells(y, pred)
    p, r, f = prf_by_hand(tn, fp, fn, tp)
    return tn, fp, fn, tp, p, r, f
def lr_block(pipe, label):
    pipe.fit(train, y_tr)
    proba = pipe.predict_proba(test)[:, 1]; pred = pipe.predict(test)
    tn, fp, fn, tp, p, r, f = metrics_at(y_te, proba)
    assert np.array_equal(pred, (proba >= 0.5).astype(int))
    assert np.isclose(p, precision_score(y_te, pred, zero_division=0)) and np.isclose(r, recall_score(y_te, pred)) and np.isclose(f, f1_score(y_te, pred))
    assert [tn, fp, fn, tp] == confusion_matrix(y_te, pred).ravel().tolist()
    print(f"{label}: confusion [[{tn} {fp}] [{fn} {tp}]] precision {p:.4f} recall {r:.4f} F1 {f:.4f} (hand == library: asserted)")
    return proba, pred, (tn, fp, fn, tp, p, r, f)
lr_default = mk(LogisticRegression(max_iter=2000, random_state=SEED), True)
proba_d, pred_d, md = lr_block(lr_default, "LR default")
lr_bal = mk(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED), True)
proba_b, pred_b, mb = lr_block(lr_bal, "LR balanced")
idx5 = np.argsort(-proba_b)[[0, 1, len(proba_b) // 2, len(proba_b) // 2 + 1, len(proba_b) - 1]]
five = pd.DataFrame({"order_id": test.order_id.iloc[idx5].to_numpy(), "actual": y_te[idx5], "default LR: class": pred_d[idx5],
                     "default LR: probability": proba_d[idx5], "weighted LR: class": pred_b[idx5], "weighted LR: probability": proba_b[idx5]})
lr_tab = pd.DataFrame([("default", *md[:4], md[4], md[5], md[6]), ("class_weight='balanced'", *mb[:4], mb[4], mb[5], mb[6])],
                      columns=["model", "TN", "FP", "FN", "TP", "precision", "recall", "F1"])
parts += ["## 3. Logistic regression at the default 0.5 threshold (test set, reporting figures)", md_table(lr_tab, 4),
          "Precision, recall and F1 were recomputed by hand from the confusion-matrix cells in the script and asserted equal to the library values "
          "(`precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, `F1 = 2PR/(P+R)`).",
          "Five test orders (highest and second-highest weighted-LR risk, two around the middle, lowest). A class prediction is only the probability cut at 0.5; the "
          "probability carries the ranking information that threshold tuning later uses:", md_table(five, 4),
          "Class weights inversely proportional to class frequency make errors on the rare class cost more during fitting, which raises recall at the price of many more false positives."]

# ------------------------------------------------------------ task 12: five approaches
smote_pipe = ImbPipeline([("features", feature_step(freq)), ("prep", make_preprocessor(True)), ("smote", SMOTE(random_state=SEED)),
                          ("model", LogisticRegression(max_iter=2000, random_state=SEED))])
approaches = {
    "(a) LogReg default": mk(LogisticRegression(max_iter=2000, random_state=SEED), True),
    "(b) LogReg class weights": mk(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED), True),
    "(c) LogReg + SMOTE (in-fold)": smote_pipe,
    "(d) RandomForest class weights": mk(RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=2, random_state=SEED), False),
    "(e) XGBoost scale_pos_weight": mk(XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                                      scale_pos_weight=spw, eval_metric="logloss", n_jobs=2, random_state=SEED, tree_method="hist"), False),
}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": "recall", "f1": make_scorer(f1_score, zero_division=0),
           "pr_auc": "average_precision", "roc_auc": "roc_auc"}
rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y_tr, cv=skf, scoring=scoring, n_jobs=2)
    rows.append((name, r["test_precision"].mean(), r["test_recall"].mean(), r["test_f1"].mean(), r["test_pr_auc"].mean(), r["test_pr_auc"].std(), r["test_roc_auc"].mean()))
    print(f"CV {name}: PR-AUC {rows[-1][4]:.4f} +/- {rows[-1][5]:.4f}, ROC-AUC {rows[-1][6]:.4f}")
cv_tab = pd.DataFrame(rows, columns=["approach", "precision", "recall", "F1", "PR-AUC (mean)", "PR-AUC (fold std)", "ROC-AUC"])
best_row = cv_tab.sort_values("PR-AUC (mean)", ascending=False).reset_index(drop=True)
best_name = best_row.iloc[0]["approach"]
gap = best_row.iloc[0]["PR-AUC (mean)"] - best_row.iloc[1]["PR-AUC (mean)"]
fold_sd = best_row.iloc[0]["PR-AUC (fold std)"]
near_tie = gap < fold_sd
print("best approach by mean CV PR-AUC:", best_name, f"(gap to second {gap:.4f}, fold std {fold_sd:.4f}, near tie: {near_tie})")
parts += ["## 4. Resampling and weighting, compared inside the validation loop",
          "Stratified 5-fold CV on the training set, same folds for every approach. Approach (c) uses `imblearn.pipeline.Pipeline([features, prep, SMOTE, LogisticRegression])`: "
          "SMOTE is a sampler step that only runs when the pipeline is *fitted* on a training fold; the validation fold and the test set are never oversampled and SMOTE "
          "is applied after preprocessing so synthetic points are made in the encoded feature space. Precision, recall and F1 are at the default 0.5 threshold.",
          md_table(cv_tab, 4),
          f"**Chosen by mean cross-validated PR-AUC: {best_name}.** "
          + (f"The two best means differ by {gap:.4f}, which is less than one fold standard deviation ({fold_sd:.4f}), so this is a **near-tie**; the stated criterion still picks "
             f"{best_name}." if near_tie else f"It leads the runner-up by {gap:.4f}, more than one fold standard deviation ({fold_sd:.4f}).")]

# ------------------------------------------------------------ task 13: tree and pruning
def tree_block(pipe):
    pipe.fit(train, y_tr)
    return (average_precision_score(y_tr, pipe.predict_proba(train)[:, 1]), average_precision_score(y_te, pipe.predict_proba(test)[:, 1]))
full_tree = mk(DecisionTreeClassifier(criterion="gini", random_state=SEED), False)
tr_full, te_full = tree_block(full_tree)
pruned = mk(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED), False)
tr_pr, te_pr = tree_block(pruned)
p_cls = np.bincount(y_tr) / len(y_tr)
gini_hand = 1 - float((p_cls ** 2).sum())
gini_lib = float(full_tree[-1].tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
fn_names = pruned.named_steps["prep"].get_feature_names_out()
rules = export_text(pruned[-1], feature_names=list(fn_names), max_depth=4)
print(f"tree PR-AUC unpruned train/test {tr_full:.4f}/{te_full:.4f}; pruned {tr_pr:.4f}/{te_pr:.4f}; root Gini hand {gini_hand:.12f} == library {gini_lib:.12f}")
tree_tab = pd.DataFrame([("no depth limit", full_tree[-1].get_depth(), tr_full, te_full, tr_full - te_full),
                         ("pruned (max_depth=4, min_samples_leaf=50)", pruned[-1].get_depth(), tr_pr, te_pr, tr_pr - te_pr)],
                        columns=["tree", "depth", "train PR-AUC", "test PR-AUC", "train-test gap"])
parts += ["## 5. Interpretable tree and pruning", md_table(tree_tab, 4),
          f"The unpruned tree memorises the training set (train PR-AUC {tr_full:.3f}) and generalises badly (test {te_full:.3f}); pruning cuts the gap from {tr_full - te_full:.3f} to {tr_pr - te_pr:.3f}. "
          f"Root Gini impurity by hand, 1 - sum(p_k^2) with p = {p_cls.round(4).tolist()}: **{gini_hand:.10f}**; library root impurity {gini_lib:.10f}; assertion |difference| < 1e-9 passed.",
          "Pruned tree rules (depth at most 4):", "```\n" + rules + "```"]

# ------------------------------------------------------------ task 14: threshold by business cost
best_pipe_proto = approaches[best_name]
oof = cross_val_predict(clone(best_pipe_proto), train, y_tr, cv=skf, method="predict_proba", n_jobs=2)[:, 1]
costs, thr = sweep_thresholds(y_tr, oof)
cost_df = pd.DataFrame(costs, columns=["threshold", "cost INR/1000 (training OOF)"])
final = clone(best_pipe_proto).fit(train, y_tr)
proba_te = final.predict_proba(test)[:, 1]
res_rows = []
for label, t in [(f"chosen threshold {thr:.2f}", thr), ("default 0.50", 0.5)]:
    tn, fp, fn, tp = confusion_cells(y_te, (proba_te >= t).astype(int))
    p, r, f = prf_by_hand(tn, fp, fn, tp)
    res_rows.append((label, cost_per_1000(y_te, (proba_te >= t).astype(int)), r, p, f"[[{tn}, {fp}], [{fn}, {tp}]]"))
res_tab = pd.DataFrame(res_rows, columns=["threshold", "test cost INR/1000 orders", "recall", "precision", "confusion matrix [[TN, FP], [FN, TP]]"])
test_pr_auc = average_precision_score(y_te, proba_te); test_roc = roc_auc_score(y_te, proba_te)
never_cost = cost_per_1000(y_te, np.zeros_like(y_te)); flag_all_cost = cost_per_1000(y_te, np.ones_like(y_te))
print(f"cost-optimal threshold (training OOF) {thr:.2f}; test cost {res_rows[0][1]:.1f} vs {res_rows[1][1]:.1f} INR/1000 at 0.5; never-flag {never_cost:.1f}; test PR-AUC {test_pr_auc:.4f}")
json.dump({"threshold": thr, "model": best_name, "selected_on": "training out-of-fold probabilities, 0.05-0.95 step 0.01",
           "fn_cost_inr": FN_COST_INR, "fp_cost_inr": FP_COST_INR, "oof_cost_inr_per_1000": dict(costs)[thr]},
          open("models/cancel_threshold.json", "w"), indent=2)
step10 = cost_df[(cost_df.threshold * 100).round().astype(int) % 10 == 0]
parts += ["## 6. Threshold tuning by business cost",
          f"Expected cost = (120 x FN + 15 x FP) / N x 1000 (INR per 1,000 orders). Thresholds 0.05-0.95 in steps of 0.01 were swept on the **out-of-fold training predictions** of "
          f"the chosen model ({best_name}); every 0.10 is shown below (the full sweep is in the script output). The lowest-cost threshold is **{thr:.2f}** "
          f"(training OOF cost {dict(costs)[thr]:.1f} INR/1000). It is saved to `models/cancel_threshold.json` and applied unchanged to the test set.",
          md_table(step10, 2), "Test set (model refitted on all training rows):", md_table(res_tab, 4),
          f"Reference costs on the test set: never flagging anything costs {never_cost:.1f} INR/1000 and flagging everything costs {flag_all_cost:.1f}. Test PR-AUC {test_pr_auc:.4f}, ROC-AUC {test_roc:.4f}."]

# ------------------------------------------------------------ task 15: SHAP (tree model)
xgb_name = "(e) XGBoost scale_pos_weight"
xgb_pipe = final if best_name == xgb_name else clone(approaches[xgb_name]).fit(train, y_tr)
pre = Pipeline(xgb_pipe.steps[:-1]); booster = xgb_pipe[-1]
Xte = pre.transform(test); fnames = pre.named_steps["prep"].get_feature_names_out()
expl = shap.TreeExplainer(booster)
sv = expl.shap_values(Xte)
base = float(np.ravel(expl.expected_value)[0])
margin = booster.predict(Xte, output_margin=True)
glob = pd.Series(np.abs(sv).mean(axis=0), index=fnames).sort_values(ascending=False).head(5).reset_index()
glob.columns = ["feature", "mean absolute SHAP (log-odds)"]
proba_x = xgb_pipe.predict_proba(test)[:, 1]
picks = {"highest predicted risk": int(np.argmax(proba_x)), "near the median": int(np.argsort(proba_x)[len(proba_x) // 2]), "lowest predicted risk": int(np.argmin(proba_x))}
feat_df = build_features(test, freq)
nice = {"num__distance_km": "distance_km", "num__rider_load": "rider_load", "num__order_value_inr": "order_value_inr", "num__dist_x_load": "dist_x_load"}
shap_rows, sentences = [], []
for label, i in picks.items():
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    top = np.argsort(-np.abs(sv[i]))[:3]
    contribs = []
    for j in top:
        n = fnames[j]
        raw = feat_df[n[5:]].iloc[i] if n.startswith("num__") and n[5:] in feat_df.columns else None
        contribs.append((n, sv[i][j], raw))
    shap_rows.append((label, int(test.order_id.iloc[i]), base, margin[i], proba_x[i],
                      "; ".join(f"{n} ({v:+.3f})" for n, v, _ in contribs)))
    parts_s = []
    for n, v, raw in contribs:
        what = n.split("__", 1)[1]
        parts_s.append(f"{what}{f' = {raw:.1f}' if raw is not None else ''} {'raises' if v > 0 else 'lowers'} the risk")
    risk = "a high" if proba_x[i] > 0.2 else ("a low" if proba_x[i] < 0.05 else "a moderate")
    sentences.append(f"- Order {int(test.order_id.iloc[i])} ({label}): the model gives it {risk} cancellation risk ({proba_x[i]:.1%}) because " + ", and ".join(parts_s) + ".")
print("SHAP additivity (base + sum SHAP == raw margin within 1e-4) passed for all three orders")
shap_tab = pd.DataFrame(shap_rows, columns=["order", "order_id", "base value", "raw margin (log-odds)", "probability", "top-3 contributions (log-odds)"])
parts += ["## 7. Explanation with SHAP (XGBoost, tree explainer)",
          "Global importance on the test set: the five features with the highest mean absolute SHAP value (log-odds):", md_table(glob, 4),
          "Three test orders. For every order `base value + sum of SHAP values` equals the model's raw output (`predict(X, output_margin=True)`, the log-odds margin) to within 1e-4 "
          "(asserted in the script):", md_table(shap_tab, 4), "\n".join(sentences)]

# ------------------------------------------------------------ task 16: save
path = "models/cancel_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
assert size_mb < 25 and final.steps[0][0] == "features"
re = joblib.load(path)
chk = test.dropna(subset=INPUT_COLUMNS).head(5)
assert np.allclose(re.predict_proba(chk)[:, 1], final.predict_proba(chk)[:, 1], atol=1e-9)
sha = sha256_file(path)
print(f"saved {path}: {size_mb:.3f} MB sha256 {sha}")
parts += ["## 8. Artefact", f"`models/cancel_pipeline.joblib` (preprocessing + {best_name}, `build_features` as first step): **{size_mb:.3f} MB**, SHA-256 `{sha}`; "
          "`models/cancel_threshold.json` stores the cost-optimal threshold. Never load a model file from an untrusted source."]
write_report("reports/partB_cancel_risk.md", parts)
print("wrote reports/partB_cancel_risk.md")
