"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta.py
The test set is touched only for reporting figures and for exactly one FINAL evaluation.
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.cleaning import read_split
from src.features import (CAT_FEATURES, DISTANCE_EDGES, DISTANCE_LABELS, INPUT_COLUMNS, LEAKAGE_COLUMNS, NUM_FEATURES,
                          eta_validation_split, get_freq_counts, make_pipeline)
from src.utils import SEED, md_table, seed_everything, sha256_file, write_report

warnings.filterwarnings("ignore")
seed_everything(SEED)
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))

train, test = read_split("data/train.csv"), read_split("data/test.csv")
TARGET = "delivery_time_min"
y_tr, y_te = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq = get_freq_counts(train)
data_version = sha256_file("data/train.csv")
fit_part, val_part = eta_validation_split(train)           # THE ETA validation split (80/20, seed 42)
y_fit, y_val = fit_part[TARGET].to_numpy(), val_part[TARGET].to_numpy()
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
mk = lambda model, linear: make_pipeline(model, freq, linear)
print(f"train {len(train)} test {len(test)} | ETA validation split: fit {len(fit_part)} / val {len(val_part)}")

parts = ["# Part B, Stage 1 - Delivery-time (ETA) regression",
         "All figures are printed by `scripts/partB_eta.py` (seed 42). The test set is used only to report final figures "
         "(baseline, random-forest comparison and the single FINAL model); nothing was chosen with it."]

# ------------------------------------------------------------ task 1: framing and baseline
base = mk(DummyRegressor(strategy="mean"), False).fit(train, y_tr)
base_rmse_test = rmse(y_te, base.predict(test))
target_rmse = 0.7 * base_rmse_test
print(f"baseline (training mean {y_tr.mean():.3f}) test RMSE {base_rmse_test:.4f}; 30% target <= {target_rmse:.4f}")
parts += ["## 1. Problem framing",
          "**Business brief:** show customers a delivery time they can trust. **ML problem:** supervised regression of "
          "`delivery_time_min` (minutes from order to delivery) from information available when the estimate is shown. "
          "**Success metric:** RMSE in minutes (it penalises large misses, which hurt trust most); MAE and R-squared are shown as support. "
          f"**Baseline:** predict the training-set mean ({y_tr.mean():.3f} min) for every order; its test RMSE is **{base_rmse_test:.4f} min** "
          "(reporting figure only). "
          f"**Success criterion:** the final model must cut test RMSE by at least 30 percent, i.e. reach a test RMSE of at most {target_rmse:.4f} min."]

# ------------------------------------------------------------ task 2: leakage register + rank
reg = pd.DataFrame([
    ("order_id", "excluded", "identifier; carries no information about the delivery, can only be memorised"),
    ("customer_id", "excluded", "high-cardinality identifier (1,800 values); personal-data risk and no generalisable signal"),
    ("delivery_time_min", "excluded", "this is the target itself"),
    ("cancelled", "excluded", "order outcome, unknown when the estimate is shown (and a cancelled order has no real delivery time)"),
    ("refund_issued", "excluded", "recorded after the order outcome; leaks the outcome"),
    ("prep_time_min", "excluded", "the actual kitchen time of this order is only known once the food is ready, i.e. after the estimate is shown; "
                                  "the restaurant's historical `avg_prep_min` (known in advance) is used instead"),
    ("rider_load", "KEPT", "orders already assigned to the rider is system state known at dispatch, when the estimate is shown; "
                           "it is therefore a legitimate serving input (Part E request field)"),
    ("is_value_outlier", "excluded", "derived flag from Part A used only for audit; redundant with order_value_inr"),
    ("order_ts / restaurant_id (raw)", "replaced", "used only through hour, peak flag, sine/cosine and the training-set restaurant frequency"),
], columns=["column", "decision", "reason"])
X_probe = mk(LinearRegression(), True)[:-1].fit(train, y_tr).transform(train)
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_probe)), X_probe])))
print(f"linear-family design matrix: columns {X_probe.shape[1]} + intercept = {X_probe.shape[1] + 1}, rank {rank}")
assert rank == X_probe.shape[1] + 1
parts += ["## 2. Feature engineering and leakage register",
          "`src/features.build_features(df, freq_counts)` joins `restaurants.csv`, extracts `hour` and a peak flag (19-21 inclusive), "
          "encodes the hour with sine and cosine, frequency-encodes `restaurant_id` from the training-set counts, and adds two interaction "
          "features (`dist_x_rain`, `dist_x_load`), a value-per-item ratio and a binned `distance_band` "
          f"(short <= {DISTANCE_EDGES[1]} km, medium <= {DISTANCE_EDGES[2]} km, long above). It is the first step of every pipeline through "
          "`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, so the counts travel inside the pickled pipeline and are "
          "never recomputed from new data. The counts use no target, so computing them once on the whole training set is acceptable. "
          "Imputation (median / most frequent), scaling and one-hot encoding (unknown categories ignored) are fitted inside the pipeline on training data only. "
          "Linear-family models use `OneHotEncoder(drop=\"first\")`; tree models keep every dummy.",
          md_table(reg),
          f"Rank check: the linear-family design matrix has {X_probe.shape[1]} columns; with an intercept column it has "
          f"{X_probe.shape[1] + 1} columns and `np.linalg.matrix_rank` = **{rank}**, so it has full column rank."]

# ------------------------------------------------------------ run logging machinery
log_rows, candidates = [], {}
def val_fit_rmse(pipe):
    return rmse(y_val, clone(pipe).fit(fit_part, y_fit).predict(val_part))
def log_run(run_id, name, pipe, params, cv_mean, cv_std, notes=""):
    v = val_fit_rmse(pipe)
    candidates[run_id] = (pipe, v, cv_mean)
    log_rows.append(dict(run_id=run_id, model=name, data_version=data_version, params_json=json.dumps(params, default=float, sort_keys=True),
                         cv_rmse_mean=cv_mean, cv_rmse_std=cv_std, val_rmse=v, test_rmse="", test_mae="", test_r2="", notes=notes))
def cv_stats(pipe):
    s = cross_validate(pipe, train, y_tr, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=2)["test_score"]
    return float(-s.mean()), float(s.std())
def log_cv_results(prefix, name, search, pipe_proto, notes=""):
    for i, p in enumerate(search.cv_results_["params"]):
        pr = {k.replace("model__", ""): v for k, v in p.items()}
        pipe = clone(pipe_proto).set_params(**p)
        log_run(f"{prefix}_{i:02d}", name, pipe, pr, float(-search.cv_results_["mean_test_score"][i]),
                float(search.cv_results_["std_test_score"][i]), notes)

m, s = cv_stats(base); log_run("baseline_mean", "DummyRegressor(mean)", base, {}, m, s, "training-mean baseline")

# ------------------------------------------------------------ task 3: linear + kNN
lin = mk(LinearRegression(), True); m, s = cv_stats(lin); log_run("linear_regression", "LinearRegression", lin, {}, m, s, "drop=first")
lin.fit(train, y_tr)
names = lin[:-1].named_steps["prep"].get_feature_names_out()
coef = lin[-1].coef_
scales = dict(zip(NUM_FEATURES, lin[:-1].named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_))
ohe = lin[:-1].named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
baseline_cat = {c: ohe.categories_[i][ohe.drop_idx_[i]] for i, c in enumerate(CAT_FEATURES)}
order = np.argsort(-np.abs(coef))[:3]
rows = []
for j in order:
    n = names[j]
    if n.startswith("num__"):
        f = n[5:]
        rows.append((n, coef[j], f"+1 standard deviation of {f} ({scales[f]:.3g} raw units) changes the ETA by {coef[j]:+.2f} min "
                                 f"({coef[j] / scales[f]:+.3f} min per raw unit), holding the other columns fixed"))
    else:
        rest_name = n[5:]
        c = next(cf for cf in CAT_FEATURES if rest_name.startswith(cf + "_"))
        level = rest_name[len(c) + 1:]
        rows.append((n, coef[j], f"orders with {c} = {level} take {coef[j]:+.2f} min vs the baseline category `{baseline_cat[c]}` of `{c}`"))
coef_tab = pd.DataFrame(rows, columns=["coefficient", "value (min)", "meaning"])
knn_search = GridSearchCV(mk(KNeighborsRegressor(), False), {"model__n_neighbors": list(range(3, 32, 2))}, cv=cv,
                          scoring="neg_root_mean_squared_error", n_jobs=2).fit(train, y_tr)
knn_tab = pd.DataFrame({"k": knn_search.cv_results_["param_model__n_neighbors"].astype(int),
                        "mean CV RMSE": -knn_search.cv_results_["mean_test_score"],
                        "std": knn_search.cv_results_["std_test_score"]})
best_k = int(knn_search.best_params_["model__n_neighbors"])
log_run("knn_best_k", "KNeighborsRegressor", knn_search.best_estimator_, {"n_neighbors": best_k},
        float(-knn_search.best_score_), float(knn_tab.loc[knn_tab.k == best_k, "std"].iloc[0]), "k chosen by 5-fold CV (odd 3..31)")
print("kNN best k", best_k, "CV RMSE", round(-knn_search.best_score_, 4))
parts += ["## 3. Linear and distance-based models",
          "Features are scaled inside the pipeline. kNN: k chosen from the odd values 3-31 by 5-fold cross-validation on the training set (shuffle, seed 42).",
          md_table(knn_tab), f"Best k = **{best_k}**.",
          "Linear regression, three largest coefficients by absolute value (numeric columns are standardised, so a coefficient is minutes per +1 standard deviation; "
          "a one-hot dummy is a difference from its baseline category, never an absolute effect):", md_table(coef_tab, 3),
          "Several engineered features are correlated with each other (distance, its interactions and its band), so individual coefficients should be read "
          "together, not as isolated effects."]

# ------------------------------------------------------------ task 4: regularisation
ridge_grid = np.logspace(-2, 4, 9); l_grid = np.logspace(-4, 1, 9)
searches = {}
for nm, est, grid in [("Ridge", Ridge(random_state=SEED), {"model__alpha": ridge_grid}),
                      ("Lasso", Lasso(max_iter=50000, random_state=SEED), {"model__alpha": l_grid}),
                      ("ElasticNet", ElasticNet(max_iter=50000, random_state=SEED), {"model__alpha": l_grid, "model__l1_ratio": [0.2, 0.5, 0.8]})]:
    proto = mk(est, True)
    gs = GridSearchCV(proto, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=2).fit(train, y_tr)   # exhaustive grid
    searches[nm] = gs
    log_cv_results(f"{nm.lower()}_grid", nm, gs, proto, "exhaustive grid search (5-fold CV)")
    print(f"{nm}: best {gs.best_params_}, CV RMSE {-gs.best_score_:.4f}")
reg_tab = pd.DataFrame([(nm, json.dumps({k.replace('model__', ''): float(v) for k, v in g.best_params_.items()}), -g.best_score_)
                        for nm, g in searches.items()], columns=["model", "chosen penalty", "CV RMSE"])
grid_tabs = {nm: pd.DataFrame({**{k.replace("model__", ""): g.cv_results_["param_" + k].astype(float) for k in g.param_grid},
                               "mean CV RMSE": -g.cv_results_["mean_test_score"]}) for nm, g in searches.items()}
lasso_pipe = searches["Lasso"].best_estimator_
lcoef = lasso_pipe[-1].coef_; lnames = lasso_pipe[:-1].named_steps["prep"].get_feature_names_out()
zeroed = [n for n, c in zip(lnames, lcoef) if c == 0.0]
parts += ["## 4. Regularisation (grid search, 5-fold CV)",
          f"Ridge and Lasso use {len(ridge_grid)} logarithmically spaced penalties each; ElasticNet searches {len(l_grid)} penalties x 3 `l1_ratio` values.",
          md_table(reg_tab), "Ridge grid:", md_table(grid_tabs["Ridge"], 4), "Lasso grid:", md_table(grid_tabs["Lasso"], 4),
          "ElasticNet grid:", md_table(grid_tabs["ElasticNet"], 4),
          f"With the chosen Lasso penalty, **{len(zeroed)} of {len(lcoef)} coefficients are exactly zero**: "
          + (", ".join(f"`{z}`" for z in zeroed) if zeroed else "none") + ". A zeroed dummy means that category is no different from its baseline category. "
          "Lasso can set coefficients exactly to zero because its L1 penalty has a corner at zero: the optimum often sits where the penalty gradient (a constant) "
          "outweighs the loss gradient. Ridge's L2 penalty is smooth and its gradient shrinks towards zero as the coefficient does, so it shrinks coefficients but never reaches exactly zero."]

# ------------------------------------------------------------ task 5: trees
rf_proto = mk(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True, n_jobs=2, random_state=SEED), False)
rf_val = clone(rf_proto).fit(fit_part, y_fit)
oob_r2 = float(rf_val[-1].oob_score_); val_r2 = r2_score(y_val, rf_val.predict(val_part)); rf_test_r2 = r2_score(y_te, rf_val.predict(test))
print(f"RF OOB R2 {oob_r2:.4f} | ETA validation R2 {val_r2:.4f} | (test R2 reporting figure {rf_test_r2:.4f})")
pre_fit = Pipeline(rf_val.steps[:-1])
Xf, Xv = pre_fit.transform(fit_part), pre_fit.transform(val_part)
fn = pre_fit.named_steps["prep"].get_feature_names_out()
rf_model = rf_val[-1]
imp = pd.Series(rf_model.feature_importances_, index=fn).sort_values(ascending=False).head(5)
perm = permutation_importance(rf_model, Xv, y_val, n_repeats=5, random_state=SEED, n_jobs=2)
perm_s = pd.Series(perm.importances_mean, index=fn).sort_values(ascending=False).head(5)
imp_tab = pd.DataFrame({"rank": range(1, 6), "impurity importance": imp.index, "value ": imp.values,
                        "permutation importance (validation split)": perm_s.index, "value": perm_s.values})
for i, rf_params in enumerate([dict(min_samples_leaf=5), dict(min_samples_leaf=10), dict(min_samples_leaf=20)]):
    est = RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=SEED, **rf_params)
    p = mk(est, False); m, s = cv_stats(p)
    log_run(f"random_forest_{i}", "RandomForestRegressor", p, dict(n_estimators=200, **rf_params), m, s, "full one-hot")
dt = mk(DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=SEED), False); m, s = cv_stats(dt)
log_run("decision_tree", "DecisionTreeRegressor", dt, dict(max_depth=8, min_samples_leaf=20), m, s, "single tree comparison")
# XGBoost with early stopping on the SAME ETA validation split (never inside CV)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, early_stopping_rounds=50,
                      eval_metric="rmse", n_jobs=2, random_state=SEED, tree_method="hist")
xgb_es.fit(Xf, y_fit, eval_set=[(Xv, y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
xgb_es_val_rmse = rmse(y_val, xgb_es.predict(Xv))
print(f"XGBoost early stopping: best iteration {best_iter}, validation RMSE {xgb_es_val_rmse:.4f}")
xgb_fixed = mk(XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, n_jobs=2,
                            random_state=SEED, tree_method="hist"), False)
m, s = cv_stats(xgb_fixed)
log_run("xgboost_early_stop_iter", "XGBRegressor", xgb_fixed, dict(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4),
        m, s, "n_estimators from early stopping on the ETA validation split; no early stopping inside CV")
# randomised search (>= 20 sampled configurations) for XGBoost, no early stopping inside CV
xgb_proto = mk(XGBRegressor(n_jobs=2, random_state=SEED, tree_method="hist"), False)
dist = {"model__n_estimators": randint(100, 500), "model__learning_rate": loguniform(0.02, 0.3), "model__max_depth": randint(2, 7),
        "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 10),
        "model__reg_lambda": loguniform(0.1, 20)}
rs = RandomizedSearchCV(xgb_proto, dist, n_iter=24, cv=cv, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=2).fit(train, y_tr)
log_cv_results("xgb_random", "XGBRegressor", rs, xgb_proto, "randomised search (24 sampled configs), 5-fold CV")
print(f"XGB randomised search best CV RMSE {-rs.best_score_:.4f}")
parts += ["## 5. Tree ensembles",
          f"ETA validation split (defined once in `src/features.eta_validation_split`): `train_test_split(train, test_size=0.2, random_state=42)` -> "
          f"{len(fit_part)} fit rows / {len(val_part)} validation rows. It is reused for every `val_rmse`, the random-forest comparison and XGBoost early stopping.",
          f"**Random forest** (200 trees, `min_samples_leaf=10`, out-of-bag scoring on the fit part): OOB R-squared **{oob_r2:.4f}** vs R-squared on the ETA validation split "
          f"**{val_r2:.4f}** (test R-squared, a reporting figure only: {rf_test_r2:.4f}). The two agree closely, so the OOB estimate is an honest internal check and "
          "the forest is not badly overfitting.",
          f"**XGBoost** with early stopping (patience 50, evaluated on the same ETA validation split): best iteration **{best_iter}**, validation RMSE {xgb_es_val_rmse:.4f}. "
          "Early stopping is used only for this fit; every cross-validated XGBoost estimator uses a fixed `n_estimators`.",
          "Five most important features of the random forest by two methods:", md_table(imp_tab, 4),
          "The rankings can disagree because impurity importance is computed on training data and favours continuous or high-cardinality features that offer many split points, "
          "whereas permutation importance measures the loss of held-out accuracy when a feature is shuffled and is shared out between correlated features."]

# ------------------------------------------------------------ task 6: selection (CV only) and FINAL
log_df = pd.DataFrame(log_rows)
assert len(log_df) >= 12
cand = log_df[log_df.run_id != "baseline_mean"].sort_values("cv_rmse_mean")
best_id = cand.iloc[0].run_id
best_pipe, best_val, best_cv = candidates[best_id]
print("chosen run (lowest mean CV RMSE):", best_id, round(best_cv, 4))
final = clone(best_pipe).fit(train, y_tr)                       # refit on the whole training set
pred_te = final.predict(test)                                    # the single test evaluation
f_rmse, f_mae, f_r2 = rmse(y_te, pred_te), mean_absolute_error(y_te, pred_te), r2_score(y_te, pred_te)
final_row = dict(log_rows[[r["run_id"] for r in log_rows].index(best_id)])
final_row.update(run_id="FINAL", test_rmse=f_rmse, test_mae=f_mae, test_r2=f_r2, val_rmse=best_val,
                 notes=f"chosen configuration = {best_id}; refit on all training rows; single test evaluation")
log_df = pd.concat([log_df, pd.DataFrame([final_row])], ignore_index=True)
cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
log_df[cols].to_csv("experiments/experiment_log.csv", index=False)
assert (log_df.data_version == data_version).all() and len(data_version) == 64
assert (log_df.test_rmse != "").sum() == 1 and log_df.iloc[-1].run_id == "FINAL"
reduction = 1 - f_rmse / base_rmse_test
print(f"FINAL {best_id}: test RMSE {f_rmse:.4f} MAE {f_mae:.4f} R2 {f_r2:.4f} | reduction vs baseline {reduction:.1%} (target 30%)")
top = cand.head(8)[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
parts += ["## 6. Validation protocol, tuning and experiment tracking",
          f"Protocol: 5-fold CV on the training set (shuffle, seed 42) for model comparison; the ETA validation split for `val_rmse`; the test set only once, for the single "
          f"chosen model. Exhaustive grid search was used for Ridge, Lasso and ElasticNet and a randomised search (24 sampled configurations) for XGBoost. "
          f"`experiments/experiment_log.csv` holds **{len(log_df) - 1} runs plus one FINAL row**; `data_version` is the SHA-256 of `data/train.csv` (`{data_version}`).",
          "Best eight runs by mean cross-validated RMSE (the selection criterion):", md_table(top, 4),
          f"The chosen configuration is `{best_id}` (lowest mean CV RMSE). Because the data-generating ETA is close to a linear function of the inputs plus noise, "
          "regularised linear models are expected to compete with tree ensembles here; the table shows how close the top runs are, and when the gap is within one fold "
          "standard deviation the choice is a near-tie that the stated criterion resolves."]

# ------------------------------------------------------------ task 7: residual and segment analysis
res = y_te - pred_te
band = pd.cut(test["distance_km"], bins=DISTANCE_EDGES, labels=DISTANCE_LABELS, right=True)
seg_rows = []
for c, g in test.assign(res=res).groupby("city"):
    seg_rows.append(("city", c, len(g), np.sqrt((g.res ** 2).mean()), g.res.std()))
for b in DISTANCE_LABELS:
    g = test.assign(res=res)[band == b]
    seg_rows.append(("distance band", f"{b} ({'<=' if b == 'short' else '>'}{ {'short': 2, 'medium': 2, 'long': 5}[b]} km{' and <= 5 km' if b == 'medium' else ''})",
                     len(g), np.sqrt((g.res ** 2).mean()), g.res.std()))
g = test.assign(res=res)[test.distance_km.isna()]
seg_rows.append(("distance band", "distance missing", len(g), np.sqrt((g.res ** 2).mean()), g.res.std()))
seg_tab = pd.DataFrame(seg_rows, columns=["segment type", "segment", "orders", "RMSE (min)", "residual std (min)"])
bstd = [r[4] for r in seg_rows if r[0] == "distance band" and not r[1].startswith("distance missing")]
widening = bstd[0] < bstd[1] < bstd[2]
worst = seg_tab.sort_values("RMSE (min)", ascending=False).iloc[0]
parts += ["## 7. Test-set evaluation of the chosen model and error analysis",
          f"FINAL model `{best_id}` on the test set: RMSE **{f_rmse:.4f}**, MAE **{f_mae:.4f}**, R-squared **{f_r2:.4f}**. Baseline test RMSE {base_rmse_test:.4f} "
          f"-> reduction **{reduction:.1%}**; target 30%: **{'MET' if reduction >= 0.30 else 'NOT MET'}** (numbers from the FINAL row of the experiment log).",
          f"Residuals (actual minus predicted): mean {res.mean():.4f} min, standard deviation {res.std():.4f} min.",
          md_table(seg_tab, 3),
          f"Distance bands: short <= 2 km, medium > 2 and <= 5 km, long > 5 km; the {int(test.distance_km.isna().sum())} test orders with missing distance fall in no band "
          "and are reported on their own row. "
          + (f"The residual spread **widens** with distance ({bstd[0]:.2f} -> {bstd[1]:.2f} -> {bstd[2]:.2f} min). " if widening else
             f"The residual spread by band is {bstd[0]:.2f}, {bstd[1]:.2f}, {bstd[2]:.2f} min, which is not a clean widening pattern. ")
          + "The generator adds noise whose scale grows with distance, so long deliveries are inherently less predictable; the app should show a range "
          "(for example 'about 45-55 min') rather than one precise minute for long distances.",
          f"**Business reading:** a typical estimate is off by about {f_mae:.1f} minutes (MAE), and 2 out of 3 estimates fall within about {res.std():.1f} minutes of the true time. "
          f"**Limitations:** the model cannot see real kitchen delays or traffic, and is least reliable for the segment with the highest RMSE above ({worst['segment']}, "
          f"{worst['RMSE (min)']:.2f} min). It was trained on four months of synthetic data from five cities, so it should be monitored for drift (Part E)."]

# ------------------------------------------------------------ task 8: artefact
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size_mb = __import__("os").path.getsize(path) / 1e6
assert size_mb < 25
reloaded = joblib.load(path)
five = test.dropna(subset=INPUT_COLUMNS).head(5)
assert np.allclose(reloaded.predict(five), final.predict(five), atol=1e-9) and (reloaded.predict(five) > 0).all()
assert reloaded.steps[0][0] == "features"
sha = sha256_file(path)
print(f"saved {path}: {size_mb:.3f} MB, sha256 {sha}; reload predicts 5 test rows: {np.round(reloaded.predict(five), 2).tolist()}")
parts += ["## 8. Artefact",
          f"`models/eta_pipeline.joblib` (`compress=3`): **{size_mb:.3f} MB** (limit 25 MB). SHA-256: `{sha}`. It reloads and predicts five rows of `data/test.csv` "
          "(checked in the script). The first pipeline step is `build_features`. **Never load a model file (joblib/pickle) from an untrusted source: loading can execute arbitrary code.**"]
write_report("reports/partB_eta_model.md", parts)
print("wrote reports/partB_eta_model.md and experiments/experiment_log.csv")
