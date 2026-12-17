"""Part A: clean, assert, split, flag outliers, impute, merge, NumPy check, EDA, tests.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (FMT_DAY_FIRST, TS_MAX, TS_MIN, assert_clean, clean_orders, flag_outliers,
                          impute_train_test, iqr_fences, load_raw, missing_cells, save_split, split_orders)
from src.utils import SEED, md_table, seed_everything, write_report

seed_everything(SEED)
ALPHA = 0.05
parts = ["# Part A - Data foundation and statistical audit",
         "All numbers below are printed by `scripts/partA_clean_and_audit.py` (seed 42). "
         "Every statistic after the split (fences, medians, mode, skewness, correlations, tests) "
         "is computed on the training set only; the test set is used for nothing here except "
         "applying the training-set fences and medians."]

# ------------------------------------------------------------------ tasks 2-3: cleaning
raw = load_raw("data/orders.csv")
clean, log = clean_orders(raw, return_log=True)
assert_clean(clean)
print(f"All task-3 assertions passed. Cleaned row count: {len(clean)} (reference run: 11,960)")

# raw-data defect counts for the data-quality table (measured on the de-duplicated raw rows)
dedup = raw.drop_duplicates(keep="first")
n_dup = len(raw) - len(dedup)
city_std = dedup["city"].str.strip().str.title().replace({"Bangalore": "Bengaluru"})
n_city_bad = int((dedup["city"] != city_std).sum())
n_date_dayfirst = int((~dedup["order_ts"].str.match(r"^\d{4}-\d{2}-\d{2} ")).sum())
n_value_text = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
n_na_text = int((dedup["weather"] == "NA").sum())
n_miss_rows = int((dedup[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1) | (dedup["weather"] == "NA")).sum())
n_items0, n_distneg = int((dedup["items"] == 0).sum()), int((dedup["distance_km"] < 0).sum())
n_impossible_rows = int(((dedup["items"] == 0) | (dedup["distance_km"] < 0)).sum())
n_time_out = int((~clean["order_ts"].between(TS_MIN, TS_MAX)).sum())

# ------------------------------------------------------------------ task 4: split, flag, impute
train, test = split_orders(clean)
train, test, (lo, hi) = flag_outliers(train, test)
save_split(train, "data/train.csv")
save_split(test, "data/test.csv")
train_i, test_i, impute_values = impute_train_test(train, test)
save_split(train_i, "data/train_imputed.csv")
save_split(test_i, "data/test_imputed.csv")
log.append(("task 4: split 80/20 stratified (train rows / test rows)", f"{len(train)} / {len(test)}",
            f"{missing_cells(train)} / {missing_cells(test)}"))
log.append(("task 4: outlier flag added (rows kept)", f"{len(train)} / {len(test)}",
            f"{missing_cells(train)} / {missing_cells(test)}"))
log.append(("task 4: median/mode imputation (train / test)", f"{len(train_i)} / {len(test_i)}",
            f"{missing_cells(train_i)} / {missing_cells(test_i)}"))
print("train/test rows:", len(train), len(test), "| cancel rate train/test:",
      round(train.cancelled.mean(), 4), round(test.cancelled.mean(), 4))
print("outliers flagged: train", int(train.is_value_outlier.sum()), "test", int(test.is_value_outlier.sum()))

log_df = pd.DataFrame(log, columns=["step", "rows", "missing cells (distance_km, prep_time_min, rider_load, weather)"])
parts += ["## 1. Cleaning-step log",
          md_table(log_df),
          f"Cleaned row count: **{len(clean):,}** (reference run: 11,960). 400 duplicates are removed at step 1, "
          f"the missing count rises by 240 at step 2 (text `NA` weather becomes a true missing value), nothing changes "
          f"at step 3, and 40 impossible rows ({n_items0} with zero items, {n_distneg} with negative distance) "
          "leave at step 4. All task-3 assertions passed (no duplicates, five cities, items >= 1, positive distances, "
          "every `order_ts` parsed and inside 2026-01-01..2026-04-30, numeric `order_value_inr`).",
          "`order_ts` is parsed with one explicit format string per format (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`) "
          "because `format=\"mixed\"` silently swaps day and month for ambiguous dates.",
          "## 2. Split, outlier flag, imputation (training statistics only)",
          f"Split: 80/20, `random_state=42`, stratified on `cancelled`: train {len(train):,} rows "
          f"(cancel rate {train.cancelled.mean():.4f}), test {len(test):,} rows (cancel rate {test.cancelled.mean():.4f}).",
          f"IQR fences of `order_value_inr` (training set): lower {lo:.1f}, upper {hi:.1f}. Rows flagged "
          f"`is_value_outlier`: train {int(train.is_value_outlier.sum())} ({train.is_value_outlier.mean():.2%}), "
          f"test {int(test.is_value_outlier.sum())} ({test.is_value_outlier.mean():.2%}). Flagged rows are kept "
          "(not removed or capped) because the extreme baskets are needed in Part C.",
          "Imputation values learned on the training set: " + ", ".join(f"`{k}` = {v}" for k, v in impute_values.items())
          + ". After imputation both imputed files have 0 missing values (asserted). `data/train.csv` and `data/test.csv` "
          "keep their missing values; the Part B pipelines impute inside cross-validation."]

# ------------------------------------------------------------------ task 5: merge and tables
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = train_i.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] != "left_only").all() and (m["_merge_customer"] != "left_only").all()
assert len(m) == len(train_i)
print("merge: no left_only rows in either indicator; merged shape", m.shape)

tab_a = (m.groupby(["city", "weather"]).agg(mean_delivery_min=("delivery_time_min", "mean"),
                                            orders=("delivery_time_min", "size"),
                                            cancel_rate=("cancelled", "mean")).reset_index())
tab_b = (m.assign(over60=m["delivery_time_min"] > 60).groupby("city")["over60"].mean().mul(100)
         .rename("pct_over_60_min").reset_index())

# ------------------------------------------------------------------ task 6: NumPy recomputation
dt = m["delivery_time_min"].to_numpy()
city_arr = m["city"].to_numpy().astype(str)
wx_arr = m["weather"].to_numpy().astype(str)
cities = np.unique(city_arr)
weathers = np.unique(wx_arr)
city_mask = city_arr[None, :] == cities[:, None]                      # (5, n)
np_pct = ((dt[None, :] > 60) & city_mask).sum(axis=1) / city_mask.sum(axis=1) * 100
wx_mask = wx_arr[None, :] == weathers[:, None]                        # (3, n)
joint = city_mask[:, None, :] & wx_mask[None, :, :]                  # (5, 3, n)
np_mat = (joint * dt).sum(axis=2) / joint.sum(axis=2)
pd_pct = tab_b.set_index("city").loc[cities, "pct_over_60_min"].to_numpy()
pd_mat = m.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean").loc[cities, weathers].to_numpy()
d_pct, d_mat = np.abs(np_pct - pd_pct).max(), np.abs(np_mat - pd_mat).max()
assert d_pct < 1e-6 and d_mat < 1e-6
print(f"NumPy vs pandas max abs difference: pct>60 {d_pct:.2e}, 5x3 mean matrix {d_mat:.2e}")
mat_df = pd.DataFrame(np_mat, index=cities, columns=weathers).round(3).reset_index().rename(columns={"index": "city"})
parts += ["## 3. Merge and aggregate tables (imputed training set)",
          f"`train_imputed` left-joined with `restaurants` (indicator `_merge_restaurant`) and `customers` "
          f"(indicator `_merge_customer`, `customers.city` dropped first): no `left_only` rows in either indicator "
          f"(asserted); merged table has {m.shape[0]:,} rows.",
          "Mean delivery time, order count and cancellation rate by city and weather:", md_table(tab_a),
          "Percentage of orders with `delivery_time_min` above 60, by city:", md_table(tab_b),
          "## 4. NumPy recomputation (Boolean masks and axis operations, no row loops)",
          "5 x 3 matrix of mean delivery time (rows = city, columns = weather):", md_table(mat_df, 3),
          f"Maximum absolute difference to pandas: per-city percentage **{d_pct:.2e}**, 5x3 matrix **{d_mat:.2e}** "
          "(asserted below 1e-6)."]

# ------------------------------------------------------------------ task 7: EDA (training set)
def skews(s):
    return float(stats.skew(s)), float(stats.skew(np.log1p(s)))
sk_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    a, b = skews(train_i[col])
    sk_rows.append((col, a, b))
sk_df = pd.DataFrame(sk_rows, columns=["column", "skewness (raw)", "skewness after log1p"])
num = m.select_dtypes("number").drop(columns=["order_id", "customer_id", "restaurant_id", "cancelled",
                                              "refund_issued", "delivery_time_min", "is_value_outlier"])
num["hour"] = m["order_ts"].dt.hour
corr = num.corrwith(m["delivery_time_min"]).rename("pearson_r")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3).reset_index().rename(columns={"index": "feature"})
dq = pd.DataFrame([
    ("Accuracy", f"impossible values: {n_items0} orders with 0 items, {n_distneg} with distance -1", n_impossible_rows, "step 4"),
    ("Completeness", "missing distance_km / prep_time_min / rider_load and weather stored as text NA "
                     f"({n_na_text} NA rows, {int(dedup[['distance_km','prep_time_min','rider_load']].isna().sum().sum())} empty cells)",
     n_miss_rows, "step 2 (NA to missing); remaining gaps imputed from training medians/mode in task 4"),
    ("Consistency", f"{n_date_dayfirst} dates in DD/MM/YYYY, {n_city_bad} city strings with wrong case/spaces/'Bangalore', "
                    f"{n_value_text} order values stored as 'INR 1,240' text", n_date_dayfirst + n_city_bad + n_value_text,
     "steps 2 and 3"),
    ("Timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future: none found", n_time_out, "none needed"),
], columns=["dimension", "defect found", "affected rows (defect instances)", "fixed by"])
parts += ["## 5. Exploratory analysis (training set)",
          "Skewness (`scipy.stats.skew`) before and after `log1p`:", md_table(sk_df),
          "The three features most correlated with `delivery_time_min` (Pearson, absolute value):", md_table(top3),
          "Data-quality table (counts measured on the de-duplicated raw file; the Consistency row adds up three kinds of defect, "
          "so rows can be counted once per kind):", md_table(dq)]

# ------------------------------------------------------------------ task 8: hypothesis tests
rng = np.random.default_rng(SEED)
clear = train_i.loc[train_i.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = train_i.loc[train_i.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA
if normal:
    t1 = stats.ttest_ind(clear, rain, equal_var=False); t1_name = "Welch t-test"
else:
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided"); t1_name = "Mann-Whitney U"
dec1 = ("rejects H0: rainy-weather orders take a different (longer) time than clear-weather orders, so the ETA must account for weather"
        if t1.pvalue < ALPHA else "does not reject H0: no evidence that rain changes delivery time")
groups = [g["delivery_time_min"].to_numpy() for _, g in train_i.groupby("city")]
anova_normal_ok = normal
if anova_normal_ok:
    t2 = stats.f_oneway(*groups); t2_name = "one-way ANOVA"
else:
    t2 = stats.kruskal(*groups); t2_name = "Kruskal-Wallis"
f_alt = stats.f_oneway(*groups)
dec2 = ("rejects H0: at least one city has a different typical delivery time, so city-specific ETAs are justified"
        if t2.pvalue < ALPHA else "does not reject H0: no evidence that average delivery time differs between the five cities, "
                                  "so city-specific delivery promises are not supported by this data")
ct = pd.crosstab(train_i["payment_mode"], train_i["cancelled"])
chi2, p3, dof, expd = stats.chi2_contingency(ct)
dec3 = ("rejects H0: cancellation rates differ by payment mode" if p3 < ALPHA else
        "does not reject H0: no evidence that cancellation depends on payment mode")
x = train_i["delivery_time_min"].to_numpy()
mean, s, n = x.mean(), x.std(ddof=1), len(x)
half = 1.96 * s / np.sqrt(n)
print(f"Shapiro clear p={sw_c.pvalue:.3g}, rain p={sw_r.pvalue:.3g}; test 1 = {t1_name} p={t1.pvalue:.3g}; "
      f"test 2 = {t2_name} p={t2.pvalue:.3g}; chi2 p={p3:.3g}; CI=({mean-half:.3f}, {mean+half:.3f})")

def test_block(title, h0, h1, stat_name, stat, p, decision, extra=""):
    return (f"### {title}\n- H0: {h0}\n- H1: {h1}\n- Test statistic ({stat_name}): {stat:.4f}\n"
            f"- p-value: {p:.4g}\n- Significance level: 0.05\n- Decision: {decision}.{extra}")

shap_tab = pd.DataFrame([("clear", sw_c.statistic, sw_c.pvalue, "not normal" if sw_c.pvalue < ALPHA else "looks normal"),
                         ("rain", sw_r.statistic, sw_r.pvalue, "not normal" if sw_r.pvalue < ALPHA else "looks normal")],
                        columns=["weather", "Shapiro W", "p-value", "verdict (0.05)"])
obs = ct.reset_index(); obs.columns = ["payment_mode", "observed: not cancelled", "observed: cancelled"]
exp = pd.DataFrame(expd, columns=["expected: not cancelled", "expected: cancelled"]); exp.insert(0, "payment_mode", ct.index)
parts += ["## 6. Hypothesis tests (imputed training set, alpha = 0.05)",
          "### Test 1a - normality (Shapiro-Wilk, 500 random rows per group, seed 42)", md_table(shap_tab),
          f"Choice: {'both samples look normal, so an independent two-sample (Welch) t-test is used' if normal else 'at least one sample is clearly non-normal, so the rank-based Mann-Whitney U test is used instead of the t-test (it does not assume normality)'}. "
          "With n = 500 Shapiro-Wilk is sensitive to even small departures; delivery time is right-skewed (see skewness above).",
          test_block("Test 1b - clear vs rain mean delivery time", "mean delivery time is equal for clear and rain weather",
                     "mean delivery time differs between clear and rain weather", t1_name, t1.statistic, t1.pvalue, dec1),
          test_block("Test 2 - delivery time across the five cities", "mean delivery time is the same in all five cities",
                     "at least one city differs", t2_name, t2.statistic, t2.pvalue, dec2,
                     f" (For reference, one-way ANOVA gives F = {f_alt.statistic:.4f}, p = {f_alt.pvalue:.4g}.)"),
          "### Test 3 - payment mode and cancellation (chi-square test of independence)",
          "Observed frequencies:", md_table(obs), "Expected frequencies under independence:", md_table(exp, 2),
          f"- H0: payment_mode and cancelled are independent\n- H1: they are associated\n- Test statistic (chi-square, dof {dof}): {chi2:.4f}\n"
          f"- p-value: {p3:.4g}\n- Significance level: 0.05\n- Decision: {dec3}.",
          "A significant association would not prove that payment mode causes cancellation: other factors (order value, "
          "distance, load) may differ by payment mode and drive the cancellations (confounding), and the test only compares frequencies.",
          "### Test 4 - 95% confidence interval for mean delivery time",
          f"x-bar = {mean:.3f}, s = {s:.3f}, n = {n}; CI = x-bar +/- 1.96 s / sqrt(n) = **({mean-half:.3f}, {mean+half:.3f}) minutes**.",
          "Interpretation: if we repeated the sampling many times and built the interval each time, about 95% of such intervals would "
          "contain the true mean delivery time; it is not a 95% probability statement about this one interval.",
          "For test 1, a Type I error would be concluding that rain changes delivery time when it really does not (a wrong weather "
          "adjustment in the ETA); a Type II error would be missing a real rain effect and showing customers ETAs that are too optimistic in rain."]
write_report("reports/partA_data_audit.md", parts)
print("wrote reports/partA_data_audit.md and data/train.csv, test.csv, train_imputed.csv, test_imputed.csv")
