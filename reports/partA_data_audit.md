# Part A - Data foundation and statistical audit

All numbers below are printed by `scripts/partA_clean_and_audit.py` (seed 42). Every statistic after the split (fences, medians, mode, skewness, correlations, tests) is computed on the training set only; the test set is used for nothing here except applying the training-set fences and medians.

## 1. Cleaning-step log

| step | rows | missing cells (distance_km, prep_time_min, rider_load, weather) |
|---|---|---|
| raw file | 12400 | 1245 |
| cleaning step 1: remove exact duplicates | 12000 | 1200 |
| cleaning step 2: standardise strings (city, NA weather) | 12000 | 1440 |
| cleaning step 3: correct types (value, order_ts) | 12000 | 1440 |
| cleaning step 4: remove impossible values | 11960 | 1437 |
| task 4: split 80/20 stratified (train rows / test rows) | 9568 / 2392 | 1148 / 289 |
| task 4: outlier flag added (rows kept) | 9568 / 2392 | 1148 / 289 |
| task 4: median/mode imputation (train / test) | 9568 / 2392 | 0 / 0 |

Cleaned row count: **11,960** (reference run: 11,960). 400 duplicates are removed at step 1, the missing count rises by 240 at step 2 (text `NA` weather becomes a true missing value), nothing changes at step 3, and 40 impossible rows (25 with zero items, 15 with negative distance) leave at step 4. All task-3 assertions passed (no duplicates, five cities, items >= 1, positive distances, every `order_ts` parsed and inside 2026-01-01..2026-04-30, numeric `order_value_inr`).

`order_ts` is parsed with one explicit format string per format (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`) because `format="mixed"` silently swaps day and month for ambiguous dates.

## 2. Split, outlier flag, imputation (training statistics only)

Split: 80/20, `random_state=42`, stratified on `cancelled`: train 9,568 rows (cancel rate 0.0654), test 2,392 rows (cancel rate 0.0656).

IQR fences of `order_value_inr` (training set): lower -589.0, upper 2059.0. Rows flagged `is_value_outlier`: train 124 (1.30%), test 30 (1.25%). Flagged rows are kept (not removed or capped) because the extreme baskets are needed in Part C.

Imputation values learned on the training set: `distance_km` = 3.56, `prep_time_min` = 18.2, `rider_load` = 2.0, `weather` = clear. After imputation both imputed files have 0 missing values (asserted). `data/train.csv` and `data/test.csv` keep their missing values; the Part B pipelines impute inside cross-validation.

## 3. Merge and aggregate tables (imputed training set)

`train_imputed` left-joined with `restaurants` (indicator `_merge_restaurant`) and `customers` (indicator `_merge_customer`, `customers.city` dropped first): no `left_only` rows in either indicator (asserted); merged table has 9,568 rows.

Mean delivery time, order count and cancellation rate by city and weather:

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

Percentage of orders with `delivery_time_min` above 60, by city:

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy recomputation (Boolean masks and axis operations, no row loops)

5 x 3 matrix of mean delivery time (rows = city, columns = weather):

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.683 | 65.616 | 57.988 |
| Delhi | 51.388 | 64.714 | 57.213 |
| Hyderabad | 51.418 | 65.839 | 56.650 |
| Mumbai | 51.495 | 64.611 | 58.150 |
| Pune | 51.621 | 67.694 | 57.215 |

Maximum absolute difference to pandas: per-city percentage **0.00e+00**, 5x3 matrix **1.42e-14** (asserted below 1e-6).

## 5. Exploratory analysis (training set)

Skewness (`scipy.stats.skew`) before and after `log1p`:

| column | skewness (raw) | skewness after log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

The three features most correlated with `delivery_time_min` (Pearson, absolute value):

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

Data-quality table (counts measured on the de-duplicated raw file; the Consistency row adds up three kinds of defect, so rows can be counted once per kind):

| dimension | defect found | affected rows (defect instances) | fixed by |
|---|---|---|---|
| Accuracy | impossible values: 25 orders with 0 items, 15 with distance -1 | 40 | step 4 |
| Completeness | missing distance_km / prep_time_min / rider_load and weather stored as text NA (240 NA rows, 1200 empty cells) | 1382 | step 2 (NA to missing); remaining gaps imputed from training medians/mode in task 4 |
| Consistency | 2400 dates in DD/MM/YYYY, 1438 city strings with wrong case/spaces/'Bangalore', 1200 order values stored as 'INR 1,240' text | 5038 | steps 2 and 3 |
| Timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future: none found | 0 | none needed |

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1a - normality (Shapiro-Wilk, 500 random rows per group, seed 42)

| weather | Shapiro W | p-value | verdict (0.05) |
|---|---|---|---|
| clear | 0.9658 | 0.0000 | not normal |
| rain | 0.9823 | 0.0000 | not normal |

Choice: at least one sample is clearly non-normal, so the rank-based Mann-Whitney U test is used instead of the t-test (it does not assume normality). With n = 500 Shapiro-Wilk is sensitive to even small departures; delivery time is right-skewed (see skewness above).

### Test 1b - clear vs rain mean delivery time
- H0: mean delivery time is equal for clear and rain weather
- H1: mean delivery time differs between clear and rain weather
- Test statistic (Mann-Whitney U): 89128.5000
- p-value: 3.996e-15
- Significance level: 0.05
- Decision: rejects H0: rainy-weather orders take a different (longer) time than clear-weather orders, so the ETA must account for weather.

### Test 2 - delivery time across the five cities
- H0: mean delivery time is the same in all five cities
- H1: at least one city differs
- Test statistic (Kruskal-Wallis): 2.9936
- p-value: 0.5589
- Significance level: 0.05
- Decision: does not reject H0: no evidence that average delivery time differs between the five cities, so city-specific delivery promises are not supported by this data. (For reference, one-way ANOVA gives F = 0.6622, p = 0.6182.)

### Test 3 - payment mode and cancellation (chi-square test of independence)

Observed frequencies:

| payment_mode | observed: not cancelled | observed: cancelled |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | expected: not cancelled | expected: cancelled |
|---|---|---|
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

- H0: payment_mode and cancelled are independent
- H1: they are associated
- Test statistic (chi-square, dof 3): 182.2249
- p-value: 2.917e-39
- Significance level: 0.05
- Decision: rejects H0: cancellation rates differ by payment mode.

A significant association would not prove that payment mode causes cancellation: other factors (order value, distance, load) may differ by payment mode and drive the cancellations (confounding), and the test only compares frequencies.

### Test 4 - 95% confidence interval for mean delivery time

x-bar = 53.917, s = 14.557, n = 9568; CI = x-bar +/- 1.96 s / sqrt(n) = **(53.625, 54.208) minutes**.

Interpretation: if we repeated the sampling many times and built the interval each time, about 95% of such intervals would contain the true mean delivery time; it is not a 95% probability statement about this one interval.

For test 1, a Type I error would be concluding that rain changes delivery time when it really does not (a wrong weather adjustment in the ETA); a Type II error would be missing a real rain effect and showing customers ETAs that are too optimistic in rain.
