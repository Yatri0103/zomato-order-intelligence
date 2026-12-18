# Part B, Stage 2 - Cancellation-risk classifier (rare event)

All figures are printed by `scripts/partB_cancel.py` (seed 42). Model choice, the resampling comparison and the threshold are decided on training data only (stratified 5-fold CV, `shuffle=True, random_state=42`, identical folds for every approach); test figures are reporting figures.

## 1. Framing and imbalance diagnostics

Positive class = `cancelled == 1` (the order falls apart before delivery). Business costs: a missed cancellation (false negative) costs INR 120, a flag on an order that would have been completed (false positive) costs INR 15.

| set | orders | not cancelled (0) | cancelled (1, positive class) | positive rate |
|---|---|---|---|---|
| train | 9568 | 8942 | 626 | 0.0654 |
| test | 2392 | 2235 | 157 | 0.0656 |

A dummy classifier that always predicts 'never cancelled' scores accuracy **0.9344** on the test set, and a no-skill classifier has a precision-recall AUC equal to the positive rate, **0.0656**.

Accuracy and ROC-AUC are poor headline metrics here because with about 6.5% positives a model that never flags anything is already about 93% accurate, and ROC-AUC is dominated by the huge number of true negatives, so it can look good while precision on the few flagged orders is poor. Precision-recall AUC looks only at the positive class (how many flagged orders are real and how many real cancellations are found), so it reflects the cost of the decision we actually care about.

## 2. Leakage audit with evidence

A plain logistic regression given `refund_issued` and `delivery_time_min` in addition to the usual features reaches a test ROC-AUC of **0.9981** (the same model without them: 0.8097; reporting figures). Such a result is too good to be true: `refund_issued` is recorded after the outcome (it is 1 for every cancelled order) and `delivery_time_min` only exists after delivery, so neither is available when the decision has to be made at order time. Both are removed and the leak-free feature set from Stage 1 (same `build_features`) is used for everything that follows.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier; no generalisable signal |
| customer_id | excluded | high-cardinality identifier; personal-data risk |
| cancelled | target | the label of this stage |
| refund_issued | excluded (new) | set to 1 for every cancelled order, i.e. recorded after the outcome; it nearly equals the label |
| delivery_time_min | excluded (new) | a delivery time only exists after the order is delivered; a cancelled order never gets a normal one, so it leaks the outcome |
| prep_time_min | excluded | actual kitchen time is known only after the food is ready, not at order time; `avg_prep_min` of the restaurant is used instead |
| rider_load | KEPT | orders already assigned to the rider is known when the order is placed and dispatched; same decision as Stage 1 |
| is_value_outlier | excluded | audit flag from Part A, redundant with order_value_inr |

## 3. Logistic regression at the default 0.5 threshold (test set, reporting figures)

| model | TN | FP | FN | TP | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| default | 2226 | 9 | 144 | 13 | 0.5909 | 0.0828 | 0.1453 |
| class_weight='balanced' | 1680 | 555 | 43 | 114 | 0.1704 | 0.7261 | 0.2760 |

Precision, recall and F1 were recomputed by hand from the confusion-matrix cells in the script and asserted equal to the library values (`precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`, `F1 = 2PR/(P+R)`).

Five test orders (highest and second-highest weighted-LR risk, two around the middle, lowest). A class prediction is only the probability cut at 0.5; the probability carries the ranking information that threshold tuning later uses:

| order_id | actual | default LR: class | default LR: probability | weighted LR: class | weighted LR: probability |
|---|---|---|---|---|---|
| 108498 | 1 | 1 | 0.8423 | 1 | 0.9896 |
| 108013 | 1 | 1 | 0.7352 | 1 | 0.9872 |
| 107640 | 0 | 0 | 0.0292 | 0 | 0.3258 |
| 103027 | 0 | 0 | 0.0348 | 0 | 0.3256 |
| 107441 | 0 | 0 | 0.0000 | 0 | 0.0045 |

Class weights inversely proportional to class frequency make errors on the rare class cost more during fitting, which raises recall at the price of many more false positives.

## 4. Resampling and weighting, compared inside the validation loop

Stratified 5-fold CV on the training set, same folds for every approach. Approach (c) uses `imblearn.pipeline.Pipeline([features, prep, SMOTE, LogisticRegression])`: SMOTE is a sampler step that only runs when the pipeline is *fitted* on a training fold; the validation fold and the test set are never oversampled and SMOTE is applied after preprocessing so synthetic points are made in the encoded feature space. Precision, recall and F1 are at the default 0.5 threshold.

| approach | precision | recall | F1 | PR-AUC (mean) | PR-AUC (fold std) | ROC-AUC |
|---|---|---|---|---|---|---|
| (a) LogReg default | 0.5141 | 0.0591 | 0.1056 | 0.2829 | 0.0317 | 0.7909 |
| (b) LogReg class weights | 0.1560 | 0.6933 | 0.2547 | 0.2701 | 0.0307 | 0.7882 |
| (c) LogReg + SMOTE (in-fold) | 0.1549 | 0.6853 | 0.2526 | 0.2713 | 0.0308 | 0.7859 |
| (d) RandomForest class weights | 0.2432 | 0.4010 | 0.3021 | 0.2475 | 0.0354 | 0.7723 |
| (e) XGBoost scale_pos_weight | 0.1952 | 0.5081 | 0.2819 | 0.2407 | 0.0239 | 0.7610 |

**Chosen by mean cross-validated PR-AUC: (a) LogReg default.** The two best means differ by 0.0116, which is less than one fold standard deviation (0.0317), so this is a **near-tie**; the stated criterion still picks (a) LogReg default.

## 5. Interpretable tree and pruning

| tree | depth | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|---|
| no depth limit | 29 | 1.0000 | 0.0904 | 0.9096 |
| pruned (max_depth=4, min_samples_leaf=50) | 4 | 0.2260 | 0.2109 | 0.0151 |

The unpruned tree memorises the training set (train PR-AUC 1.000) and generalises badly (test 0.090); pruning cuts the gap from 0.910 to 0.015. Root Gini impurity by hand, 1 - sum(p_k^2) with p = [0.9346, 0.0654]: **0.1222916096**; library root impurity 0.1222916096; assertion |difference| < 1e-9 passed.

Pruned tree rules (depth at most 4):

```
|--- num__dist_x_load <= 1.07
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.03
|   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.03
|   |   |   |--- cat__weather_heavy_rain <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.50
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__order_value_inr <= -0.06
|   |   |   |--- num__dist_x_load <= -0.57
|   |   |   |   |--- class: 0
|   |   |   |--- num__dist_x_load >  -0.57
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.06
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|--- num__dist_x_load >  1.07
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__dist_x_load <= 2.12
|   |   |   |--- num__order_value_inr <= 0.13
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.13
|   |   |   |   |--- class: 0
|   |   |--- num__dist_x_load >  2.12
|   |   |   |--- num__order_value_inr <= -0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.05
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rest_freq <= -0.37
|   |   |   |--- class: 0
|   |   |--- num__rest_freq >  -0.37
|   |   |   |--- num__rating <= -0.17
|   |   |   |   |--- class: 0
|   |   |   |--- num__rating >  -0.17
|   |   |   |   |--- class: 0
```

## 6. Threshold tuning by business cost

Expected cost = (120 x FN + 15 x FP) / N x 1000 (INR per 1,000 orders). Thresholds 0.05-0.95 in steps of 0.01 were swept on the **out-of-fold training predictions** of the chosen model ((a) LogReg default); every 0.10 is shown below (the full sweep is in the script output). The lowest-cost threshold is **0.13** (training OOF cost 5416.5 INR/1000). It is saved to `models/cancel_threshold.json` and applied unchanged to the test set.

| threshold | cost INR/1000 (training OOF) |
|---|---|
| 0.10 | 5556.02 |
| 0.20 | 6024.77 |
| 0.30 | 6551.53 |
| 0.40 | 7012.44 |
| 0.50 | 7445.13 |
| 0.60 | 7664.61 |
| 0.70 | 7769.65 |
| 0.80 | 7815.11 |
| 0.90 | 7851.17 |

Test set (model refitted on all training rows):

| threshold | test cost INR/1000 orders | recall | precision | confusion matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|
| chosen threshold 0.13 | 5104.5151 | 0.5414 | 0.2632 | [[1997, 238], [72, 85]] |
| default 0.50 | 7280.5184 | 0.0828 | 0.5909 | [[2226, 9], [144, 13]] |

Reference costs on the test set: never flagging anything costs 7876.3 INR/1000 and flagging everything costs 14015.5. Test PR-AUC 0.3334, ROC-AUC 0.8097.

## 7. Explanation with SHAP (XGBoost, tree explainer)

Global importance on the test set: the five features with the highest mean absolute SHAP value (log-odds):

| feature | mean absolute SHAP (log-odds) |
|---|---|
| num__dist_x_load | 0.4893 |
| num__order_value_inr | 0.4280 |
| cat__payment_mode_cod | 0.4183 |
| num__distance_km | 0.2719 |
| num__promo_used | 0.2565 |

Three test orders. For every order `base value + sum of SHAP values` equals the model's raw output (`predict(X, output_margin=True)`, the log-odds margin) to within 1e-4 (asserted in the script):

| order | order_id | base value | raw margin (log-odds) | probability | top-3 contributions (log-odds) |
|---|---|---|---|---|---|
| highest predicted risk | 106784 | 0.2152 | 3.3519 | 0.9662 | num__dist_x_load (+0.940); num__distance_km (+0.652); cat__payment_mode_cod (+0.628) |
| near the median | 101773 | 0.2152 | -1.3893 | 0.1995 | num__hour (-0.989); num__distance_km (-0.323); num__dist_x_load (+0.300) |
| lowest predicted risk | 104885 | 0.2152 | -5.3982 | 0.0045 | num__rating (-1.048); num__value_per_item (-0.722); num__dist_x_load (-0.682) |

- Order 106784 (highest predicted risk): the model gives it a high cancellation risk (96.6%) because dist_x_load = 43.1 raises the risk, and distance_km = 10.8 raises the risk, and payment_mode_cod raises the risk.
- Order 101773 (near the median): the model gives it a moderate cancellation risk (20.0%) because hour = 10.0 lowers the risk, and distance_km = 6.6 lowers the risk, and dist_x_load = 19.9 raises the risk.
- Order 104885 (lowest predicted risk): the model gives it a low cancellation risk (0.5%) because rating = 5.0 lowers the risk, and value_per_item = 160.5 lowers the risk, and dist_x_load = 1.8 lowers the risk.

## 8. Artefact

`models/cancel_pipeline.joblib` (preprocessing + (a) LogReg default, `build_features` as first step): **0.004 MB**, SHA-256 `33eac09c21980891054593c4579cadf2007893163f417462f06436a05fade5c6`; `models/cancel_threshold.json` stores the cost-optimal threshold. Never load a model file from an untrusted source.
