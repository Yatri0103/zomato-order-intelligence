# Part B, Stage 1 - Delivery-time (ETA) regression

All figures are printed by `scripts/partB_eta.py` (seed 42). The test set is used only to report final figures (baseline, random-forest comparison and the single FINAL model); nothing was chosen with it.

## 1. Problem framing

**Business brief:** show customers a delivery time they can trust. **ML problem:** supervised regression of `delivery_time_min` (minutes from order to delivery) from information available when the estimate is shown. **Success metric:** RMSE in minutes (it penalises large misses, which hurt trust most); MAE and R-squared are shown as support. **Baseline:** predict the training-set mean (53.917 min) for every order; its test RMSE is **14.7496 min** (reporting figure only). **Success criterion:** the final model must cut test RMSE by at least 30 percent, i.e. reach a test RMSE of at most 10.3247 min.

## 2. Feature engineering and leakage register

`src/features.build_features(df, freq_counts)` joins `restaurants.csv`, extracts `hour` and a peak flag (19-21 inclusive), encodes the hour with sine and cosine, frequency-encodes `restaurant_id` from the training-set counts, and adds two interaction features (`dist_x_rain`, `dist_x_load`), a value-per-item ratio and a binned `distance_band` (short <= 2 km, medium <= 5 km, long above). It is the first step of every pipeline through `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so the counts travel inside the pickled pipeline and are never recomputed from new data. The counts use no target, so computing them once on the whole training set is acceptable. Imputation (median / most frequent), scaling and one-hot encoding (unknown categories ignored) are fitted inside the pipeline on training data only. Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier; carries no information about the delivery, can only be memorised |
| customer_id | excluded | high-cardinality identifier (1,800 values); personal-data risk and no generalisable signal |
| delivery_time_min | excluded | this is the target itself |
| cancelled | excluded | order outcome, unknown when the estimate is shown (and a cancelled order has no real delivery time) |
| refund_issued | excluded | recorded after the order outcome; leaks the outcome |
| prep_time_min | excluded | the actual kitchen time of this order is only known once the food is ready, i.e. after the estimate is shown; the restaurant's historical `avg_prep_min` (known in advance) is used instead |
| rider_load | KEPT | orders already assigned to the rider is system state known at dispatch, when the estimate is shown; it is therefore a legitimate serving input (Part E request field) |
| is_value_outlier | excluded | derived flag from Part A used only for audit; redundant with order_value_inr |
| order_ts / restaurant_id (raw) | replaced | used only through hour, peak flag, sine/cosine and the training-set restaurant frequency |

Rank check: the linear-family design matrix has 32 columns; with an intercept column it has 33 columns and `np.linalg.matrix_rank` = **33**, so it has full column rank.

## 3. Linear and distance-based models

Features are scaled inside the pipeline. kNN: k chosen from the odd values 3-31 by 5-fold cross-validation on the training set (shuffle, seed 42).

| k | mean CV RMSE | std |
|---|---|---|
| 3 | 7.9184 | 0.1689 |
| 5 | 7.5119 | 0.1903 |
| 7 | 7.3481 | 0.2152 |
| 9 | 7.2569 | 0.2249 |
| 11 | 7.2379 | 0.2220 |
| 13 | 7.2437 | 0.2313 |
| 15 | 7.2433 | 0.2303 |
| 17 | 7.2653 | 0.2395 |
| 19 | 7.2802 | 0.2396 |
| 21 | 7.2953 | 0.2522 |
| 23 | 7.3070 | 0.2579 |
| 25 | 7.3199 | 0.2556 |
| 27 | 7.3330 | 0.2659 |
| 29 | 7.3539 | 0.2666 |
| 31 | 7.3704 | 0.2660 |

Best k = **11**.

Linear regression, three largest coefficients by absolute value (numeric columns are standardised, so a coefficient is minutes per +1 standard deviation; a one-hot dummy is a difference from its baseline category, never an absolute effect):

| coefficient | value (min) | meaning |
|---|---|---|
| cat__weather_heavy_rain | 14.034 | orders with weather = heavy_rain take +14.03 min vs the baseline category `clear` of `weather` |
| num__distance_km | 11.260 | +1 standard deviation of distance_km (2.71 raw units) changes the ETA by +11.26 min (+4.153 min per raw unit), holding the other columns fixed |
| cat__weather_rain | 5.964 | orders with weather = rain take +5.96 min vs the baseline category `clear` of `weather` |

Several engineered features are correlated with each other (distance, its interactions and its band), so individual coefficients should be read together, not as isolated effects.

## 4. Regularisation (grid search, 5-fold CV)

Ridge and Lasso use 9 logarithmically spaced penalties each; ElasticNet searches 9 penalties x 3 `l1_ratio` values.

| model | chosen penalty | CV RMSE |
|---|---|---|
| Ridge | {"alpha": 0.31622776601683794} | 5.4182 |
| Lasso | {"alpha": 0.007498942093324558} | 5.4149 |
| ElasticNet | {"alpha": 0.0017782794100389228, "l1_ratio": 0.8} | 5.4172 |

Ridge grid:

| alpha | mean CV RMSE |
|---|---|
| 0.0100 | 5.4182 |
| 0.0562 | 5.4182 |
| 0.3162 | 5.4182 |
| 1.7783 | 5.4182 |
| 10.0000 | 5.4192 |
| 56.2341 | 5.4458 |
| 316.2278 | 5.6793 |
| 1778.2794 | 6.3477 |
| 10000.0000 | 8.6192 |

Lasso grid:

| alpha | mean CV RMSE |
|---|---|
| 0.0001 | 5.4181 |
| 0.0004 | 5.4178 |
| 0.0018 | 5.4168 |
| 0.0075 | 5.4149 |
| 0.0316 | 5.4177 |
| 0.1334 | 5.4983 |
| 0.5623 | 6.1183 |
| 2.3714 | 7.8006 |
| 10.0000 | 13.5031 |

ElasticNet grid:

| alpha | l1_ratio | mean CV RMSE |
|---|---|---|
| 0.0001 | 0.2000 | 5.4182 |
| 0.0001 | 0.5000 | 5.4182 |
| 0.0001 | 0.8000 | 5.4181 |
| 0.0004 | 0.2000 | 5.4182 |
| 0.0004 | 0.5000 | 5.4180 |
| 0.0004 | 0.8000 | 5.4179 |
| 0.0018 | 0.2000 | 5.4192 |
| 0.0018 | 0.5000 | 5.4180 |
| 0.0018 | 0.8000 | 5.4172 |
| 0.0075 | 0.2000 | 5.4377 |
| 0.0075 | 0.5000 | 5.4259 |
| 0.0075 | 0.8000 | 5.4177 |
| 0.0316 | 0.2000 | 5.5784 |
| 0.0316 | 0.5000 | 5.5140 |
| 0.0316 | 0.8000 | 5.4490 |
| 0.1334 | 0.2000 | 5.9889 |
| 0.1334 | 0.5000 | 5.8641 |
| 0.1334 | 0.8000 | 5.6903 |
| 0.5623 | 0.2000 | 6.9770 |
| 0.5623 | 0.5000 | 6.6909 |
| 0.5623 | 0.8000 | 6.3742 |
| 2.3714 | 0.2000 | 9.7718 |
| 2.3714 | 0.5000 | 9.3272 |
| 2.3714 | 0.8000 | 8.5279 |
| 10.0000 | 0.2000 | 13.0765 |
| 10.0000 | 0.5000 | 13.3955 |
| 10.0000 | 0.8000 | 13.6832 |

With the chosen Lasso penalty, **8 of 32 coefficients are exactly zero**: `num__rating`, `num__hour`, `num__hour_sin`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. A zeroed dummy means that category is no different from its baseline category. Lasso can set coefficients exactly to zero because its L1 penalty has a corner at zero: the optimum often sits where the penalty gradient (a constant) outweighs the loss gradient. Ridge's L2 penalty is smooth and its gradient shrinks towards zero as the coefficient does, so it shrinks coefficients but never reaches exactly zero.

## 5. Tree ensembles

ETA validation split (defined once in `src/features.eta_validation_split`): `train_test_split(train, test_size=0.2, random_state=42)` -> 7654 fit rows / 1914 validation rows. It is reused for every `val_rmse`, the random-forest comparison and XGBoost early stopping.

**Random forest** (200 trees, `min_samples_leaf=10`, out-of-bag scoring on the fit part): OOB R-squared **0.8380** vs R-squared on the ETA validation split **0.8340** (test R-squared, a reporting figure only: 0.8324). The two agree closely, so the OOB estimate is an honest internal check and the forest is not badly overfitting.

**XGBoost** with early stopping (patience 50, evaluated on the same ETA validation split): best iteration **162**, validation RMSE 5.5488. Early stopping is used only for this fit; every cross-validated XGBoost estimator uses a fixed `n_estimators`.

Five most important features of the random forest by two methods:

| rank | impurity importance | value  | permutation importance (validation split) | value |
|---|---|---|---|---|
| 1 | num__distance_km | 0.6792 | num__distance_km | 0.8052 |
| 2 | num__avg_prep_min | 0.1267 | num__avg_prep_min | 0.1984 |
| 3 | num__dist_x_rain | 0.0567 | num__dist_x_rain | 0.0847 |
| 4 | num__dist_x_load | 0.0462 | num__dist_x_load | 0.0675 |
| 5 | num__is_peak | 0.0227 | num__is_peak | 0.0386 |

The rankings can disagree because impurity importance is computed on training data and favours continuous or high-cardinality features that offer many split points, whereas permutation importance measures the loss of held-out accuracy when a feature is shuffled and is shared out between correlated features.

## 6. Validation protocol, tuning and experiment tracking

Protocol: 5-fold CV on the training set (shuffle, seed 42) for model comparison; the ETA validation split for `val_rmse`; the test set only once, for the single chosen model. Exhaustive grid search was used for Ridge, Lasso and ElasticNet and a randomised search (24 sampled configurations) for XGBoost. `experiments/experiment_log.csv` holds **77 runs plus one FINAL row**; `data_version` is the SHA-256 of `data/train.csv` (`074f6298b4c02ca670deee802549323b2545f3211f28fb55f6262017b5ce29de`).

Best eight runs by mean cross-validated RMSE (the selection criterion):

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| lasso_grid_03 | Lasso | 5.4149 | 0.1680 | 5.4098 |
| lasso_grid_02 | Lasso | 5.4168 | 0.1681 | 5.4134 |
| elasticnet_grid_08 | ElasticNet | 5.4172 | 0.1681 | 5.4123 |
| elasticnet_grid_11 | ElasticNet | 5.4177 | 0.1684 | 5.4072 |
| lasso_grid_04 | Lasso | 5.4177 | 0.1690 | 5.4049 |
| lasso_grid_01 | Lasso | 5.4178 | 0.1682 | 5.4149 |
| elasticnet_grid_05 | ElasticNet | 5.4179 | 0.1681 | 5.4146 |
| elasticnet_grid_04 | ElasticNet | 5.4180 | 0.1681 | 5.4141 |

The chosen configuration is `lasso_grid_03` (lowest mean CV RMSE). Because the data-generating ETA is close to a linear function of the inputs plus noise, regularised linear models are expected to compete with tree ensembles here; the table shows how close the top runs are, and when the gap is within one fold standard deviation the choice is a near-tie that the stated criterion resolves.

## 7. Test-set evaluation of the chosen model and error analysis

FINAL model `lasso_grid_03` on the test set: RMSE **5.5811**, MAE **4.1502**, R-squared **0.8568**. Baseline test RMSE 14.7496 -> reduction **62.2%**; target 30%: **MET** (numbers from the FINAL row of the experiment log).

Residuals (actual minus predicted): mean 0.0078 min, standard deviation 5.5811 min.

| segment type | segment | orders | RMSE (min) | residual std (min) |
|---|---|---|---|---|
| city | Bengaluru | 518 | 5.279 | 5.284 |
| city | Delhi | 450 | 5.478 | 5.481 |
| city | Hyderabad | 426 | 5.435 | 5.441 |
| city | Mumbai | 525 | 5.422 | 5.423 |
| city | Pune | 473 | 6.263 | 6.262 |
| distance band | short (<=2 km) | 540 | 4.186 | 4.187 |
| distance band | medium (>2 km and <= 5 km) | 1075 | 4.786 | 4.787 |
| distance band | long (>5 km) | 686 | 5.683 | 5.685 |
| distance band | distance missing | 91 | 14.169 | 14.166 |

Distance bands: short <= 2 km, medium > 2 and <= 5 km, long > 5 km; the 91 test orders with missing distance fall in no band and are reported on their own row. The residual spread **widens** with distance (4.19 -> 4.79 -> 5.68 min). The generator adds noise whose scale grows with distance, so long deliveries are inherently less predictable; the app should show a range (for example 'about 45-55 min') rather than one precise minute for long distances.

**Business reading:** a typical estimate is off by about 4.2 minutes (MAE), and 2 out of 3 estimates fall within about 5.6 minutes of the true time. **Limitations:** the model cannot see real kitchen delays or traffic, and is least reliable for the segment with the highest RMSE above (distance missing, 14.17 min). It was trained on four months of synthetic data from five cities, so it should be monitored for drift (Part E).

## 8. Artefact

`models/eta_pipeline.joblib` (`compress=3`): **0.004 MB** (limit 25 MB). SHA-256: `73ba1fd20baef42fa0d06f2aa9ed1982c0e66b6f960c9a380994d1a68edd0add`. It reloads and predicts five rows of `data/test.csv` (checked in the script). The first pipeline step is `build_features`. **Never load a model file (joblib/pickle) from an untrusted source: loading can execute arbitrary code.**
