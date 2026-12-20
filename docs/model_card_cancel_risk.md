# Model card - cancellation-risk model

**Model:** `models/cancel_pipeline.joblib` (SHA-256 `33eac09c21980891054593c4579cadf2007893163f417462f06436a05fade5c6`), estimator `LogisticRegression`, first step `build_features`; decision threshold 0.13 (`models/cancel_threshold.json`).

## Intended use
Flag orders at placement that are likely to be cancelled so operations can send a confirmation message or call. The flag triggers a *contact*, never a penalty for the customer.

## Training data
`data/train.csv` (9,568 orders, 6.5% cancelled). Leak-free features only: `refund_issued` and `delivery_time_min` are excluded because they exist only after the outcome.

## Metrics (test set)
PR-AUC 0.333 (no-skill = 0.066). At threshold 0.13: recall 0.541, precision 0.263, F1 0.354, cost INR 5105 per 1,000 orders (INR 7281 at 0.5; never flagging: INR 7876).

By segment (city):

| city | orders | actual cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.135 | 0.424 | 0.115 | 0.200 |
| Delhi | 450 | 25 | 0.113 | 0.480 | 0.092 | 0.235 |
| Hyderabad | 426 | 29 | 0.136 | 0.655 | 0.098 | 0.328 |
| Mumbai | 525 | 29 | 0.173 | 0.655 | 0.145 | 0.209 |
| Pune | 473 | 41 | 0.112 | 0.512 | 0.074 | 0.396 |

## Limitations
Precision is low (most flagged orders would not have been cancelled); the model ranks risk, it does not predict individual cancellations. About 30 cancellations per city in the test set make per-city rates noisy. Synthetic data only.

## Ethical considerations
Selection rates differ by city by 0.061 (ratio 0.65); see `reports/partE_serving_and_responsible_ai.md`. Cash-on-delivery customers carry higher predicted risk, so an action that adds friction (for example forced prepayment) could disadvantage them; keep actions to a confirmation contact and review the band volumes regularly.
