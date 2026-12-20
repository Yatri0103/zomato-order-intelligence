# Model card - ETA (delivery-time) model

**Model:** `models/eta_pipeline.joblib` (SHA-256 `73ba1fd20baef42fa0d06f2aa9ed1982c0e66b6f960c9a380994d1a68edd0add`), estimator `Lasso` ({"alpha": 0.007498942093324558}), first step `build_features`.

## Intended use
Show a customer an estimated delivery time at order placement for quick-commerce orders in five Indian cities. Not for staff performance management, and not for promises with financial penalties without a margin.

## Training data
`data/train.csv` (9,568 cleaned synthetic orders, Jan-Apr 2026; SHA-256 `074f6298b4c02ca670deee802549323b2545f3211f28fb55f6262017b5ce29de`). Features known when the estimate is shown: restaurant attributes, order basket, distance, rider load, weather, payment mode, time of day. `prep_time_min` is excluded (known only after the food is ready).

## Metrics (test set, single evaluation)
Overall: RMSE 5.581 min, MAE 4.150 min, R-squared 0.857; the training-mean baseline's test RMSE is 14.75 min (see `reports/partB_eta_model.md`).

By segment:

| segment | RMSE (min) |
|---|---|
| city Bengaluru | 5.279 |
| city Delhi | 5.478 |
| city Hyderabad | 5.435 |
| city Mumbai | 5.422 |
| city Pune | 6.263 |
| distance short | 4.186 |
| distance medium | 4.786 |
| distance long | 5.683 |

## Limitations
Trained on synthetic data from one generator: real traffic, kitchen delays and festivals are not represented. Errors are larger for longer distances (noise grows with distance), so a range is safer than a single minute. Distance missing at request time is imputed with the training median.

## Ethical considerations
An over-optimistic ETA hurts customers and riders (pressure to speed). Use the estimate for display, not to penalise riders. No personal identifiers are used as features. Monitor drift (PSI) per city and weather.
