# Part C - Customer segmentation, anomaly detection and restaurant recommendation

All figures are printed by `scripts/partC_customer_intelligence.py` (seed 42).

## 1. Segmentation (K-Means, 10 initialisations, seed 42)

The four behavioural columns of `customers.csv` are standardised (mean 0, std 1), then K-Means is run for K = 2 to 7. The Dunn index is computed from its definition (minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster) on all 1,800 x 1,800 pairwise distances.

| K | within-cluster SS | Dunn index | WCSS drop vs K-1 |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 |  |
| 3 | 900.6426 | 0.3342 | 2686.3999 |
| 4 | 811.7905 | 0.0108 | 88.8521 |
| 5 | 741.7513 | 0.0138 | 70.0392 |
| 6 | 702.1487 | 0.0282 | 39.6027 |
| 7 | 667.2131 | 0.0282 | 34.9356 |

**Elbow:** the within-cluster sum of squares falls from 3587 (K=2) to 901 (K=3), a drop of 2686, and then only by 89, 70, 40, 35 for K = 4..7: the bend is at K = 3. **Dunn index:** it is highest at K = 3 (0.334) and collapses to about 0.011 at K = 4, meaning that beyond K = 3 clusters start to touch (a cluster is split through a dense group, so points of different clusters become very close). Both columns point to the same choice, **K = 3**: the elbow says extra clusters buy little compactness, the Dunn index says extra clusters are not well separated.

## 2. Segment profiles and PCA (K = 3)

Size and mean of every original (unscaled) feature per segment:

| segment | segment name | size | size share | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended action |
|---|---|---|---|---|---|---|---|---|
| 0 | Late-night big spenders | 338 | 0.188 | 5.076 | 647.268 | 0.150 | 0.402 | Keep late-night riders and restaurants available and promote premium combo bundles after 10 pm; protect their delivery time. |
| 1 | Occasional low-spend | 842 | 0.468 | 3.063 | 280.618 | 0.101 | 0.054 | Run a low-cost reactivation nudge (small first-order-of-the-week discount) to raise order frequency. |
| 2 | Promo-driven regulars | 620 | 0.344 | 9.008 | 421.314 | 0.451 | 0.097 | Offer a loyalty or subscription plan (for example free delivery above a fixed basket) so that frequent buyers stop depending on one-off promo codes. |

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

The explained-variance ratios sum to 1 (checked within 1e-6). **3 components** are needed to keep 95 percent of the variance. Cluster centroids in the first two components:

| segment | PC1 | PC2 |
|---|---|---|
| Late-night big spenders | 1.4340 | 2.2305 |
| Occasional low-spend | -1.5106 | 0.0398 |
| Promo-driven regulars | 1.2697 | -1.2700 |

Limitation: PCA is linear and keeps directions of largest variance, not directions that separate segments, and each component mixes all four business measures, so the axes are hard to read in business terms. With only four features there is little to compress (the 95 percent rule keeps most components), so PCA here helps visualisation more than it reduces dimension.

## 3. Anomaly detection, three methods

Cleaned orders, training and test together (11,960 rows; missing numeric values filled with the median). `anomaly_truth.csv` lists 120 injected abnormal baskets; 120 of them are present in the cleaned orders (none was removed by cleaning), and precision/recall are computed against these.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score on order_value_inr (/z/ > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

Isolation forest at three contamination levels (same five features, seed 42):

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

I would deploy the z-score rule, the best F1 in my tables ((a) z-score on order_value_inr (|z| > 3): F1 1.000). A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation and mask themselves. Skewness of order_value_inr (Part A, training set) is 10.6, so strong skew IS present, but here the mean + 3 sd line is INR 9,184, far below the smallest injected basket (INR 14,264), because the extremes are only about 1% of rows: masking is mild and z-score recall is 1.00. On real data with heavier tails I would re-check this choice and prefer a robust or multivariate detector.

## 5. Item-based collaborative filtering

`interactions.csv`: 19,694 ratings, 2,996 users with at least one rating, 80 restaurants; matrix sparsity = 1 - ratings / (users x restaurants) = **0.9178**. 20% of the ratings (3,939) are held out at random (`random_state=42`); the similarities and user means are fitted on the other 15,755 only.

**Method.** Each user's ratings are mean-centred (the mean over that user's training ratings); unrated entries count as 0; item-item cosine similarity is computed between the centred restaurant columns (a zero-norm column gets similarity 0). **Neighbour rule:** to predict user u for restaurant i, take the restaurants u rated in training that have positive similarity to i, keep the at most 10 with the highest similarity (ties: smaller restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). If there is no such neighbour, predict u's mean; if u has no training rating, predict the global training mean. Predictions are not clipped.

| predictor | test RMSE |
|---|---|
| (i) global training mean | 1.1751 |
| (ii) item-based CF | 1.0055 |

The item-based predictor is lower than the global-mean predictor. Reason grounded in the sparsity: with 91.8% of the matrix empty each user has only about 7 ratings, but the ratings of one user already reveal their taste group and the user's own mean removes most of the user-level bias, which the global mean cannot use; the sparsity also explains why the error stays far from zero (few neighbours per prediction).

Top-5 recommendations from a refit on all ratings in `interactions.csv` (restaurants the user has already rated anywhere in the file are excluded; ordered by predicted rating rounded to 6 decimals, ties by smaller restaurant_id):

| user_id | rank | restaurant_id | predicted rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

User 3 has only 3 ratings, so many predictions equal that user's mean and the tie-break rule (smaller restaurant_id) decides the list.
