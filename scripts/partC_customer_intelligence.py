"""Part C: segmentation + PCA, anomaly detection, item-based collaborative filtering.

Run from the repository root:  PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.cleaning import read_split
from src.utils import SEED, md_table, seed_everything, write_report

warnings.filterwarnings("ignore")
seed_everything(SEED)
parts = ["# Part C - Customer segmentation, anomaly detection and restaurant recommendation",
         "All figures are printed by `scripts/partC_customer_intelligence.py` (seed 42)."]

# ============================================================ 1. segmentation
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
scaler = StandardScaler().fit(cust[FEATS])
Z = scaler.transform(cust[FEATS])
D = squareform(pdist(Z))

def dunn_index(labels):
    """min distance between points of different clusters / max distance between two points of the same cluster."""
    ks = np.unique(labels)
    inter = D[labels[:, None] != labels[None, :]].min()
    intra = max(D[np.ix_(labels == k, labels == k)].max() for k in ks)
    return float(inter / intra)

rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    models[k] = km
    rows.append((k, float(km.inertia_), dunn_index(km.labels_)))
ktab = pd.DataFrame(rows, columns=["K", "within-cluster SS", "Dunn index"])
drops = ktab["within-cluster SS"].diff().abs()
ktab["WCSS drop vs K-1"] = drops
print(ktab.to_string(index=False))
# elbow: the K whose incoming WCSS drop is largest relative to the drop that follows it
dd = drops.to_numpy()
ratio = [(int(ktab.K[i]), dd[i] / dd[i + 1]) for i in range(1, len(ktab) - 1)]   # drop into K divided by drop out of K
elbow_k = max(ratio, key=lambda r: r[1])[0]
best_dunn_k = int(ktab.loc[ktab["Dunn index"].idxmax(), "K"])
K = elbow_k
assert best_dunn_k == K, "elbow and Dunn index disagree - revisit the choice"
print(f"chosen K={K} (elbow ratio max at K={elbow_k}, best Dunn at K={best_dunn_k})")
parts += ["## 1. Segmentation (K-Means, 10 initialisations, seed 42)",
          "The four behavioural columns of `customers.csv` are standardised (mean 0, std 1), then K-Means is run for K = 2 to 7. The Dunn index is computed from its definition "
          "(minimum distance between points of different clusters divided by the maximum distance between two points of the same cluster) on all 1,800 x 1,800 pairwise distances.",
          md_table(ktab[["K", "within-cluster SS", "Dunn index", "WCSS drop vs K-1"]], 4),
          f"**Elbow:** the within-cluster sum of squares falls from {ktab.iloc[0, 1]:.0f} (K=2) to {ktab.iloc[1, 1]:.0f} (K=3), a drop of {dd[1]:.0f}, and then only by "
          f"{dd[2]:.0f}, {dd[3]:.0f}, {dd[4]:.0f}, {dd[5]:.0f} for K = 4..7: the bend is at K = {elbow_k}. **Dunn index:** it is highest at K = {best_dunn_k} "
          f"({ktab.loc[ktab.K == K, 'Dunn index'].iloc[0]:.3f}) and collapses to about {ktab.loc[ktab.K == 4, 'Dunn index'].iloc[0]:.3f} at K = 4, meaning that beyond K = {K} "
          "clusters start to touch (a cluster is split through a dense group, so points of different clusters become very close). "
          f"Both columns point to the same choice, **K = {K}**: the elbow says extra clusters buy little compactness, the Dunn index says extra clusters are not well separated."]

# ============================================================ 2. profiles and PCA
km = models[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment").agg(size=("customer_id", "size"), **{f: (f, "mean") for f in FEATS}).reset_index()
promo_seg = int(prof.loc[prof.promo_share.idxmax(), "segment"])
night_seg = int(prof.loc[prof.late_night_share.idxmax(), "segment"])
assert promo_seg != night_seg
other = [s for s in prof.segment if s not in (promo_seg, night_seg)]
assert len(other) == 1
names = {promo_seg: ("Promo-driven regulars", "Offer a loyalty or subscription plan (for example free delivery above a fixed basket) so that frequent buyers stop depending on one-off promo codes."),
         night_seg: ("Late-night big spenders", "Keep late-night riders and restaurants available and promote premium combo bundles after 10 pm; protect their delivery time."),
         other[0]: ("Occasional low-spend", "Run a low-cost reactivation nudge (small first-order-of-the-week discount) to raise order frequency.")}
prof["segment name"] = prof.segment.map(lambda s: names[s][0])
prof["recommended action"] = prof.segment.map(lambda s: names[s][1])
prof["size share"] = prof["size"] / prof["size"].sum()
pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
pca2 = PCA(n_components=2).fit(Z)
cent = pca2.transform(km.cluster_centers_)
ctab = pd.DataFrame({"segment": [names[s][0] for s in range(K)], "PC1": cent[:, 0], "PC2": cent[:, 1]})
etab = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr, "cumulative": np.cumsum(evr)})
print(prof[["segment", "size"] + FEATS].round(2).to_string(index=False)); print("PCA EVR", evr.round(4), "components for 95%:", n95)
parts += [f"## 2. Segment profiles and PCA (K = {K})",
          "Size and mean of every original (unscaled) feature per segment:",
          md_table(prof[["segment", "segment name", "size", "size share"] + FEATS + ["recommended action"]], 3),
          "PCA on the four standardised features:", md_table(etab, 4),
          f"The explained-variance ratios sum to 1 (checked within 1e-6). **{n95} components** are needed to keep 95 percent of the variance. Cluster centroids in the first two components:",
          md_table(ctab, 4),
          "Limitation: PCA is linear and keeps directions of largest variance, not directions that separate segments, and each component mixes all four business measures, so the axes are hard to "
          "read in business terms. With only four features there is little to compress (the 95 percent rule keeps most components), so PCA here helps visualisation more than it reduces dimension."]

# ============================================================ 3. anomaly detection
orders = pd.concat([read_split("data/train.csv"), read_split("data/test.csv")], ignore_index=True)
AF = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
Xa = orders[AF].fillna(orders[AF].median())
truth = set(pd.read_csv("data/anomaly_truth.csv").order_id)
present = orders.order_id.isin(truth)
n_truth_present = int(present.sum())
v = Xa["order_value_inr"]
zs = (v - v.mean()) / v.std(ddof=1)
q1, q3 = v.quantile(0.25), v.quantile(0.75)
iqr_hi, iqr_lo = q3 + 1.5 * (q3 - q1), q1 - 1.5 * (q3 - q1)
flags = {"(a) z-score on order_value_inr (|z| > 3)": (zs.abs() > 3).to_numpy(),
         "(b) IQR rule on order_value_inr": ((v < iqr_lo) | (v > iqr_hi)).to_numpy()}
def iso_flags(c):
    return IsolationForest(contamination=c, random_state=SEED).fit_predict(Xa) == -1
flags["(c) isolation forest, contamination 0.01"] = iso_flags(0.01)
def score(f):
    tp = int((f & present.to_numpy()).sum()); n = int(f.sum())
    p = tp / n if n else 0.0; r = tp / n_truth_present; f1 = 2 * p * r / (p + r) if p + r else 0.0
    return n, tp, p, r, f1
atab = pd.DataFrame([(k, *score(f)) for k, f in flags.items()], columns=["method", "flagged", "true positives", "precision", "recall", "F1"])
stab = pd.DataFrame([(f"isolation forest, contamination {c}", *score(iso_flags(c))) for c in (0.005, 0.01, 0.02)],
                    columns=["method", "flagged", "true positives", "precision", "recall", "F1"])
skew_all = float(stats.skew(pd.read_csv("data/train_imputed.csv")["order_value_inr"]))
thr_z = v.mean() + 3 * v.std(ddof=1)
min_anom = float(v[present].min())
v_no = v[~present]
print(atab.round(3).to_string(index=False)); print(stab.round(3).to_string(index=False))
best = pd.concat([atab, stab]).sort_values(["F1", "precision"], ascending=False).iloc[0]
z_row, iqr_row = atab.iloc[0], atab.iloc[1]
parts += ["## 3. Anomaly detection, three methods",
          f"Cleaned orders, training and test together ({len(orders):,} rows; missing numeric values filled with the median). `anomaly_truth.csv` lists {len(truth)} injected abnormal baskets; "
          f"{n_truth_present} of them are present in the cleaned orders (none was removed by cleaning), and precision/recall are computed against these.",
          md_table(atab, 4), "## 4. Sensitivity and limits", "Isolation forest at three contamination levels (same five features, seed 42):", md_table(stab, 4)]
deploy = (f"I would deploy {'the z-score rule' if z_row.F1 >= max(iqr_row.F1, stab.F1.max()) else ('the IQR rule' if iqr_row.F1 >= stab.F1.max() else 'the isolation forest at the best contamination')}, "
          f"the best F1 in my tables ({best['method']}: F1 {best['F1']:.3f}). A z-score rule fails when the data are strongly skewed or when many extreme values inflate the mean and standard deviation "
          f"and mask themselves. Skewness of order_value_inr (Part A, training set) is {skew_all:.1f}, so strong skew IS present, but here the mean + 3 sd line is INR {thr_z:,.0f}, far below the "
          f"smallest injected basket (INR {min_anom:,.0f}), because the extremes are only about 1% of rows: masking is mild and z-score recall is {z_row.recall:.2f}. On real data with heavier tails I would re-check this choice and prefer a robust or multivariate detector.")
assert len(deploy.split()) <= 120, len(deploy.split())
parts += [deploy]

# ============================================================ 5. item-based collaborative filtering
R = pd.read_csv("data/interactions.csv")
n_users, n_items = R.user_id.nunique(), R.restaurant_id.nunique()
sparsity = 1 - len(R) / (n_users * n_items)
print(f"interactions {len(R)}, users {n_users}, restaurants {n_items}, sparsity {sparsity:.4f}")
rtrain, rtest = train_test_split(R, test_size=0.2, random_state=SEED)
USERS = np.sort(R.user_id.unique()); ITEMS = np.sort(R.restaurant_id.unique())
uix = {u: i for i, u in enumerate(USERS)}; iix = {r: j for j, r in enumerate(ITEMS)}

class ItemKNN:
    """Mean-centred item-item cosine similarity; neighbour rule exactly as specified."""
    def __init__(self, ratings, k=10):
        self.k = k
        M = np.zeros((len(USERS), len(ITEMS))); mask = np.zeros_like(M, dtype=bool)
        for u, r, y in ratings[["user_id", "restaurant_id", "rating"]].itertuples(index=False):
            M[uix[u], iix[r]] = y; mask[uix[u], iix[r]] = True
        self.global_mean = float(ratings.rating.mean())
        cnt = mask.sum(axis=1)
        self.user_mean = np.where(cnt > 0, M.sum(axis=1) / np.maximum(cnt, 1), self.global_mean)
        self.has_ratings = cnt > 0
        self.C = np.where(mask, M - self.user_mean[:, None], 0.0)           # mean-centred, unrated = 0
        self.mask = mask
        norms = np.linalg.norm(self.C, axis=0)
        denom = np.outer(norms, norms)
        self.S = np.divide(self.C.T @ self.C, denom, out=np.zeros_like(denom), where=denom > 0)
        np.fill_diagonal(self.S, 0.0)

    def predict(self, user, rest):
        u, i = uix[user], iix[rest]
        if not self.has_ratings[u]:
            return self.global_mean
        rated = np.where(self.mask[u])[0]
        sims = self.S[i, rated]
        keep = sims > 0
        if not keep.any():
            return float(self.user_mean[u])
        cand, s = rated[keep], sims[keep]
        order = sorted(range(len(cand)), key=lambda t: (-s[t], ITEMS[cand[t]]))[:self.k]   # ties: smaller restaurant_id
        num = sum(s[t] * self.C[u, cand[t]] for t in order); den = sum(abs(s[t]) for t in order)
        return float(self.user_mean[u] + num / den)

model_cf = ItemKNN(rtrain)
y_true = rtest.rating.to_numpy()
pred_cf = np.array([model_cf.predict(u, r) for u, r in zip(rtest.user_id, rtest.restaurant_id)])
rmse_global = float(np.sqrt(np.mean((y_true - model_cf.global_mean) ** 2)))
rmse_item = float(np.sqrt(np.mean((y_true - pred_cf) ** 2)))
print(f"test RMSE: global mean {rmse_global:.4f} (mean {model_cf.global_mean:.4f}), item-based {rmse_item:.4f}")
full = ItemKNN(R)
lists = {}
for u in (1, 2, 3):
    unrated = [r for r in ITEMS if not full.mask[uix[u], iix[r]]]
    preds = sorted(((round(full.predict(u, r), 6), int(r)) for r in unrated), key=lambda t: (-t[0], t[1]))[:5]
    lists[u] = preds
    print(f"user {u}: {[r for _, r in preds]}")
ref = {1: [71, 58, 56, 46, 6], 2: [42, 68, 10, 8, 59], 3: [1, 11, 12, 13, 14]}
for u in lists:
    print(f"  matches brief reference list for user {u}: {[r for _, r in lists[u]] == ref[u]}")
rec_rows = [(u, rank + 1, r, p) for u, pr in lists.items() for rank, (p, r) in enumerate(pr)]
rec_tab = pd.DataFrame(rec_rows, columns=["user_id", "rank", "restaurant_id", "predicted rating"])
n3 = int(R[R.user_id == 3].shape[0])
parts += ["## 5. Item-based collaborative filtering",
          f"`interactions.csv`: {len(R):,} ratings, {n_users:,} users with at least one rating, {n_items} restaurants; matrix sparsity = 1 - ratings / (users x restaurants) = **{sparsity:.4f}**. "
          f"20% of the ratings ({len(rtest):,}) are held out at random (`random_state=42`); the similarities and user means are fitted on the other {len(rtrain):,} only.",
          "**Method.** Each user's ratings are mean-centred (the mean over that user's training ratings); unrated entries count as 0; item-item cosine similarity is computed between the centred "
          "restaurant columns (a zero-norm column gets similarity 0). **Neighbour rule:** to predict user u for restaurant i, take the restaurants u rated in training that have positive similarity to i, keep "
          "the at most 10 with the highest similarity (ties: smaller restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). If there is no such neighbour, predict "
          "u's mean; if u has no training rating, predict the global training mean. Predictions are not clipped.",
          md_table(pd.DataFrame([("(i) global training mean", rmse_global), ("(ii) item-based CF", rmse_item)], columns=["predictor", "test RMSE"]), 4),
          f"The item-based predictor is {'lower' if rmse_item < rmse_global else 'NOT lower'} than the global-mean predictor. Reason grounded in the sparsity: with {sparsity:.1%} of the matrix empty each user has "
          f"only about {len(R) / n_users:.0f} ratings, but the ratings of one user already reveal their taste group and the user's own mean removes most of the user-level bias, which the global mean cannot use; "
          "the sparsity also explains why the error stays far from zero (few neighbours per prediction).",
          "Top-5 recommendations from a refit on all ratings in `interactions.csv` (restaurants the user has already rated anywhere in the file are excluded; ordered by predicted rating rounded to 6 decimals, "
          "ties by smaller restaurant_id):", md_table(rec_tab, 6),
          f"User 3 has only {n3} ratings, so many predictions equal that user's mean and the tie-break rule (smaller restaurant_id) decides the list."]
write_report("reports/partC_customer_intelligence.md", parts)
print("wrote reports/partC_customer_intelligence.md")
