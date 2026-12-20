"""Data drift: two-sample KS test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}            # excluded by the leakage register (known only after the food is ready)
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def psi_from_shares(expected, actual):
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    e = np.where(e == 0, e + EPS, e); a = np.where(a == 0, a + EPS, a)          # 1e-4 added to empty bins
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, act, n_bins=10):
    """PSI over bins whose edges are the reference quantiles; duplicate edges are dropped. Returns (psi, bins used)."""
    ref, act = pd.Series(ref).dropna().to_numpy(float), pd.Series(act).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    n_used = len(edges) - 1
    if n_used <= 1:
        return 0.0, 1                                                              # a single bin: PSI is 0 by definition
    inner = edges[1:-1]
    ref_share = np.bincount(np.searchsorted(inner, ref, side="left"), minlength=n_used) / len(ref)
    act_share = np.bincount(np.searchsorted(inner, act, side="left"), minlength=n_used) / len(act)
    return psi_from_shares(ref_share, act_share), n_used


def weather_shares(s):
    s = pd.Series(s).astype(object).where(pd.Series(s).notna(), "missing")
    return np.array([(s == c).mean() for c in WEATHER_CATEGORIES])


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref: pd.DataFrame, act: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in NUMERIC_INPUTS:
        ks = stats.ks_2samp(ref[c].dropna(), act[c].dropna())
        p, nb = psi_numeric(ref[c], act[c])
        rows.append((c, "no (not a model feature)" if c in NOT_MODEL_FEATURES else "yes", nb, ks.statistic, ks.pvalue, p, flag(p)))
    p = psi_from_shares(weather_shares(ref["weather"]), weather_shares(act["weather"]))
    rows.append(("weather (4 categories incl. missing)", "yes", len(WEATHER_CATEGORIES), np.nan, np.nan, p, flag(p)))
    return pd.DataFrame(rows, columns=["input", "model feature?", "bins used", "KS statistic", "KS p-value", "PSI", "flag"])


def shift_test_set(test: pd.DataFrame, seed=42, distance_add=4.0, heavy_share=0.25) -> pd.DataFrame:
    """Shifted copy: distance_km + 4 and enough rows relabelled heavy_rain (random, seed 42) to reach exactly 25% (rounded)."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + distance_add
    target = int(round(heavy_share * len(s)))
    need = target - int((s["weather"] == "heavy_rain").sum())
    pool = s.index[s["weather"] != "heavy_rain"].to_numpy()                      # includes rows with missing weather
    pick = np.random.default_rng(seed).choice(pool, size=need, replace=False)
    s.loc[pick, "weather"] = "heavy_rain"
    assert int((s["weather"] == "heavy_rain").sum()) == target
    return s
