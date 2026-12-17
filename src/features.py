"""Part B feature engineering. build_features is the FIRST step of every saved pipeline,
so training and serving use one code path (no training-serving skew).

Leakage register (see reports/partB_eta_model.md): order_id, customer_id, cancelled,
refund_issued, delivery_time_min, prep_time_min, is_value_outlier and the raw order_ts /
restaurant_id are not used directly.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FMT_TS = "%Y-%m-%d %H:%M"

# Raw columns a caller must supply to build_features (the serving contract).
INPUT_COLUMNS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                 "rider_load", "weather", "payment_mode", "promo_used"]
NUM_FEATURES = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used", "rating",
                "avg_prep_min", "price_tier", "hour", "is_peak", "hour_sin", "hour_cos", "rest_freq",
                "dist_x_rain", "dist_x_load", "value_per_item"]
CAT_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
DISTANCE_EDGES = [0, 2, 5, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]
LEAKAGE_COLUMNS = ["order_id", "customer_id", "cancelled", "refund_issued", "delivery_time_min", "prep_time_min",
                   "is_value_outlier"]


@lru_cache(maxsize=1)
def _restaurants() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "restaurants.csv").set_index("restaurant_id")


def _to_ts(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    return pd.to_datetime(values, format=FMT_TS)


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """(a) join restaurants.csv, (b) hour + peak flag (19-21), (c) cyclical hour, (d) frequency-encode
    restaurant_id from the training-set counts, (e) interaction and binned features.
    Missing inputs stay missing (the pipeline's imputers handle them)."""
    rest = _restaurants().reindex(df["restaurant_id"].to_numpy())
    rest.index = df.index
    ts = _to_ts(df["order_ts"])
    out = pd.DataFrame(index=df.index)
    out["items"] = df["items"].astype(float)
    out["order_value_inr"] = df["order_value_inr"].astype(float)
    out["distance_km"] = df["distance_km"].astype(float)
    out["rider_load"] = df["rider_load"].astype(float)
    out["promo_used"] = df["promo_used"].astype(float)
    out["rating"] = rest["rating"].astype(float)
    out["avg_prep_min"] = rest["avg_prep_min"].astype(float)
    out["price_tier"] = rest["price_tier"].astype(float)
    out["hour"] = ts.dt.hour.astype(float)
    out["is_peak"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["rest_freq"] = df["restaurant_id"].map(freq_counts).fillna(0).astype(float)   # unseen id -> 0
    weather = df["weather"].astype(object)
    is_rain = weather.isin(["rain", "heavy_rain"]).astype(float).where(weather.notna())
    out["dist_x_rain"] = out["distance_km"] * is_rain                                  # interaction
    out["dist_x_load"] = out["distance_km"] * out["rider_load"]                        # interaction
    out["value_per_item"] = out["order_value_inr"] / out["items"]
    out["city"] = df["city"].astype(object)
    out["weather"] = weather
    out["payment_mode"] = df["payment_mode"].astype(object)
    out["cuisine"] = rest["cuisine"].astype(object)
    band = pd.cut(out["distance_km"], bins=DISTANCE_EDGES, labels=DISTANCE_LABELS, right=True)  # binned
    out["distance_band"] = band.astype(object).where(band.notna(), np.nan)
    return out[NUM_FEATURES + CAT_FEATURES]


def feature_step(freq_counts: dict) -> FunctionTransformer:
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)


def make_preprocessor(linear: bool) -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding, fitted on training data only.
    linear=True uses drop='first' (full rank with an intercept); trees keep every dummy."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


def make_pipeline(model, freq_counts: dict, linear: bool) -> Pipeline:
    return Pipeline([("features", feature_step(freq_counts)), ("prep", make_preprocessor(linear)), ("model", model)])


def get_freq_counts(train: pd.DataFrame) -> dict:
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def eta_validation_split(train: pd.DataFrame):
    """The ONE ETA validation split: 80/20 random split of the training set, seed 42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)
