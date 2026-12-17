"""Part A: cleaning, split, outlier flag and imputation for orders.csv.

Every statistic (IQR fences, medians, mode) is learned from the training set only.
"""
import re

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
FMT_YEAR_FIRST = "%Y-%m-%d %H:%M"
FMT_DAY_FIRST = "%d/%m/%Y %H:%M"
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
TS_MIN, TS_MAX = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")


def load_raw(path="data/orders.csv") -> pd.DataFrame:
    # keep_default_na=False keeps the text "NA" until cleaning step 2;
    # genuinely empty cells are still loaded as missing.
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def read_split(path) -> pd.DataFrame:
    """Read a saved split file, parsing order_ts with its single explicit format."""
    df = pd.read_csv(path)
    df["order_ts"] = pd.to_datetime(df["order_ts"], format=FMT_YEAR_FIRST)
    return df


def missing_cells(df: pd.DataFrame) -> int:
    return int(df[MISSING_COLS].isna().sum().sum())


# ----------------------------------------------------------------- cleaning steps
def step1_drop_duplicates(df):
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def step2_standardise_strings(df):
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) in ("str", "string"):
            out[col] = out[col].str.strip()
    out["city"] = out["city"].str.title().replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].where(out["weather"] != "NA")  # text NA -> true missing
    return out


def parse_order_ts(values: pd.Series) -> pd.Series:
    """Parse each of the two formats with its own explicit format string."""
    text = values.astype(str).str.strip()
    year_first = text.str.match(r"^\d{4}-\d{2}-\d{2} ")
    result = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    result[year_first] = pd.to_datetime(text[year_first], format=FMT_YEAR_FIRST)
    result[~year_first] = pd.to_datetime(text[~year_first], format=FMT_DAY_FIRST)
    return result


def parse_value(values: pd.Series) -> pd.Series:
    """'INR 1,240' -> 1240.0; plain numbers pass through."""
    text = values.astype(str).str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(text, errors="raise").astype(float)


def step3_fix_types(df):
    out = df.copy()
    out["order_value_inr"] = parse_value(out["order_value_inr"])
    out["order_ts"] = parse_order_ts(out["order_ts"])
    return out


def step4_remove_impossible(df):
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    return df.loc[~bad].reset_index(drop=True)


def clean_orders(df: pd.DataFrame, return_log: bool = False):
    """Apply cleaning steps 1-4 in order; optionally return the (step, rows, missing) log."""
    log = [("raw file", len(df), missing_cells(df))]
    for name, fn in [
        ("cleaning step 1: remove exact duplicates", step1_drop_duplicates),
        ("cleaning step 2: standardise strings (city, NA weather)", step2_standardise_strings),
        ("cleaning step 3: correct types (value, order_ts)", step3_fix_types),
        ("cleaning step 4: remove impossible values", step4_remove_impossible),
    ]:
        df = fn(df)
        log.append((name, len(df), missing_cells(df)))
    return (df, log) if return_log else df


def assert_clean(df: pd.DataFrame) -> None:
    """Plain asserts that fail loudly."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 present"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance present"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01..2026-04-30"
    assert pd.api.types.is_float_dtype(df["order_value_inr"]), "order_value_inr is not numeric"


# ------------------------------------------------------------ split / outliers / impute
def split_orders(df: pd.DataFrame):
    """80/20 split stratified on cancelled, seed 42."""
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["cancelled"])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def iqr_fences(series: pd.Series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Add is_value_outlier using fences computed on the training set only. Rows are kept."""
    lo, hi = iqr_fences(train["order_value_inr"])
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, (lo, hi)


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Medians (numeric) and mode (weather) from the training set only, applied to both."""
    train, test = train.copy(), test.copy()
    values = {}
    for col in train.columns:
        if train[col].isna().any() or test[col].isna().any():
            values[col] = train[col].mode().iloc[0] if col == "weather" else float(train[col].median())
    for d in (train, test):
        for col, v in values.items():
            d[col] = d[col].fillna(v)
    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values remain"
    return train, test, values


def save_split(df: pd.DataFrame, path) -> None:
    out = df.copy()
    out["order_ts"] = out["order_ts"].dt.strftime(FMT_YEAR_FIRST)
    out.to_csv(path, index=False)
