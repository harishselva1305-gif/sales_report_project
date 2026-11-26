"""Loading, cleaning, missing-data repair and outlier handling."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

NUM_COLS = ["Price Per Unit", "Quantity", "Total Spent"]
TEXT_COLS = ["Transaction ID", "Customer ID", "Category", "Item",
             "Payment Method", "Location"]


def load_data(path) -> pd.DataFrame:
    """Read the CSV and make sure the expected columns exist."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    missing = set(config.REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Input file is missing columns: {sorted(missing)}")
    return df


def _fill(df: pd.DataFrame, col: str, values: pd.Series, label: str, counts: dict) -> None:
    """Fill NaNs in `col` from `values` and keep a count of what was repaired."""
    mask = df[col].isna() & values.notna()
    counts[label] = counts.get(label, 0) + int(mask.sum())
    df.loc[mask, col] = values[mask]


def _repair_numeric(df: pd.DataFrame) -> dict:
    """Recover missing Price / Quantity / Total using the business rules in the data.

    In this dataset Total Spent == Price Per Unit * Quantity for every complete
    row, and each Item has exactly one price. That lets us rebuild most gaps
    exactly instead of guessing (no mean/median imputation needed).
    """
    counts: dict = {}
    known = df.dropna(subset=["Item", "Price Per Unit"])
    price_by_item = known.groupby("Item")["Price Per Unit"].median()

    for _ in range(2):  # two passes so one repair can unlock the next
        qty_safe = df["Quantity"].where(df["Quantity"] > 0)
        _fill(df, "Price Per Unit", (df["Total Spent"] / qty_safe).round(2),
              "Price from Total / Quantity", counts)
        _fill(df, "Price Per Unit", df["Item"].map(price_by_item),
              "Price from Item lookup", counts)
        price_safe = df["Price Per Unit"].where(df["Price Per Unit"] > 0)
        _fill(df, "Quantity", (df["Total Spent"] / price_safe).round(),
              "Quantity from Total / Price", counts)
        _fill(df, "Total Spent", (df["Price Per Unit"] * df["Quantity"]).round(2),
              "Total from Price x Quantity", counts)
    return counts


def _repair_items(df: pd.DataFrame) -> int:
    """Recover a missing Item from (Category, Price) when that pair is unique."""
    known = df.dropna(subset=["Item", "Price Per Unit"])
    grp = known.groupby(["Category", "Price Per Unit"])["Item"].agg(["nunique", "first"])
    lookup = grp.loc[grp["nunique"] == 1, "first"]

    mask = df["Item"].isna() & df["Price Per Unit"].notna()
    if not mask.any():
        return 0
    keys = pd.MultiIndex.from_frame(df.loc[mask, ["Category", "Price Per Unit"]])
    found = pd.Series(lookup.reindex(keys).to_numpy(), index=df.index[mask]).dropna()
    df.loc[found.index, "Item"] = found
    return int(len(found))


def flag_outliers(df: pd.DataFrame, k: float = config.OUTLIER_IQR_K) -> pd.DataFrame:
    """Flag (not delete) unusually large/small orders using Tukey fences per category."""
    grp = df.groupby("Category")["Total Spent"]
    q1 = grp.transform("quantile", 0.25)
    q3 = grp.transform("quantile", 0.75)
    iqr = q3 - q1
    df["Is Outlier"] = (df["Total Spent"] < q1 - k * iqr) | (df["Total Spent"] > q3 + k * iqr)
    std = grp.transform("std").replace(0, np.nan)
    df["Z Score"] = ((df["Total Spent"] - grp.transform("mean")) / std).round(2)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Date parts used for grouping/pivoting."""
    d = df["Transaction Date"]
    df["Year"] = d.dt.year
    df["Quarter"] = d.dt.quarter
    df["Month"] = d.dt.month
    df["Month Start"] = d.dt.to_period("M").dt.to_timestamp()
    df["Weekday"] = d.dt.day_name()
    df["Is Weekend"] = d.dt.dayofweek >= 5
    return df


def clean_data(raw: pd.DataFrame, drop_outliers: bool = False):
    """Full cleaning pipeline.

    Returns (clean_df, quality) where quality is a dict with two DataFrames:
    'summary' (check -> value) and 'missing' (before/after per column).
    """
    df = raw.copy()
    n_raw = len(df)
    missing_before = df.isna().sum()
    summary: list[tuple[str, object]] = [("Rows loaded", n_raw)]

    # 1. Types ---------------------------------------------------------------
    df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in TEXT_COLS:
        df[col] = df[col].astype("string").str.strip()

    # 2. Duplicates & invalid rows ------------------------------------------
    before = len(df)
    df = df.drop_duplicates().drop_duplicates(subset="Transaction ID", keep="first")
    summary.append(("Duplicate rows removed", before - len(df)))

    bad_date = df["Transaction Date"].isna()
    summary.append(("Rows with invalid date removed", int(bad_date.sum())))
    df = df[~bad_date].copy()

    invalid = 0
    for col in NUM_COLS:
        neg = df[col] <= 0
        invalid += int(neg.sum())
        df.loc[neg, col] = np.nan
    summary.append(("Non-positive numeric values set to missing", invalid))

    # 3. Missing data --------------------------------------------------------
    df["Data Repaired"] = df[["Item", "Price Per Unit", "Quantity", "Total Spent"]].isna().any(axis=1)
    summary.append(("Rows needing repair", int(df["Data Repaired"].sum())))

    counts = _repair_numeric(df)
    counts["Item from Category + Price lookup"] = _repair_items(df)
    # A price may have become available only after the item was recovered.
    counts.update({k: counts.get(k, 0) + v for k, v in _repair_numeric(df).items()})
    for label, n in counts.items():
        summary.append((f"Repaired: {label}", n))

    unrecoverable = df["Total Spent"].isna()
    summary.append(("Rows dropped (revenue not recoverable)", int(unrecoverable.sum())))
    df = df[~unrecoverable].copy()

    still_missing_item = int(df["Item"].isna().sum())
    df["Item"] = df["Item"].fillna("Unknown Item")
    summary.append(("Items labelled 'Unknown Item'", still_missing_item))

    # Discount flag: genuinely unknown -> keep as its own level, don't guess.
    disc = df["Discount Applied"].astype("string").str.strip().str.lower()
    df["Discount Applied"] = disc.map({"true": "Yes", "false": "No"}).fillna("Unknown")
    summary.append(("Discount flag left as 'Unknown'", int((df["Discount Applied"] == "Unknown").sum())))

    # 4. Integrity check ------------------------------------------------------
    mismatch = ~np.isclose(df["Price Per Unit"] * df["Quantity"], df["Total Spent"], atol=0.01)
    summary.append(("Rows where Total != Price x Quantity", int(mismatch.sum())))

    # 5. Features + outliers --------------------------------------------------
    df = add_features(df)
    df = flag_outliers(df)
    n_out = int(df["Is Outlier"].sum())
    summary.append(("Outlier orders flagged (IQR, per category)", n_out))
    if drop_outliers and n_out:
        df = df[~df["Is Outlier"]].copy()
        summary.append(("Outlier orders removed", n_out))

    for col in TEXT_COLS:
        df[col] = df[col].astype(str)
    df = df.sort_values("Transaction Date").reset_index(drop=True)
    summary.append(("Rows in cleaned dataset", len(df)))

    missing = pd.DataFrame({
        "Column": missing_before.index,
        "Missing Before": missing_before.to_numpy(),
    })
    after = df.reindex(columns=raw.columns).replace({"Unknown": np.nan, "Unknown Item": np.nan}).isna().sum()
    missing["Missing After"] = missing["Column"].map(after).fillna(0).astype(int)
    missing = missing[(missing["Missing Before"] > 0) | (missing["Missing After"] > 0)].reset_index(drop=True)

    quality = {"summary": pd.DataFrame(summary, columns=["Check", "Value"]), "missing": missing}
    log.info("Cleaned %s -> %s rows", n_raw, len(df))
    return df, quality
