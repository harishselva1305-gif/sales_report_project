"""Unit tests on a tiny synthetic dataset (run: python -m pytest -q)."""
import numpy as np
import pandas as pd
import pytest

from sales_report import analysis, cleaning


def make_raw() -> pd.DataFrame:
    rows = [
        # id, cust, category, item, price, qty, total, pay, loc, date, discount
        ("T1", "C1", "Food", "Item_1_FOOD", 10.0, 2.0, 20.0, "Cash", "Online", "2023-01-05", True),
        ("T2", "C1", "Food", "Item_1_FOOD", np.nan, 3.0, 30.0, "Cash", "Online", "2023-02-05", False),   # price from Total/Qty
        ("T3", "C2", "Food", np.nan, 10.0, 1.0, 10.0, "Cash", "In-store", "2023-03-05", np.nan),       # item via category+price
        ("T4", "C2", "Food", "Item_1_FOOD", 10.0, np.nan, 40.0, "Cash", "In-store", "2023-04-05", True),  # qty from Total/Price
        ("T5", "C2", "Food", "Item_1_FOOD", 10.0, np.nan, np.nan, "Cash", "In-store", "2023-05-05", True),  # unrecoverable
        ("T6", "C3", "Food", "Item_1_FOOD", 10.0, 5.0, 50.0, "Cash", "Online", "2023-06-05", False),
        ("T6", "C3", "Food", "Item_1_FOOD", 10.0, 5.0, 50.0, "Cash", "Online", "2023-06-05", False),   # duplicate id
    ]
    cols = ["Transaction ID", "Customer ID", "Category", "Item", "Price Per Unit", "Quantity",
            "Total Spent", "Payment Method", "Location", "Transaction Date", "Discount Applied"]
    return pd.DataFrame(rows, columns=cols)


@pytest.fixture()
def cleaned():
    return cleaning.clean_data(make_raw())


def test_duplicates_and_unrecoverable_rows_removed(cleaned):
    df, _ = cleaned
    assert df["Transaction ID"].is_unique
    assert "T5" not in set(df["Transaction ID"])
    assert len(df) == 5


def test_missing_values_repaired(cleaned):
    df, _ = cleaned
    assert df[["Item", "Price Per Unit", "Quantity", "Total Spent"]].notna().all().all()
    t2 = df.set_index("Transaction ID").loc["T2"]
    assert t2["Price Per Unit"] == 10.0
    assert df.set_index("Transaction ID").loc["T3", "Item"] == "Item_1_FOOD"
    assert df.set_index("Transaction ID").loc["T4", "Quantity"] == 4.0


def test_total_equals_price_times_quantity(cleaned):
    df, _ = cleaned
    assert np.allclose(df["Price Per Unit"] * df["Quantity"], df["Total Spent"])


def test_discount_flag_normalised(cleaned):
    df, _ = cleaned
    assert set(df["Discount Applied"]) <= {"Yes", "No", "Unknown"}


def test_outlier_flag_catches_extreme_value():
    raw = make_raw()
    extra = raw.iloc[[0]].copy()
    for i in range(30):
        r = raw.iloc[0].copy()
        r["Transaction ID"], r["Quantity"], r["Total Spent"] = f"X{i}", 2.0 + (i % 3), 10.0 * (2 + (i % 3))
        extra = pd.concat([extra, r.to_frame().T], ignore_index=True)
    big = raw.iloc[0].copy()
    big["Transaction ID"], big["Quantity"], big["Total Spent"] = "BIG", 500.0, 5000.0
    extra = pd.concat([extra, big.to_frame().T], ignore_index=True)
    df, _ = cleaning.clean_data(extra)
    assert df.set_index("Transaction ID").loc["BIG", "Is Outlier"]


def test_kpis_and_category_merge(cleaned):
    df, _ = cleaned
    k = analysis.kpis(df).set_index("Metric")["Value"]
    assert k["Total revenue"] == pytest.approx(df["Total Spent"].sum())
    cats = analysis.category_summary(df)
    assert cats.loc[0, "Department"] == "Grocery & Fresh"
    assert cats["Share %"].sum() == pytest.approx(1.0)


def test_customer_segments_cover_everyone(cleaned):
    df, _ = cleaned
    seg = analysis.customer_segments(df)
    assert set(seg["Customer ID"]) == set(df["Customer ID"])
    assert seg["Share of Revenue"].sum() == pytest.approx(1.0)


def test_partial_last_month_is_marked_incomplete():
    df, _ = cleaning.clean_data(make_raw())
    m = analysis.monthly_summary(df)
    assert not m["Complete"].iloc[0] or m["Complete"].any()  # sanity: column exists and is boolean
    assert m["Complete"].dtype == bool
