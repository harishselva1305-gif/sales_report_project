"""All analytics: KPIs, groupby, pivot/melt, merge/concat, customers, trend."""
from __future__ import annotations

import calendar

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------- coverage --
def full_years(df: pd.DataFrame) -> list[int]:
    """Years whose Jan-Dec range is (nearly) fully covered by the data."""
    tol = pd.Timedelta(days=config.COVERAGE_TOLERANCE_DAYS)
    lo, hi = df["Transaction Date"].min(), df["Transaction Date"].max()
    return [int(y) for y in sorted(df["Year"].unique())
            if lo <= pd.Timestamp(y, 1, 1) + tol and hi >= pd.Timestamp(y, 12, 31) - tol]


# -------------------------------------------------------------------- KPIs --
def kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Headline numbers (NumPy for the maths). 'Format' tells writers how to display."""
    rev = df["Total Spent"].to_numpy()
    cat_rev = df.groupby("Category")["Total Spent"].sum().sort_values(ascending=False)
    known_disc = df["Discount Applied"] != "Unknown"
    rows = [
        ("Total revenue", float(np.sum(rev)), "money"),
        ("Transactions", int(len(df)), "int"),
        ("Units sold", int(np.sum(df["Quantity"])), "int"),
        ("Average order value", float(np.mean(rev)), "money"),
        ("Median order value", float(np.median(rev)), "money"),
        ("95th percentile order value", float(np.percentile(rev, 95)), "money"),
        ("Unique customers", int(df["Customer ID"].nunique()), "int"),
        ("Revenue per customer", float(np.sum(rev) / df["Customer ID"].nunique()), "money"),
        ("Online share of revenue", float(df.loc[df["Location"] == "Online", "Total Spent"].sum() / np.sum(rev)), "pct"),
        ("Orders with discount (where known)", float((df.loc[known_disc, "Discount Applied"] == "Yes").mean()), "pct"),
        ("Top category", cat_rev.index[0], "text"),
        ("Top category share of revenue", float(cat_rev.iloc[0] / cat_rev.sum()), "pct"),
        ("Period start", df["Transaction Date"].min().strftime("%d %b %Y"), "text"),
        ("Period end", df["Transaction Date"].max().strftime("%d %b %Y"), "text"),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Value", "Format"])


# ----------------------------------------------------------------- monthly --
def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Revenue/orders by month with MoM, YoY and a 3-month rolling average.

    The first/last month are marked incomplete when the data does not cover
    them fully; growth metrics are only computed from complete months.
    """
    m = (df.groupby("Month Start")
           .agg(Revenue=("Total Spent", "sum"), Orders=("Transaction ID", "count"),
                Units=("Quantity", "sum"), Customers=("Customer ID", "nunique"))
           .sort_index())
    m["AOV"] = m["Revenue"] / m["Orders"]

    tol = pd.Timedelta(days=config.COVERAGE_TOLERANCE_DAYS)
    lo, hi = df["Transaction Date"].min(), df["Transaction Date"].max()
    m["Complete"] = True
    first, last = m.index.min(), m.index.max()
    if lo > first + tol:
        m.loc[first, "Complete"] = False
    if hi < last + pd.offsets.MonthEnd(0) - tol:
        m.loc[last, "Complete"] = False

    rev = m["Revenue"].where(m["Complete"])
    m["MoM %"] = rev / rev.shift(1) - 1
    m["YoY %"] = rev / rev.shift(12) - 1
    m["3M Avg"] = rev.rolling(3, min_periods=3).mean()
    return m.reset_index()


def monthly_anomalies(m: pd.DataFrame) -> pd.DataFrame:
    """Months whose revenue is unusual vs the typical month (z-score)."""
    c = m[m["Complete"]].copy()
    z = (c["Revenue"] - c["Revenue"].mean()) / c["Revenue"].std()
    c["Z Score"] = z.round(2)
    c["Anomaly"] = np.where(z.abs() > config.ANOMALY_Z, "Yes", "No")
    return c[["Month Start", "Revenue", "Z Score", "Anomaly"]]


def trend_projection(m: pd.DataFrame, periods: int = config.FORECAST_MONTHS) -> pd.DataFrame:
    """Naive linear-trend projection (no seasonality) with a ~95% residual band."""
    c = m[m["Complete"]]
    y = c["Revenue"].to_numpy()
    x = np.arange(len(y))
    slope, intercept = np.polyfit(x, y, 1)
    resid_sd = float(np.std(y - (intercept + slope * x), ddof=2))
    fx = np.arange(len(y), len(y) + periods)
    months = pd.date_range(c["Month Start"].iloc[-1] + pd.offsets.MonthBegin(1),
                           periods=periods, freq="MS")
    pred = intercept + slope * fx
    return pd.DataFrame({"Month": months, "Projected Revenue": pred,
                         "Lower": pred - 1.96 * resid_sd, "Upper": pred + 1.96 * resid_sd})


# --------------------------------------------------------------- categories --
def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """GroupBy + named aggregation, then merge with the department dimension table."""
    g = (df.groupby("Category")
           .agg(Revenue=("Total Spent", "sum"), Orders=("Transaction ID", "count"),
                Units=("Quantity", "sum"), AOV=("Total Spent", "mean"),
                **{"Avg Price": ("Price Per Unit", "mean")},
                Customers=("Customer ID", "nunique"))
           .sort_values("Revenue", ascending=False))
    g["Share %"] = g["Revenue"] / g["Revenue"].sum()
    g["Cumulative %"] = g["Share %"].cumsum()
    g.insert(0, "Rank", range(1, len(g) + 1))

    meta = (pd.DataFrame.from_dict(config.CATEGORY_META, orient="index", columns=["Department"])
              .rename_axis("Category").reset_index())
    out = g.reset_index().merge(meta, on="Category", how="left")
    out["Department"] = out["Department"].fillna("Other")
    return out


def category_year(df: pd.DataFrame):
    """Pivot table (category x year, with totals) + YoY growth; plus a melted long form."""
    piv = pd.pivot_table(df, index="Category", columns="Year", values="Total Spent",
                         aggfunc="sum", margins=True, margins_name="Total")
    fy = [y for y in full_years(df) if y in piv.columns]
    yoy = piv[fy].div(piv[fy].shift(1, axis=1)) - 1
    yoy = yoy.drop(columns=fy[:1]).add_prefix("YoY % ")
    partial = [y for y in piv.columns if y not in fy and y != "Total"]

    wide = piv.rename(columns={y: f"{y} (partial)" for y in partial}).join(yoy)
    wide.columns = [str(c) for c in wide.columns]
    totals = wide.loc[["Total"]]
    wide = pd.concat([wide.drop(index="Total").sort_values("Total", ascending=False), totals])

    long = (piv.drop(index="Total", columns="Total").reset_index()
               .melt(id_vars="Category", var_name="Year", value_name="Revenue"))
    long["Partial Year"] = long["Year"].isin(partial)
    return wide.reset_index(), long


def seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Average revenue per calendar month and category (full years only)."""
    fy = full_years(df)
    base = df[df["Year"].isin(fy)] if fy else df
    n_years = max(len(fy), 1)
    piv = pd.pivot_table(base, index="Category", columns="Month", values="Total Spent",
                         aggfunc="sum", fill_value=0) / n_years
    piv = piv.reindex(columns=range(1, 13), fill_value=0)
    piv.columns = list(calendar.month_abbr)[1:]
    piv = piv.loc[piv.sum(axis=1).sort_values(ascending=False).index]
    return piv.reset_index()


# ---------------------------------------------------------------- channels --
def location_payment(df: pd.DataFrame) -> pd.DataFrame:
    piv = pd.pivot_table(df, index="Location", columns="Payment Method",
                         values="Total Spent", aggfunc="sum", margins=True, margins_name="Total")
    return piv.reset_index()


def channel_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Stack several one-dimension summaries into one long table with pd.concat."""
    dims = ["Location", "Payment Method", "Discount Applied", "Weekday"]

    def one(col: str) -> pd.DataFrame:
        g = (df.groupby(col).agg(Revenue=("Total Spent", "sum"),
                                 Orders=("Transaction ID", "count"),
                                 AOV=("Total Spent", "mean"))
               .reset_index().rename(columns={col: "Value"}))
        g["Share %"] = g["Revenue"] / g["Revenue"].sum()
        return g

    out = pd.concat([one(c) for c in dims], keys=dims, names=["Dimension", "_"])
    return out.reset_index(level="Dimension").reset_index(drop=True)


def top_items(df: pd.DataFrame, n: int = config.TOP_N_ITEMS) -> pd.DataFrame:
    g = (df[df["Item"] != "Unknown Item"].groupby(["Item", "Category"])
           .agg(Revenue=("Total Spent", "sum"), Units=("Quantity", "sum"),
                Orders=("Transaction ID", "count"), **{"Unit Price": ("Price Per Unit", "median")})
           .sort_values("Revenue", ascending=False).head(n).reset_index())
    g.insert(0, "Rank", range(1, len(g) + 1))
    return g


# --------------------------------------------------------------- customers --
def customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Value tier (revenue quartile) x momentum (last 12 months vs the 12 before).

    Classic RFM is not informative here: every customer buys almost daily, so
    recency is nearly identical. Value + momentum separates customers better.
    """
    snapshot = df["Transaction Date"].max()
    recent = df["Transaction Date"] > snapshot - pd.Timedelta(days=365)
    prior = (df["Transaction Date"] <= snapshot - pd.Timedelta(days=365)) & \
            (df["Transaction Date"] > snapshot - pd.Timedelta(days=730))

    c = df.groupby("Customer ID").agg(
        Revenue=("Total Spent", "sum"), Orders=("Transaction ID", "count"),
        AOV=("Total Spent", "mean"), **{"Last Purchase": ("Transaction Date", "max")})
    c["Recent 12M"] = df[recent].groupby("Customer ID")["Total Spent"].sum()
    c["Prior 12M"] = df[prior].groupby("Customer ID")["Total Spent"].sum()
    c[["Recent 12M", "Prior 12M"]] = c[["Recent 12M", "Prior 12M"]].fillna(0)
    c["Momentum %"] = np.where(c["Prior 12M"] > 0, c["Recent 12M"] / c["Prior 12M"].replace(0, np.nan) - 1, np.nan)
    c["Days Since Purchase"] = (snapshot - c["Last Purchase"]).dt.days

    n_tiers = min(4, len(c))
    labels = ["Bronze", "Silver", "Gold", "Platinum"][-n_tiers:]
    c["Value Tier"] = pd.qcut(c["Revenue"].rank(method="first"), n_tiers, labels=labels).astype(str)

    key = c["Value Tier"].isin(["Gold", "Platinum"])
    growing = c["Momentum %"].fillna(0) >= 0
    c["Segment"] = np.select(
        [key & growing, key & ~growing, growing],
        ["Key account - growing", "Key account - declining", "Growing"],
        default="Declining")

    fav = (df.groupby(["Customer ID", "Category"])["Total Spent"].sum().reset_index()
             .sort_values("Total Spent", ascending=False).drop_duplicates("Customer ID")
             .rename(columns={"Category": "Favourite Category"})[["Customer ID", "Favourite Category"]])
    c = c.reset_index().merge(fav, on="Customer ID", how="left")
    c["Share of Revenue"] = c["Revenue"] / c["Revenue"].sum()
    return c.sort_values("Revenue", ascending=False).reset_index(drop=True)


def segment_summary(customers: pd.DataFrame) -> pd.DataFrame:
    s = (customers.groupby("Segment")
                  .agg(Customers=("Customer ID", "count"), Revenue=("Revenue", "sum"))
                  .sort_values("Revenue", ascending=False).reset_index())
    s["Share of Revenue"] = s["Revenue"] / s["Revenue"].sum()
    return s


# ---------------------------------------------------------------- insights --
def build_insights(df, monthly, cats, channel, customers, anomalies, projection) -> list[str]:
    """Plain-English findings generated from the numbers (re-written every run)."""
    out: list[str] = []
    top, bottom = cats.iloc[0], cats.iloc[-1]
    out.append(f"{top['Category']} leads with {top['Share %']:.1%} of revenue; "
               f"{bottom['Category']} is lowest at {bottom['Share %']:.1%}.")
    spread = (top["Revenue"] / bottom["Revenue"] - 1)
    if abs(spread) < 0.15:
        out.append(f"Categories are tightly balanced: the top is only {spread:.1%} above the bottom.")

    c = monthly[monthly["Complete"]]
    best, worst = c.loc[c["Revenue"].idxmax()], c.loc[c["Revenue"].idxmin()]
    out.append(f"Best month: {best['Month Start']:%b %Y} ({best['Revenue']:,.0f}); "
               f"weakest: {worst['Month Start']:%b %Y} ({worst['Revenue']:,.0f}).")

    fy = full_years(df)
    if len(fy) >= 2:
        yearly = df.groupby("Year")["Total Spent"].sum()
        g = yearly[fy[-1]] / yearly[fy[-2]] - 1
        out.append(f"Revenue in {fy[-1]} was {g:+.1%} vs {fy[-2]} "
                   f"({yearly[fy[-1]]:,.0f} vs {yearly[fy[-2]]:,.0f}).")

    partial = monthly[~monthly["Complete"]]
    if len(partial):
        out.append("Partial period excluded from trend/growth maths: "
                   + ", ".join(f"{d:%b %Y}" for d in partial["Month Start"]) + ".")

    loc = channel[channel["Dimension"] == "Location"].set_index("Value")
    if {"Online", "In-store"} <= set(loc.index):
        out.append(f"Online brings {loc.loc['Online', 'Share %']:.1%} of revenue vs "
                   f"{loc.loc['In-store', 'Share %']:.1%} in-store.")

    disc = channel[channel["Dimension"] == "Discount Applied"].set_index("Value")
    if {"Yes", "No"} <= set(disc.index):
        diff = disc.loc["Yes", "AOV"] / disc.loc["No", "AOV"] - 1
        out.append(f"Discounted orders have an average value {diff:+.1%} vs non-discounted - "
                   f"{'discounts are not visibly growing basket size' if abs(diff) < 0.03 else 'a measurable gap'}.")

    top5 = customers["Revenue"].head(max(1, len(customers) // 5)).sum() / customers["Revenue"].sum()
    out.append(f"Top 20% of customers ({max(1, len(customers) // 5)}) contribute {top5:.1%} of revenue.")
    declining = customers[customers["Segment"] == "Key account - declining"]
    if len(declining):
        out.append(f"{len(declining)} key account(s) are declining year on year: "
                   + ", ".join(declining["Customer ID"].head(5)) + ".")

    flagged = anomalies[anomalies["Anomaly"] == "Yes"]
    out.append("Unusual months (|z| > %.0f): %s." % (
        config.ANOMALY_Z,
        ", ".join(f"{d:%b %Y}" for d in flagged["Month Start"]) if len(flagged) else "none"))
    out.append(f"Linear-trend projection for {projection['Month'].iloc[0]:%b %Y}: "
               f"{projection['Projected Revenue'].iloc[0]:,.0f} "
               f"(range {projection['Lower'].iloc[0]:,.0f} - {projection['Upper'].iloc[0]:,.0f}; no seasonality).")
    return out
