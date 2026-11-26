"""Command-line entry point for the automated sales report.

Examples
--------
python main.py                                   # run once with defaults
python main.py --input data/retail_store_sales.csv --start 2023-01-01 --end 2024-12-31
python main.py --drop-outliers --top-n 20
python main.py --schedule 09:00                  # keep running, regenerate daily at 09:00
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from sales_report import analysis, charts, cleaning, config, report

log = logging.getLogger("sales_report")


def run(input_path: Path, output_root: Path, start=None, end=None, top_n: int = config.TOP_N_ITEMS,
        drop_outliers: bool = False, make_html: bool = True) -> Path:
    t0 = time.perf_counter()
    raw = cleaning.load_data(input_path)
    df, quality = cleaning.clean_data(raw, drop_outliers=drop_outliers)

    if start is not None:
        df = df[df["Transaction Date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["Transaction Date"] <= pd.Timestamp(end)]
    if df.empty:
        raise ValueError("No rows left after applying the date filter.")
    df = df.reset_index(drop=True)

    kpi_df = analysis.kpis(df)
    monthly = analysis.monthly_summary(df)
    anomalies = analysis.monthly_anomalies(monthly)
    projection = analysis.trend_projection(monthly)
    cats = analysis.category_summary(df)
    cat_year_wide, cat_year_long = analysis.category_year(df)
    season = analysis.seasonality(df)
    loc_pay = analysis.location_payment(df)
    mix = analysis.channel_mix(df)
    items = analysis.top_items(df, top_n)
    customers = analysis.customer_segments(df)
    segments = analysis.segment_summary(customers)
    insights = analysis.build_insights(df, monthly, cats, mix, customers, anomalies, projection)

    run_dir = output_root / f"{datetime.now():%Y-%m-%d}"
    chart_files = charts.build_all(run_dir / "charts", monthly, projection, cats, season, loc_pay, segments)

    period_text = f"{df['Transaction Date'].min():%d %b %Y} to {df['Transaction Date'].max():%d %b %Y}"
    sheets = {
        "Monthly": monthly,
        "Categories": cats,
        "Category x Year": cat_year_wide,
        "Category Year (long)": cat_year_long,
        "Seasonality": season,
        "Location x Payment": loc_pay,
        "Channel Mix": mix,
        "Top Items": items,
        "Customers": customers,
        "Segments": segments,
        "Anomalies": anomalies,
        "Projection": projection,
    }
    xlsx = report.write_excel(run_dir / "sales_report.xlsx", kpi_df=kpi_df, insights=insights,
                              quality=quality, charts=chart_files, sheets=sheets, clean_df=df,
                              period_text=period_text)
    log.info("Excel report: %s", xlsx)
    if make_html:
        html_path = report.write_html(
            run_dir / "sales_report.html", kpi_df=kpi_df, insights=insights, quality=quality,
            charts=chart_files, period_text=period_text,
            tables={"Monthly (last 12 months)": monthly.tail(12), "Categories": cats,
                    "Top items": items, "Customer segments": segments})
        log.info("HTML report: %s", html_path)
    log.info("Done in %.1fs", time.perf_counter() - t0)
    return run_dir


def run_scheduled(at: str, **kwargs) -> None:
    """Simple built-in scheduler: regenerate the report every day at HH:MM."""
    hh, mm = (int(p) for p in at.split(":"))
    while True:
        now = datetime.now()
        nxt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if nxt <= now:
            nxt += timedelta(days=1)
        log.info("Next run at %s", nxt)
        time.sleep((nxt - now).total_seconds())
        try:
            run(**kwargs)
        except Exception:  # keep the scheduler alive
            log.exception("Scheduled run failed")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the automated sales report.")
    p.add_argument("--input", type=Path, default=config.DEFAULT_INPUT, help="CSV file with sales data")
    p.add_argument("--output", type=Path, default=config.DEFAULT_OUTPUT, help="Output root folder")
    p.add_argument("--start", help="Only include sales on/after YYYY-MM-DD")
    p.add_argument("--end", help="Only include sales on/before YYYY-MM-DD")
    p.add_argument("--top-n", type=int, default=config.TOP_N_ITEMS, help="Rows in the Top Items table")
    p.add_argument("--drop-outliers", action="store_true", help="Remove IQR outliers instead of just flagging")
    p.add_argument("--no-html", action="store_true", help="Skip the HTML report")
    p.add_argument("--schedule", metavar="HH:MM", help="Run every day at this time (keeps running)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    a = parse_args(argv)
    kwargs = dict(input_path=a.input, output_root=a.output, start=a.start, end=a.end,
                  top_n=a.top_n, drop_outliers=a.drop_outliers, make_html=not a.no_html)
    if a.schedule:
        run(**kwargs)  # run once immediately, then on schedule
        run_scheduled(a.schedule, **kwargs)
        return 0
    run(**kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
