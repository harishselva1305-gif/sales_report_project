# Automated Sales Report (Python for Data Analysis project)

One command turns `data/retail_store_sales.csv` into a cleaned dataset, an Excel workbook
(16 sheets + charts), a self-contained HTML report and PNG charts.

```bash
pip install -r requirements.txt
python main.py                                   # outputs to output/<today>/
python main.py --start 2023-01-01 --end 2024-12-31
python main.py --drop-outliers --top-n 20
python main.py --schedule 09:00                  # run now, then every day at 09:00
python -m pytest -q                              # 8 unit tests
```

## Where each syllabus topic is used

| Topic | Where | What it does |
|---|---|---|
| NumPy | `analysis.kpis`, `trend_projection`, `customer_segments` | `np.sum/mean/median/percentile`, `np.polyfit` trend line, `np.select` segment rules, `np.isclose` integrity check |
| DataFrames & Series | `cleaning.py`, `analysis.py` | typed columns, `.map`, `.where`, vectorised maths on Series |
| Filtering & sorting | `main.run` (date filter), `top_items`, `monthly_anomalies`, `category_summary` | boolean masks, `sort_values`, `head` |
| GroupBy & aggregation | `category_summary`, `monthly_summary`, `channel_mix`, `customer_segments` | named aggregation, `transform("quantile")`, rolling mean, MoM / YoY |
| Merge / join / concat | `category_summary` (merge with department table), `customer_segments` (merge favourite category), `channel_mix` (`pd.concat` with keys), `_repair_items` (lookup join) | |
| Pivot tables & melt | `category_year` (`pivot_table` + `margins`, then `melt` to long form), `seasonality`, `location_payment` | |
| Missing data | `cleaning._repair_numeric`, `_repair_items` | rebuilds gaps with the data's own rules instead of blind mean-fill (see below) |
| Outliers | `cleaning.flag_outliers`, `monthly_anomalies` | IQR fences per category, z-score per month |
| Automation | `main.py` | CLI (argparse), logging, dated output folders, built-in daily scheduler, tests |

## Data findings that shaped the design

* `Total Spent == Price Per Unit x Quantity` on every complete row, and every `Item` has exactly one price.
  So missing price / quantity / total / item values are **recovered exactly**, not guessed:
  609 prices (from Total / Quantity) and 1,213 items (from Category + Price).
* 604 rows have both Quantity and Total Spent missing: revenue cannot be rebuilt, so they are dropped
  (reported on the Summary sheet).
* `Discount Applied` is missing on about a third of rows and cannot be inferred, so it stays as its own level, `Unknown`.
* Data ends on 18 Jan 2025: January 2025 and the year 2025 are marked **partial** and left out of growth maths.
* All 25 customers buy almost daily, so classic RFM is uninformative. Customers are segmented by
  revenue tier x last-12-month momentum instead.
* The projection is a plain linear trend (no seasonality). Treat it as a baseline, not a forecast.

## Scheduling without extra libraries

* **Built in:** `python main.py --schedule 09:00` (keep the terminal/service running).
* **Linux/macOS cron:** `0 9 * * * cd /path/to/sales_report_project && python main.py >> output/run.log 2>&1`
* **Windows Task Scheduler:** action `python.exe`, arguments `main.py`, start in the project folder.

## Layout

```
main.py                 CLI + orchestration
sales_report/config.py  paths, thresholds, colours, category -> department table
sales_report/cleaning.py  load, types, duplicates, repair, outliers, features
sales_report/analysis.py  KPIs, groupby, pivot/melt, merge/concat, customers, trend, insights
sales_report/charts.py  5 matplotlib charts
sales_report/report.py  Excel (openpyxl) and HTML writers
tests/test_pipeline.py  unit tests on a small synthetic dataset
```

## Ideas to extend

Email the HTML report with `smtplib`, read from a database with `pd.read_sql`, add per-store
data, or swap the linear trend for a seasonal model (statsmodels).
