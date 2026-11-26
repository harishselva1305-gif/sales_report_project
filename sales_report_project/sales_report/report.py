"""Excel and HTML report writers."""
from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="0D366B")
HEADER_FONT = Font(name=FONT, bold=True, color="FFFFFF")
BASE_FONT = Font(name=FONT, size=10)
TITLE_FONT = Font(name=FONT, size=16, bold=True)
SECTION_FONT = Font(name=FONT, size=12, bold=True, color="0D366B")
FORMATS = {"money": "#,##0.00", "int": "#,##0", "pct": "0.0%", "text": "General"}


def _clean_cell(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if hasattr(v, "item"):
        return v.item()
    return v


def _col_format(name: str, series: pd.Series) -> str | None:
    if pd.api.types.is_datetime64_any_dtype(series):
        return "mmm yyyy" if "Month" in name else "yyyy-mm-dd"
    if pd.api.types.is_bool_dtype(series):
        return None
    if pd.api.types.is_float_dtype(series):
        if "%" in name or name in {"Share of Revenue"}:
            return "0.0%"
        return "#,##0.00"
    if pd.api.types.is_integer_dtype(series):
        return "#,##0" if name not in {"Year", "Quarter", "Month", "Rank", "R", "F", "M"} else "0"
    return None


def write_df(wb: Workbook, title: str, df: pd.DataFrame, freeze: bool = True, filter_: bool = True):
    ws = wb.create_sheet(title[:31])
    for r in dataframe_to_rows(df.astype(object), index=False, header=True):
        ws.append([_clean_cell(v) for v in r])
    for c in ws[1]:
        c.fill, c.font = HEADER_FILL, HEADER_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    formats = [_col_format(str(n), df[n]) for n in df.columns]
    for row in ws.iter_rows(min_row=2):
        for cell, fmt in zip(row, formats):
            cell.font = BASE_FONT
            if fmt:
                cell.number_format = fmt
    for i, name in enumerate(df.columns, start=1):
        sample = df[name].head(300).astype(str).str.len().max() if len(df) else 0
        ws.column_dimensions[get_column_letter(i)].width = min(max(len(str(name)), int(sample or 0)) + 3, 38)
    if freeze:
        ws.freeze_panes = "A2"
    if filter_ and len(df):
        ws.auto_filter.ref = ws.dimensions
    return ws


def _summary_sheet(wb, kpi_df, insights, dq_summary, period_text):
    ws = wb.active
    ws.title = "Summary"
    ws["A1"], ws["A1"].font = "Automated Sales Report", TITLE_FONT
    ws["A2"] = f"{period_text}   |   Generated {datetime.now():%d %b %Y %H:%M}   |   Amounts in the dataset's currency units"
    ws["A2"].font = Font(name=FONT, size=9, italic=True, color="52514E")

    r = 4
    ws.cell(r, 1, "Key metrics").font = SECTION_FONT
    for _, row in kpi_df.iterrows():
        r += 1
        ws.cell(r, 1, row["Metric"]).font = BASE_FONT
        c = ws.cell(r, 2, _clean_cell(row["Value"]))
        c.font, c.number_format = Font(name=FONT, size=10, bold=True), FORMATS[row["Format"]]
        c.alignment = Alignment(horizontal="right")
    r += 2
    ws.cell(r, 1, "Key insights (auto-generated)").font = SECTION_FONT
    for text in insights:
        r += 1
        ws.cell(r, 1, "• " + text).font = BASE_FONT
    r += 2
    ws.cell(r, 1, "Data quality highlights").font = SECTION_FONT
    for _, row in dq_summary.iterrows():
        r += 1
        ws.cell(r, 1, row["Check"]).font = BASE_FONT
        c = ws.cell(r, 2, _clean_cell(row["Value"]))
        c.font, c.number_format = BASE_FONT, "#,##0"
    ws.column_dimensions["A"].width = 52
    ws.column_dimensions["B"].width = 24
    ws.sheet_view.showGridLines = False


def _dashboard_sheet(wb, charts: dict[str, Path]):
    ws = wb.create_sheet("Dashboard")
    ws.sheet_view.showGridLines = False
    row = 1
    for title, path in charts.items():
        ws.cell(row, 1, title).font = SECTION_FONT
        img = XLImage(str(path))
        scale = 860 / img.width
        img.width, img.height = 860, int(img.height * scale)
        ws.add_image(img, f"A{row + 1}")
        row += int(img.height / 20) + 4


def write_excel(path: Path, *, kpi_df, insights, quality, charts, sheets: dict[str, pd.DataFrame],
                clean_df: pd.DataFrame, period_text: str) -> Path:
    wb = Workbook()
    _summary_sheet(wb, kpi_df, insights, quality["summary"], period_text)
    _dashboard_sheet(wb, charts)
    for name, df in sheets.items():
        write_df(wb, name, df)
    write_df(wb, "Data Quality", quality["missing"], filter_=False)
    export_cols = ["Transaction ID", "Customer ID", "Category", "Item", "Price Per Unit", "Quantity",
                   "Total Spent", "Payment Method", "Location", "Transaction Date", "Discount Applied",
                   "Year", "Quarter", "Weekday", "Data Repaired", "Is Outlier", "Z Score"]
    write_df(wb, "Cleaned Data", clean_df[export_cols])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path


# ------------------------------------------------------------------- HTML --
def _pretty(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            out[col] = s.dt.strftime("%b %Y" if "Month" in str(col) else "%Y-%m-%d")
        elif pd.api.types.is_float_dtype(s):
            if "%" in str(col) or col == "Share of Revenue":
                out[col] = s.map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
            else:
                out[col] = s.map(lambda v: "" if pd.isna(v) else f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}")
        elif pd.api.types.is_integer_dtype(s) and str(col) not in {"Year", "Rank"}:
            out[col] = s.map(lambda v: f"{v:,}")
    return out


def _table(df: pd.DataFrame) -> str:
    return _pretty(df).to_html(index=False, border=0, classes="tbl", na_rep="", escape=True)


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


CSS = """
:root{--bg:#fcfcfb;--card:#fff;--ink:#0b0b0b;--ink2:#52514e;--line:#e6e5e1;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root{--bg:#1a1a19;--card:#232321;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3a37;--accent:#3987e5}
img.chart{background:#fcfcfb;border-radius:8px}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,Segoe UI,Arial,sans-serif}
main{max-width:1040px;margin:0 auto;padding:24px 16px 64px}
h1{margin:0 0 4px;font-size:26px}h2{margin:36px 0 12px;font-size:19px}.sub{color:var(--ink2);margin:0 0 24px;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.kpi .l{color:var(--ink2);font-size:12px}.kpi .v{font-size:22px;font-weight:700;margin-top:2px}
ul.ins{padding-left:20px}ul.ins li{margin:6px 0}
img.chart{width:100%;height:auto;border:1px solid var(--line);border-radius:10px;margin:8px 0}
.scroll{overflow-x:auto}table.tbl{border-collapse:collapse;width:100%;font-size:13px}
.tbl th{background:#0d366b;color:#fff;text-align:right;padding:6px 10px;white-space:nowrap}
.tbl td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.tbl th:first-child,.tbl td:first-child{text-align:left}
"""


def write_html(path: Path, *, kpi_df, insights, quality, charts, tables: dict[str, pd.DataFrame],
               period_text: str) -> Path:
    def kpi_value(row):
        v, f = row["Value"], row["Format"]
        return {"money": f"{v:,.0f}", "int": f"{v:,}", "pct": f"{v:.1%}"}.get(f, html.escape(str(v)))

    cards = "".join(f'<div class="kpi"><div class="l">{html.escape(r["Metric"])}</div>'
                    f'<div class="v">{kpi_value(r)}</div></div>'
                    for _, r in kpi_df.head(10).iterrows())
    ins = "".join(f"<li>{html.escape(t)}</li>" for t in insights)
    imgs = "".join(f'<h2>{html.escape(t)}</h2><img class="chart" alt="{html.escape(t)}" '
                   f'src="data:image/png;base64,{_b64(p)}">' for t, p in charts.items())
    tbls = "".join(f'<h2>{html.escape(t)}</h2><div class="scroll">{_table(d)}</div>'
                   for t, d in {**tables, "Data quality": quality["summary"]}.items())
    doc = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1">'
           f'<title>Sales Report</title><style>{CSS}</style></head><body><main>'
           f'<h1>Automated Sales Report</h1><p class="sub">{html.escape(period_text)} &middot; '
           f'generated {datetime.now():%d %b %Y %H:%M}</p>'
           f'<div class="kpis">{cards}</div><h2>Key insights</h2><ul class="ins">{ins}</ul>'
           f'{imgs}{tbls}</main></body></html>')
    path.write_text(doc, encoding="utf-8")
    return path
