"""Matplotlib charts (saved as PNG, no GUI needed)."""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mtick  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import config  # noqa: E402

plt.rcParams.update({
    "figure.facecolor": config.SURFACE, "axes.facecolor": config.SURFACE,
    "savefig.facecolor": config.SURFACE, "text.color": config.INK,
    "axes.labelcolor": config.INK2, "xtick.color": config.INK2, "ytick.color": config.INK2,
    "font.size": 10, "axes.titlesize": 13, "axes.titleweight": "bold",
})


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(config.GRID)
    ax.grid(axis=grid_axis, color=config.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _k(v, _=None):
    return f"{v / 1000:,.0f}k"


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def monthly_trend(m, proj, out: Path) -> Path:
    c = m[m["Complete"]]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(c["Month Start"], c["Revenue"], color=config.BLUE, lw=2, label="Monthly revenue")
    ax.plot(c["Month Start"], c["3M Avg"], color=config.ORANGE, lw=2, ls="--", label="3-month average")
    if proj is not None and len(proj):
        ax.plot(proj["Month"], proj["Projected Revenue"], color=config.INK2, lw=2, ls=":",
                label="Linear-trend projection")
        ax.fill_between(proj["Month"], proj["Lower"], proj["Upper"], color=config.INK2, alpha=0.12, lw=0)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_k))
    ax.set_title("Monthly revenue", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    _style(ax)
    return _save(fig, out)


def category_revenue(cats, out: Path) -> Path:
    d = cats.sort_values("Revenue")
    labels = ["\n".join(textwrap.wrap(c, 26)) for c in d["Category"]]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bars = ax.barh(labels, d["Revenue"], color=config.BLUE, height=0.62)
    ax.bar_label(bars, labels=[f"{r:,.0f}  ({s:.1%})" for r, s in zip(d["Revenue"], d["Share %"])],
                 padding=4, fontsize=9, color=config.INK2)
    ax.set_xlim(0, d["Revenue"].max() * 1.22)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_k))
    ax.set_title("Revenue by category", loc="left")
    _style(ax, grid_axis="x")
    return _save(fig, out)


def seasonality_heatmap(season, out: Path) -> Path:
    d = season.set_index("Category")
    cmap = LinearSegmentedColormap.from_list("blues", config.SEQ_BLUE)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    im = ax.imshow(d.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_xticks(range(d.shape[1]), d.columns)
    ax.set_yticks(range(d.shape[0]), ["\n".join(textwrap.wrap(c, 26)) for c in d.index])
    thresh = d.to_numpy().min() + 0.6 * (d.to_numpy().max() - d.to_numpy().min())
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.iat[i, j]
            ax.text(j, i, f"{v / 1000:.1f}k", ha="center", va="center", fontsize=8,
                    color="white" if v > thresh else config.INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Seasonality: average monthly revenue by category", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cb.ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v / 1000:.1f}k"))
    cb.outline.set_visible(False)
    return _save(fig, out)


def location_payment(lp, out: Path) -> Path:
    d = lp.set_index("Location").drop(index="Total", columns="Total")
    n = len(d.columns)
    x = np.arange(len(d.index))
    w = 0.8 / n
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for i, col in enumerate(d.columns):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, d[col], w * 0.94,
                      color=config.SERIES[i % len(config.SERIES)], label=col)
        ax.bar_label(bars, labels=[_k(v) for v in d[col]], padding=3, fontsize=9, color=config.INK2)
    ax.set_xticks(x, d.index)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(_k))
    ax.set_ylim(0, d.to_numpy().max() * 1.28)
    ax.set_title("Revenue by location and payment method", loc="left")
    ax.legend(frameon=False, loc="upper right", ncol=n)
    _style(ax)
    return _save(fig, out)


def segment_chart(seg, out: Path) -> Path:
    d = seg.sort_values("Revenue")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    bars = ax.barh(d["Segment"], d["Revenue"], color=config.BLUE, height=0.6)
    ax.bar_label(bars, labels=[f"{n} customers, {s:.0%} of revenue"
                               for n, s in zip(d["Customers"], d["Share of Revenue"])],
                 padding=4, fontsize=9, color=config.INK2)
    ax.set_xlim(0, d["Revenue"].max() * 1.35)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_k))
    ax.set_title("Customer segments (value tier x 12-month momentum)", loc="left")
    _style(ax, grid_axis="x")
    return _save(fig, out)


def build_all(outdir: Path, monthly, projection, cats, season, lp, seg) -> dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    return {
        "Monthly revenue trend": monthly_trend(monthly, projection, outdir / "01_monthly_trend.png"),
        "Revenue by category": category_revenue(cats, outdir / "02_category_revenue.png"),
        "Seasonality heatmap": seasonality_heatmap(season, outdir / "03_seasonality_heatmap.png"),
        "Location x payment method": location_payment(lp, outdir / "04_location_payment.png"),
        "Customer segments": segment_chart(seg, outdir / "05_customer_segments.png"),
    }
