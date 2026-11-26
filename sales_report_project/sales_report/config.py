"""Central configuration: paths, thresholds, lookup tables and chart colours."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "retail_store_sales.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "output"

REQUIRED_COLUMNS = [
    "Transaction ID", "Customer ID", "Category", "Item", "Price Per Unit",
    "Quantity", "Total Spent", "Payment Method", "Location",
    "Transaction Date", "Discount Applied",
]

# Dimension table used to demonstrate a merge/join (category -> department).
CATEGORY_META = {
    "Food": "Grocery & Fresh",
    "Milk Products": "Grocery & Fresh",
    "Butchers": "Grocery & Fresh",
    "Beverages": "Grocery & Fresh",
    "Patisserie": "Grocery & Fresh",
    "Furniture": "Home & Tech",
    "Electric household essentials": "Home & Tech",
    "Computers and electric accessories": "Home & Tech",
}

# Analysis thresholds
OUTLIER_IQR_K = 1.5        # Tukey fences per category
ANOMALY_Z = 2.0            # |z| above this flags an unusual month
FORECAST_MONTHS = 3
TOP_N_ITEMS = 15
COVERAGE_TOLERANCE_DAYS = 7  # tolerance when deciding if a month/year is "complete"

# Chart colours (validated categorical order + one-hue sequential ramp)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SERIES = [BLUE, ORANGE, AQUA]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
