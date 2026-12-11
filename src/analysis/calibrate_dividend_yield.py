"""
Estimate the dividend yield of the Turkish stock market from the gap between the BIST 100
return index (dividends reinvested) and the BIST 100 price index.

    yearly dividend yield ~ (1 + return-index change) / (1 + price-index change) - 1

The REIT series is a price index, so the robustness check adds an assumed dividend yield to
it. Using the market-wide yield estimated here anchors that assumption in data instead of a
round guess. Caveat: REIT dividend policy can differ from the market average.

Input : data/raw/bist100_total_return.csv, data/raw/bist100_price.csv
Output: results/tables/bist100_dividend_yield.csv (per calendar year + full-sample average)

Usage (from the project root):
    python src/analysis/calibrate_dividend_yield.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing.build_monthly_dataset import month_end, read_evds  # noqa: E402

TABLES = PROJECT_ROOT / "results" / "tables"
OUT = TABLES / "bist100_dividend_yield.csv"


def main() -> None:
    total = month_end(read_evds("bist100_total_return.csv"))
    price = month_end(read_evds("bist100_price.csv"))
    both = pd.concat({"total": total, "price": price}, axis=1).dropna()

    ratio = (both["total"] / both["price"]).rename_axis("date")  # grows by the reinvested dividends
    yearly_level = ratio.groupby(ratio.index.year.rename("year")).last()
    yearly = yearly_level.pct_change().dropna()            # full calendar years only
    yearly = yearly[yearly.index < both.index[-1].year] if both.index[-1].month < 12 else yearly

    n_years = len(yearly)
    average = (1 + yearly).prod() ** (1 / n_years) - 1

    out = yearly.rename("dividend_yield").to_frame()
    out.loc["average"] = average
    TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index_label="year")

    print("Implied BIST 100 dividend yield by calendar year:")
    print(yearly.map(lambda v: f"{v:.2%}").to_string())
    print(f"\nGeometric average {yearly.index[0]}-{yearly.index[-1]}: {average:.2%} a year "
          f"(min {yearly.min():.2%}, max {yearly.max():.2%})")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
