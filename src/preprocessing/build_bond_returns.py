"""
Build a monthly total return index for Turkish government bonds from the 2-year benchmark yield.

No BIST-KYD bond index is available to this project, so returns are computed for a
constant-maturity par bond (the method used for long-run international bond return series):

  1. At the end of month t-1 buy a T-year bond at par: its coupon equals the yield y(t-1).
  2. At the end of month t the bond has T - 1/12 years left. Reprice it at the new yield y(t).
  3. The monthly return is the change in its full (dirty) price, which includes accrued coupon.
  4. Sell it and buy a new T-year par bond. Repeat.

Yields are treated as annual compound rates with annual coupons; Turkish benchmark yields
are quoted on a compound annual basis.

As a cross-check the script also computes the duration-convexity approximation
    R ~ y(t-1)/12 - D * dy + 0.5 * C * dy^2
and reports how far the two methods differ.

Input : data/raw/tr_2y_yield_investing.csv  (investing.com, "Turkey 2-Year Bond Yield", monthly)
Output: data/interim/gov_bond_2y_tr.csv     (columns: yield, return, index; month-end dates)

Usage (from the project root):
    python src/preprocessing/build_bond_returns.py
    python src/preprocessing/build_bond_returns.py --maturity 2
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_collection.investing_csv import read_investing_monthly  # noqa: E402

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "tr_2y_yield_investing.csv"
OUT_FILE = PROJECT_ROOT / "data" / "interim" / "gov_bond_2y_tr.csv"


def bond_price(coupon: float, yld: float, years_left: float) -> float:
    """Full price per 1 of face value of an annual-coupon bond, valued at an arbitrary date.

    Cash flows fall at whole years from now minus the fraction already elapsed, so the
    price includes the coupon accrued since the last payment date.
    """
    n_cf = int(np.ceil(years_left - 1e-9))
    times = years_left - np.arange(n_cf)[::-1]          # e.g. 0.917, 1.917 for 1.917 years left
    times = times[times > 1e-9]
    cash = np.full(len(times), coupon)
    cash[-1] += 1.0                                      # principal at maturity
    return float(np.sum(cash / (1 + yld) ** times))


def par_bond_returns(yields: pd.Series, maturity: float) -> pd.Series:
    """Monthly holding-period return of a constant-maturity par bond."""
    y = yields.to_numpy()
    out = np.full(len(y), np.nan)
    for t in range(1, len(y)):
        if np.isnan(y[t - 1]) or np.isnan(y[t]):
            continue
        out[t] = bond_price(y[t - 1], y[t], maturity - 1 / 12) - 1.0
    return pd.Series(out, index=yields.index, name="return")


def approx_returns(yields: pd.Series, maturity: float) -> pd.Series:
    """Duration-convexity approximation, used only as a cross-check."""
    y_prev = yields.shift(1)
    # modified duration and convexity of an annual-coupon par bond
    D = (1 - (1 + y_prev) ** (-maturity)) / y_prev
    C = (2 / y_prev**2) * (1 - (1 + y_prev) ** (-maturity)) - (2 * maturity) / (y_prev * (1 + y_prev) ** (maturity + 1))
    dy = yields - y_prev
    return y_prev / 12 - D * dy + 0.5 * C * dy**2


def main() -> None:
    parser = argparse.ArgumentParser(description="Build government bond returns from benchmark yields")
    parser.add_argument("--input", default=str(RAW_FILE))
    parser.add_argument("--maturity", type=float, default=2.0, help="bond maturity in years (default 2)")
    args = parser.parse_args()

    yields = read_investing_monthly(Path(args.input), "yield") / 100   # percent -> decimal
    missing = pd.period_range(yields.index.min(), yields.index.max(), freq="M").size - len(yields)
    print(f"Yields: {yields.index.min():%Y-%m} to {yields.index.max():%Y-%m}, {len(yields)} months, "
          f"{missing} missing months, range {yields.min():.2%} to {yields.max():.2%}")

    ret = par_bond_returns(yields, args.maturity)
    check = approx_returns(yields, args.maturity)
    gap = (ret - check).abs()
    print(f"Repricing vs duration-convexity approximation: mean abs gap {gap.mean():.4%}, max {gap.max():.4%} per month")

    index = (1 + ret.fillna(0)).cumprod() * 100

    out = pd.DataFrame({"yield": yields, "return": ret, "index": index})
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index_label="date")

    yearly = (1 + ret).groupby(ret.index.year).prod() - 1
    print("\nCalendar-year returns:")
    print(yearly.rename_axis("year").map(lambda v: f"{v:7.2%}").to_string())
    print(f"\nSaved: {OUT_FILE}")


if __name__ == "__main__":
    main()
