"""
Compare our US replication (ETF data) with the results Faber (2013) published.

Faber's own data are index total returns for 1973-2012; ours are ETF returns (with fees)
from about 2007, so only the overlapping years can be compared and small gaps are expected.
Reference points reported in Faber (2013, February update):
  - the timing portfolio had one losing year in 1973-2012: 2008, -0.59%
  - maximum drawdown: buy & hold about 46%, timing below 10%
  - the investor was invested about 70% of the time on average
  - the timing portfolio trailed buy & hold in each year 2009-2012
Add Faber's full yearly table (his Figure 14) to FABER_YEARLY to compare year by year.

Input : results/backtests/faber_monthly_returns_us_10m.csv and faber_signals_us_10m.csv
        (written by `python src/backtesting/faber_replication.py`)
Output: results/tables/faber_comparison.csv

Usage (from the project root):
    python src/backtesting/faber_replication.py      # needs internet (Yahoo Finance)
    python src/analysis/compare_faber.py
"""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKTESTS = PROJECT_ROOT / "results" / "backtests"
TABLES = PROJECT_ROOT / "results" / "tables"

# Faber (2013), yearly returns of the equal-weight portfolios. Only verified values are filled in.
FABER_YEARLY = {
    # year: (buy & hold, timing)
    2008: (None, -0.0059),
}
FABER_MAX_DD = {"Buy & Hold": -0.46, "Timing": -0.10}   # timing: "less than 10%"
FABER_INVESTED = 0.70


def main() -> None:
    rets = pd.read_csv(BACKTESTS / "faber_monthly_returns_us_10m.csv", parse_dates=[0], index_col=0)
    signals = pd.read_csv(BACKTESTS / "faber_signals_us_10m.csv", parse_dates=[0], index_col=0)
    bh_col = next(c for c in rets.columns if c.startswith("Buy"))
    tm_col = next(c for c in rets.columns if c.startswith("Timing"))

    yearly = (1 + rets).groupby(rets.index.year).prod() - 1
    full_years = rets.groupby(rets.index.year).size() == 12
    yearly = yearly[full_years]

    rows = []
    for year, (r_bh, r_tm) in yearly[[bh_col, tm_col]].iterrows():
        f_bh, f_tm = FABER_YEARLY.get(year, (None, None))
        rows.append({"year": year, "ours_bh": r_bh, "ours_timing": r_tm, "faber_bh": f_bh, "faber_timing": f_tm,
                     "timing_beats_bh": r_tm > r_bh})
    table = pd.DataFrame(rows).set_index("year")
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "faber_comparison.csv")

    def fmt(v):
        return "" if v is None or pd.isna(v) else f"{v:+.2%}"

    print("Calendar-year returns, ETF replication vs. Faber (2013):")
    shown = table.copy()
    for c in ("ours_bh", "ours_timing", "faber_bh", "faber_timing"):
        shown[c] = shown[c].map(fmt)
    print(shown.loc[:2012].to_string())

    def max_dd(r):
        w = (1 + r).cumprod()
        return (w / w.cummax() - 1).min()

    sub = rets.loc[:"2012-12"]
    losing = table.loc[:2012]
    print("\nChecks against Faber's reported results (ETF sample up to 2012):")
    print(f"  Losing years for timing: {[y for y, v in losing['ours_timing'].items() if v < 0]} "
          f"(Faber: only 2008, -0.59%)")
    print(f"  2008: timing {fmt(table.loc[2008, 'ours_timing'])}, buy & hold {fmt(table.loc[2008, 'ours_bh'])}")
    print(f"  Timing trailed buy & hold in 2009-2012: "
          f"{[y for y in range(2009, 2013) if y in table.index and not table.loc[y, 'timing_beats_bh']]} "
          f"(Faber: all four years)")
    print(f"  Max drawdown to 2012: buy & hold {max_dd(sub[bh_col]):.1%}, timing {max_dd(sub[tm_col]):.1%} "
          f"(Faber 1973-2012: about {FABER_MAX_DD['Buy & Hold']:.0%} and better than {FABER_MAX_DD['Timing']:.0%})")
    print(f"  Average share invested: {signals.loc[:'2012-12'].mean().mean():.0%} (Faber: about {FABER_INVESTED:.0%})")
    print(f"\nSaved: {TABLES / 'faber_comparison.csv'}")


if __name__ == "__main__":
    main()
