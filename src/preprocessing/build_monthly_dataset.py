"""
Turn the raw data into the monthly dataset used by the backtests.

Steps
  1. Read every raw series and convert it to month-end values (last available observation
     of each month; never the monthly average).
  2. Build derived series:
       - gold: splice the Istanbul Gold Exchange archive (TRY/kg, to 2018-06) with the
         Borsa Istanbul TRY/kg contract (from 2018-07), divide by 1000 -> TRY per gram;
         zero prices in the archive are data errors and are treated as missing
       - S&P 500 in TRY: SPY (USD, dividend-adjusted) x USD/TRY
       - cash leg (money market fund proxy): overnight rate accrued daily (simple, ACT/365)
       - 1-month TRY and USD deposits: each month a new 1-month deposit is opened at the
         latest rate of the previous month (simple, ACT/365); the USD deposit is also
         converted to TRY
  3. Save each monthly series to data/interim/ and two merged files to data/processed/:
       turkey_monthly.csv        5 risky assets (TRY index levels) + CASH (monthly return).
                                 This is the file faber_replication.py --csv reads.
       turkey_monthly_extra.csv  conversion, exit and check series (USD/TRY, CPI, deposits, TLREF)

Usage (from the project root):
    python src/preprocessing/build_bond_returns.py      # first: government bond index
    python src/preprocessing/build_monthly_dataset.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_collection.investing_csv import read_investing_monthly  # noqa: E402

RAW = PROJECT_ROOT / "data" / "raw"
INTERIM = PROJECT_ROOT / "data" / "interim"
PROCESSED = PROJECT_ROOT / "data" / "processed"

GOLD_SPLICE_DATE = "2018-07-01"   # first day of the Borsa Istanbul TRY/kg series
ASSETS = ["BIST100", "SP500_TRY", "GOV_BOND_2Y", "GOLD", "REIT"]


# ---------------------------------------------------------------- readers
def read_evds(file: str) -> pd.Series:
    """EVDS export: a 'Tarih' (date) column in dd-mm-yyyy plus one value column."""
    df = pd.read_csv(RAW / file)
    value_col = next(c for c in df.columns if c.startswith("TP_"))
    # "Tarih" is the date column name assigned by EVDS (Turkish for "date").
    dates = pd.to_datetime(df["Tarih"], format="%d-%m-%Y")
    s = pd.Series(pd.to_numeric(df[value_col], errors="coerce").to_numpy(), index=dates, name=value_col)
    return s.sort_index()


def read_evds_monthly(file: str) -> pd.Series:
    """EVDS monthly export: dates look like 2005-1."""
    df = pd.read_csv(RAW / file)
    value_col = next(c for c in df.columns if c.startswith("TP_"))
    dates = pd.to_datetime(df["Tarih"], format="%Y-%m") + pd.offsets.MonthEnd(0)
    return pd.Series(pd.to_numeric(df[value_col], errors="coerce").to_numpy(), index=dates, name=value_col)


def month_end(s: pd.Series) -> pd.Series:
    """Last available value of each month."""
    return s.dropna().resample("ME").last()


# ---------------------------------------------------------------- derived series
def gold_try_per_gram() -> pd.Series:
    archive = read_evds("gold_try_kg_archive.csv").replace(0, np.nan)
    bist = read_evds("gold_try_kg_bist.csv")
    spliced = pd.concat([archive[archive.index < GOLD_SPLICE_DATE], bist[bist.index >= GOLD_SPLICE_DATE]])
    return month_end(spliced) / 1000


def accrue_daily_rate(rate_pct: pd.Series) -> pd.Series:
    """Index of money invested at an overnight rate (% simple annual), ACT/365.

    Each observed rate earns interest until the next observation date, so weekends
    and holidays are covered by the rate of the last business day before them.
    """
    r = rate_pct.dropna()
    days = r.index.to_series().diff().shift(-1).dt.days.fillna(1)
    growth = 1 + r / 100 * days / 365
    # value at the START of each day; the index on date d includes interest up to d
    index = growth.cumprod().shift(1).fillna(1.0)
    return index


def monthly_deposit_index(rate_pct: pd.Series) -> pd.Series:
    """1-month deposit rolled monthly: month t earns the last rate published in month t-1."""
    rate = month_end(rate_pct)
    days = rate.index.day.to_numpy()                      # days in each month (month-end dates)
    ret = (rate.shift(1) / 100 * days / 365).rename("return")
    return (1 + ret.fillna(0)).cumprod()  # starts at 1 in the first month


# ---------------------------------------------------------------- main
def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    usd_try = month_end(read_evds("usd_try.csv")).rename("USDTRY")

    spy = pd.read_csv(RAW / "global_equities_usd.csv", parse_dates=["Date"]).set_index("Date").iloc[:, 0]
    spy_usd = month_end(spy).rename("SP500_USD")

    bond = pd.read_csv(INTERIM / "gov_bond_2y_tr.csv", parse_dates=["date"]).set_index("date")["index"]

    cash_index = month_end(accrue_daily_rate(read_evds("overnight_rate.csv"))).rename("CASH_INDEX")

    series = {
        "BIST100": month_end(read_evds("bist100_total_return.csv")),
        "SP500_TRY": (spy_usd * usd_try).dropna(),
        "GOV_BOND_2Y": bond,
        "GOLD": gold_try_per_gram(),
        "REIT": read_investing_monthly(RAW / "reit_gyo_investing.csv"),
        "CASH_INDEX": cash_index,
        "USDTRY": usd_try,
        "SP500_USD": spy_usd,
        "CPI": read_evds_monthly("cpi.csv"),
        "DEP_TRY_INDEX": monthly_deposit_index(read_evds("deposit_1m_rate.csv")),
        "DEP_USD_INDEX_USD": monthly_deposit_index(read_evds("deposit_1m_usd_rate.csv")),
        "TLREF_INDEX": month_end(read_evds("tlref_index.csv")),
    }
    series["DEP_USD_INDEX_TRY"] = (series["DEP_USD_INDEX_USD"] * usd_try).dropna()

    for name, s in series.items():
        s.rename(name).to_csv(INTERIM / f"{name.lower()}_monthly.csv", index_label="date")

    panel = pd.DataFrame(series)
    panel.index.name = "date"

    # Common sample: every risky asset and the cash leg must be available in every month.
    # The sample starts after the last month in which any of them is missing, so the
    # backtest never computes a return across a gap (e.g. the gold archive has no
    # quotes in October 2005).
    core = panel[ASSETS + ["CASH_INDEX"]]
    end = core.apply(lambda c: c.last_valid_index()).min()
    core = core.loc[:end]
    incomplete = core.index[core.isna().any(axis=1)]
    start = core.index[core.index > incomplete.max()][0] if len(incomplete) else core.index[0]
    panel = panel.loc[start:end]

    main_file = panel[ASSETS].copy()
    main_file["CASH"] = panel["CASH_INDEX"].pct_change()
    main_file.to_csv(PROCESSED / "turkey_monthly.csv", index_label="date")

    extra_cols = [c for c in panel.columns if c not in ASSETS]
    panel[extra_cols].to_csv(PROCESSED / "turkey_monthly_extra.csv", index_label="date")

    # ------------------------------------------------------------ report
    print(f"Common sample: {start:%Y-%m} to {end:%Y-%m} ({len(panel)} months)\n")
    print("Coverage of each series (first and last month, missing months inside the sample):")
    for name in panel.columns:
        s = panel[name]
        first, last = s.first_valid_index(), s.last_valid_index()
        gaps = s.loc[first:last].isna().sum() if first is not None else len(s)
        print(f"  {name:<18} {first:%Y-%m} - {last:%Y-%m}  missing inside: {gaps}")

    rets = main_file[ASSETS].pct_change(fill_method=None)
    big = rets[rets.abs() > 0.25].stack()
    print("\nMonthly asset moves above 25% (check against known events):")
    print(big.map(lambda v: f"{v:+.1%}").to_string() if len(big) else "  none")

    tl = panel[["CASH_INDEX", "TLREF_INDEX"]].dropna().pct_change().dropna()
    if len(tl):
        diff = (tl["CASH_INDEX"] - tl["TLREF_INDEX"]) * 12
        print(f"\nCash proxy vs TLREF index ({tl.index[0]:%Y-%m} to {tl.index[-1]:%Y-%m}): "
              f"correlation {tl.corr().iloc[0, 1]:.3f}, mean annualised gap {diff.mean():+.2%}")

    print(f"\nSaved: {PROCESSED / 'turkey_monthly.csv'}")
    print(f"Saved: {PROCESSED / 'turkey_monthly_extra.csv'}")


if __name__ == "__main__":
    main()
