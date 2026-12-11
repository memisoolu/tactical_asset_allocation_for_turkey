"""
Robustness checks for the Turkish Faber backtest. Every result is in real TRY (the headline
unit) and the signal is computed on nominal TRY prices (main specification) unless a test
changes it.

Tests
  1. lookback          SMA length 6, 8, 10, 12 months
  2. costs             one-way transaction cost of 0.1%, 0.25%, 0.5% per switch
  3. leave_one_out     drop each asset in turn (4 assets, 25% each)
  4. reit_dividends    add an assumed dividend yield of 1%, 2%, 3% a year to the REIT price index,
                       plus the BIST 100 average yield from calibrate_dividend_yield.py if available
  5. cash_tlref        cash leg = BIST TLREF index from 2019-07 (overnight rate before)
  6. subperiods        main backtest split into 2006-09..2017-12, 2018-01..2023-05, 2023-06..end
  7. random_timing     bootstrap: each asset's holding pattern is shifted to a random start
                       month (circularly), keeping how often and how long it is held but
                       destroying the timing. The share of random portfolios with a Sharpe
                       ratio at least as high as the actual one is a one-sided p-value.

Output: results/tables/robustness_real_try.csv, results/tables/robustness_random_timing.csv

Usage (from the project root):
    python src/analysis/robustness.py
    python src/analysis/robustness.py --sims 5000
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.currency import convert_returns  # noqa: E402
from src.analysis.metrics import stats  # noqa: E402
from src.backtesting.engine import backtest  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"

SUBPERIODS = [("2006-09", "2017-12", "2006-2017: before the currency crises"),
              ("2018-01", "2023-05", "2018-2023: crises and unorthodox policy"),
              ("2023-06", None, "2023-: tight policy")]


def load():
    main = pd.read_csv(PROCESSED / "turkey_monthly.csv", parse_dates=["date"], index_col="date")
    extra = pd.read_csv(PROCESSED / "turkey_monthly_extra.csv", parse_dates=["date"], index_col="date")
    cash = main.pop("CASH").fillna(0.0)
    return main, cash, extra


def run(prices, cash, extra, lookback=10, cost=0.0):
    """Backtest in TRY, returns converted to real TRY."""
    res = backtest(prices, cash, lookback, cost=cost)
    cpi, fx = extra["CPI"], extra["USDTRY"]
    return {
        "bh": convert_returns(res["port_bh"], "real_try", cpi, fx),
        "timed": convert_returns(res["port_timed"], "real_try", cpi, fx),
        "cash": convert_returns(res["cash"], "real_try", cpi, fx),
        "held": res["held"],
        "asset_rets": res["asset_bh"],
        "cash_try": res["cash"],
    }


def row(test, variant, out, start=None, end=None):
    bh, timed, cash = out["bh"].loc[start:end], out["timed"].loc[start:end], out["cash"].loc[start:end]
    s_bh, s_t = stats(bh, cash), stats(timed, cash)
    return {
        "test": test, "variant": variant,
        "period": f"{bh.index[0]:%Y-%m} to {bh.index[-1]:%Y-%m}",
        "B&H CAGR": s_bh["CAGR"], "Timed CAGR": s_t["CAGR"],
        "B&H Sharpe": s_bh["Sharpe"], "Timed Sharpe": s_t["Sharpe"],
        "B&H MaxDD": s_bh["Max Drawdown"], "Timed MaxDD": s_t["Max Drawdown"],
        "B&H Worst Year": s_bh["Worst Year"], "Timed Worst Year": s_t["Worst Year"],
    }


def random_timing(out, extra, sims, seed=7):
    """Circularly shift each asset's holding pattern by a random number of months."""
    held, rets, cash_try = out["held"], out["asset_rets"], out["cash_try"]
    cpi, fx = extra["CPI"], extra["USDTRY"]
    cash_real = out["cash"]
    actual = stats(out["timed"], cash_real)["Sharpe"]
    rng = np.random.default_rng(seed)
    n = len(held)
    h = held.to_numpy()
    sharpes = np.empty(sims)
    for k in range(sims):
        shifted = np.column_stack([np.roll(h[:, j], rng.integers(1, n)) for j in range(h.shape[1])])
        port = (shifted * rets.to_numpy() + (1 - shifted) * cash_try.to_numpy()[:, None]).mean(axis=1)
        port = convert_returns(pd.Series(port, index=held.index), "real_try", cpi, fx)
        sharpes[k] = stats(port, cash_real)["Sharpe"]
    return actual, sharpes


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness checks, real TRY")
    parser.add_argument("--sims", type=int, default=2000, help="random-timing simulations (default 2000)")
    args = parser.parse_args()

    prices, cash, extra = load()
    rows = []

    base = run(prices, cash, extra)
    rows.append(row("main", "10m SMA, no costs, 5 assets", base))

    for L in (6, 8, 12):
        rows.append(row("lookback", f"{L}m SMA", run(prices, cash, extra, lookback=L)))

    for c in (0.001, 0.0025, 0.005):
        rows.append(row("costs", f"{c:.2%} per switch", run(prices, cash, extra, cost=c)))

    for a in prices.columns:
        rows.append(row("leave_one_out", f"without {a}", run(prices.drop(columns=a), cash, extra)))

    for d in (0.01, 0.02, 0.03):
        p = prices.copy()
        growth = pd.Series(1 + d / 12, index=p.index)
        growth.iloc[0] = 1.0
        p["REIT"] = p["REIT"] * growth.cumprod()
        rows.append(row("reit_dividends", f"REIT + {d:.0%} dividend yield", run(p, cash, extra)))

    calib = TABLES / "bist100_dividend_yield.csv"
    if calib.exists():
        d = float(pd.read_csv(calib, index_col="year").loc["average", "dividend_yield"])
        p = prices.copy()
        growth = pd.Series(1 + d / 12, index=p.index)
        growth.iloc[0] = 1.0
        p["REIT"] = p["REIT"] * growth.cumprod()
        rows.append(row("reit_dividends", f"REIT + BIST 100 average dividend yield ({d:.2%})", run(p, cash, extra)))
    else:
        print("Note: run src/analysis/calibrate_dividend_yield.py to add the calibrated REIT dividend test.")

    tlref = extra["TLREF_INDEX"].pct_change(fill_method=None)
    cash_tl = cash.copy()
    cash_tl.loc[tlref.dropna().index] = tlref.dropna()
    rows.append(row("cash_tlref", "TLREF index from 2019-07", run(prices, cash_tl, extra)))

    for start, end, label in SUBPERIODS:
        rows.append(row("subperiods", label, base, start, end))

    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "robustness_real_try.csv", index=False)

    actual, sharpes = random_timing(base, extra, args.sims)
    p_value = (sharpes >= actual).mean()
    pd.DataFrame({"random_sharpe": sharpes}).to_csv(TABLES / "robustness_random_timing.csv", index=False)

    shown = table.copy()
    for c in shown.columns:
        if "CAGR" in c or "MaxDD" in c or "Worst" in c:
            shown[c] = shown[c].map(lambda v: f"{v:+.1%}")
        elif "Sharpe" in c:
            shown[c] = shown[c].map(lambda v: f"{v:.2f}")
    print(shown.drop(columns=["B&H Worst Year", "Timed Worst Year"]).to_string(index=False))
    print(f"\nRandom timing ({args.sims} simulations): actual Sharpe {actual:.2f}, "
          f"random median {np.median(sharpes):.2f}, 95th percentile {np.percentile(sharpes, 95):.2f}, "
          f"one-sided p-value {p_value:.3f}")
    print(f"\nSaved: {TABLES / 'robustness_real_try.csv'}")


if __name__ == "__main__":
    main()
