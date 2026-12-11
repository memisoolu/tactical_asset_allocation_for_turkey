"""
Faber (2007/2013) "A Quantitative Approach to Tactical Asset Allocation": replication
=====================================================================================

Step 1: reproduce Faber's 10-month simple moving average (SMA) timing model on US data.
The goal is to prove the backtest code is correct; the same code is then applied to
Turkish data (BIST 100, gram gold, Turkish government bonds, BIST GYO, global equities in TRY).

Rule (Faber):
    At each month-end: if price > 10-month SMA, HOLD the asset; otherwise move that slice to CASH.
    Portfolio: 5 assets, 20% each, rebalanced monthly.

Avoiding look-ahead bias:
    The signal at the end of month t is applied only to the return of month t+1.

Usage:
    pip install -r requirements.txt
    python src/backtesting/faber_replication.py                     # Yahoo Finance ETF data (2007 to today)
    python src/backtesting/faber_replication.py --lookback 12       # different SMA length
    python src/backtesting/faber_replication.py --csv prices.csv    # your own monthly data (e.g. Faber's indices)

CSV format (--csv): first column is the date, the other columns are monthly TOTAL RETURN
index levels; if a column named "CASH" exists it is used as the monthly cash return (0.004 = 0.4%).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# ETF proxies for Faber's 5 asset classes (common ETF history starts around 2007)
#   US stocks      -> SPY  (S&P 500)
#   Foreign stocks -> EFA  (MSCI EAFE)
#   US bonds       -> IEF  (7-10 year Treasuries; Faber uses the 10-year government bond)
#   Commodities    -> GSG  (S&P GSCI)
#   Real estate    -> VNQ  (US REITs)
#   Cash           -> ^IRX (13-week T-bill yield, annual %)
DEFAULT_TICKERS = {
    "US_Stocks": "SPY",
    "Foreign_Stocks": "EFA",
    "US_Bonds": "IEF",
    "Commodities": "GSG",
    "REITs": "VNQ",
}
CASH_TICKER = "^IRX"

# Project paths: outputs are written under results/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.metrics import summary_table  # noqa: E402
from src.backtesting.engine import backtest  # noqa: E402
from src.visualization.equity import plot_equity_drawdown  # noqa: E402
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
BACKTESTS_DIR = PROJECT_ROOT / "results" / "backtests"


# ---------------------------------------------------------------- data
def load_yahoo(tickers: dict, start: str = "2005-01-01") -> tuple[pd.DataFrame, pd.Series]:
    """Download adjusted daily closes and convert them to month-end prices."""
    import yfinance as yf

    symbols = list(tickers.values()) + [CASH_TICKER]
    raw = yf.download(symbols, start=start, auto_adjust=True, progress=False)["Close"]
    if raw.empty:
        sys.exit("Download failed. Check your internet connection and yfinance version.")

    monthly = raw.resample("ME").last()
    prices = monthly[list(tickers.values())].rename(columns={v: k for k, v in tickers.items()})

    # ^IRX annual % yield -> monthly return. Interest earned in month t = rate at end of t-1 / 12
    cash = (monthly[CASH_TICKER] / 100 / 12).shift(1).rename("CASH")

    prices = prices.dropna()  # common period where all assets have data
    return prices, cash.reindex(prices.index).fillna(0.0)


def load_csv(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    df = df.resample("ME").last()
    if "CASH" in df.columns:
        cash = df.pop("CASH").fillna(0.0)
    else:
        print("Warning: no CASH column, cash return is assumed to be 0.")
        cash = pd.Series(0.0, index=df.index, name="CASH")
    return df.dropna(), cash.reindex(df.dropna().index).fillna(0.0)


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description="Faber TAA replication")
    p.add_argument("--csv", help="Your own monthly price file (default: Yahoo Finance)")
    p.add_argument("--lookback", type=int, default=10, help="SMA length in months (default 10)")
    p.add_argument("--start", default="2005-01-01", help="Start date for Yahoo data")
    args = p.parse_args()

    prices, cash = load_csv(args.csv) if args.csv else load_yahoo(DEFAULT_TICKERS, args.start)
    res = backtest(prices, cash, args.lookback)

    idx = res["port_bh"].index
    print(f"\nPeriod: {idx[0]:%Y-%m} to {idx[-1]:%Y-%m}  ({len(idx)} months), SMA = {args.lookback} months\n")

    table = summary_table(res)
    pct_cols = ["CAGR", "Volatility", "Max Drawdown", "Best Year", "Worst Year", "% Months Invested"]
    shown = table.copy()
    for c in pct_cols:
        shown[c] = shown[c].map(lambda x: f"{x:.2%}" if pd.notna(x) else "")
    for c in ["Sharpe", "Sortino", "Trades / Year"]:
        shown[c] = shown[c].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    print(shown.to_string())

    for d in (TABLES_DIR, FIGURES_DIR, BACKTESTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    tag = f"{'csv' if args.csv else 'us'}_{args.lookback}m"
    table.to_csv(TABLES_DIR / f"faber_results_{tag}.csv")
    pd.concat([res["port_bh"], res["port_timed"]], axis=1).to_csv(BACKTESTS_DIR / f"faber_monthly_returns_{tag}.csv")
    res["held"].to_csv(BACKTESTS_DIR / f"faber_signals_{tag}.csv")
    print(f"\nResults saved to results/tables and results/backtests ({tag})")
    plot_equity_drawdown(res, FIGURES_DIR / f"faber_equity_drawdown_{tag}.png",
                         "Faber timing model vs. buy & hold, equal-weight 5 asset classes")


if __name__ == "__main__":
    main()
