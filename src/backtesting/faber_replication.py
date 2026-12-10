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

import numpy as np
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


# ---------------------------------------------------------------- strategy
def timing_signals(prices: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    """1 = month-end price above its SMA (hold), 0 = below (move to cash).
    Months before the SMA is complete stay NaN."""
    sma = prices.rolling(lookback).mean()
    sig = (prices > sma).astype(float)
    return sig.where(sma.notna())


def backtest(prices: pd.DataFrame, cash: pd.Series, lookback: int = 10) -> dict:
    """Timed and buy-and-hold returns per asset, plus equal-weight portfolios."""
    rets = prices.pct_change()
    sig = timing_signals(prices, lookback)

    # the signal at the end of t applies to the return of t+1  ->  shift(1)
    held = sig.shift(1)
    timed = held * rets + (1 - held).mul(cash, axis=0)

    # Common start: the month after the first valid signal
    start = held.dropna().index[0]
    rets, timed, held, cash_ = rets.loc[start:], timed.loc[start:], held.loc[start:], cash.loc[start:]

    out = {
        "asset_bh": rets,
        "asset_timed": timed,
        "held": held,
        "cash": cash_,
        # Monthly-rebalanced equal weight = average of the asset returns
        "port_bh": rets.mean(axis=1).rename("Buy & Hold (EW)"),
        "port_timed": timed.mean(axis=1).rename(f"Timing {lookback}m SMA (EW)"),
    }
    return out


# ---------------------------------------------------------------- metrics
def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def stats(r: pd.Series, cash: pd.Series) -> dict:
    r = r.dropna()
    n_years = len(r) / 12
    cagr = (1 + r).prod() ** (1 / n_years) - 1
    vol = r.std() * np.sqrt(12)
    excess = r - cash.reindex(r.index)
    sharpe = excess.mean() / excess.std() * np.sqrt(12) if excess.std() > 0 else np.nan
    # Downside deviation over all months, positive excess returns counted as 0 (standard definition)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(12)
    sortino = excess.mean() * 12 / downside if downside > 0 else np.nan
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_drawdown(r),
        "Best Year": (1 + r).groupby(r.index.year).prod().max() - 1,
        "Worst Year": (1 + r).groupby(r.index.year).prod().min() - 1,
    }


def summary_table(res: dict) -> pd.DataFrame:
    cash = res["cash"]
    rows = {}
    rows[res["port_bh"].name] = stats(res["port_bh"], cash)
    rows[res["port_timed"].name] = stats(res["port_timed"], cash)
    for a in res["asset_bh"].columns:
        rows[f"{a} B&H"] = stats(res["asset_bh"][a], cash)
        s = stats(res["asset_timed"][a], cash)
        held = res["held"][a]
        s["% Months Invested"] = held.mean()
        s["Trades / Year"] = held.diff().abs().sum() / (len(held) / 12)
        rows[f"{a} Timed"] = s
    return pd.DataFrame(rows).T


def plot(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for r, color in [(res["port_bh"], "#9a9a9a"), (res["port_timed"], "#1f5fbf")]:
        w = (1 + r).cumprod()
        ax1.plot(w.index, w, label=r.name, color=color, lw=1.8)
        ax2.plot(w.index, w / w.cummax() - 1, color=color, lw=1.4)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylabel("Growth of 1 unit invested (log)")
    ax1.set_title("Faber timing model vs. buy & hold, equal-weight 5 asset classes")
    ax1.legend(frameon=False)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Figure saved: {path}")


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
    plot(res, FIGURES_DIR / f"faber_equity_drawdown_{tag}.png")


if __name__ == "__main__":
    main()
