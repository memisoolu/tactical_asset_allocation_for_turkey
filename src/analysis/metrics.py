"""Performance metrics for monthly return series."""

import numpy as np
import pandas as pd


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def stats(r: pd.Series, cash: pd.Series) -> dict:
    """Annualised statistics of monthly returns `r`; `cash` is the risk-free leg in the same currency."""
    r = r.dropna()
    n_years = len(r) / 12
    cagr = (1 + r).prod() ** (1 / n_years) - 1
    vol = r.std() * np.sqrt(12)
    excess = r - cash.reindex(r.index)
    sharpe = excess.mean() / excess.std() * np.sqrt(12) if excess.std() > 0 else np.nan
    # Downside deviation over all months, positive excess returns counted as 0 (standard definition)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(12)
    sortino = excess.mean() * 12 / downside if downside > 0 else np.nan
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_drawdown(r),
        "Best Year": yearly.max(),
        "Worst Year": yearly.min(),
    }


def summary_table(res: dict) -> pd.DataFrame:
    """Statistics for both portfolios and for every asset, buy-and-hold and timed."""
    cash = res["cash"]
    rows = {
        res["port_bh"].name: stats(res["port_bh"], cash),
        res["port_timed"].name: stats(res["port_timed"], cash),
    }
    for a in res["asset_bh"].columns:
        rows[f"{a} B&H"] = stats(res["asset_bh"][a], cash)
        s = stats(res["asset_timed"][a], cash)
        held = res["held"][a]
        s["% Months Invested"] = held.mean()
        s["Trades / Year"] = held.diff().abs().sum() / (len(held) / 12)
        rows[f"{a} Timed"] = s
    return pd.DataFrame(rows).T


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """Percentages and ratios formatted for printing."""
    shown = table.copy()
    pct = ["CAGR", "Volatility", "Max Drawdown", "Best Year", "Worst Year", "% Months Invested"]
    for c in shown.columns:
        fmt = "{:.2%}" if c in pct else "{:.2f}"
        shown[c] = shown[c].map(lambda x: fmt.format(x) if pd.notna(x) else "")
    return shown
