import numpy as np
import pandas as pd
import yfinance as yf

RISKY_TICKERS = ["SPY", "EFA", "IEF", "VNQ", "DBC"]
CASH_TICKER = "SHY"  # Proxy for short-term T-bills (covers back to 2006)
LOOKBACK = 10

# 1. Pull total-return (split & dividend adjusted) daily closes
raw = yf.download(
    RISKY_TICKERS + [CASH_TICKER],
    start="2006-02-01",
    end="2026-11-01",
    auto_adjust=True,
    progress=False,
)["Close"].dropna()

# 2. Month-end prices and simple monthly returns
monthly_prices = raw.resample("ME").last()
monthly_rets = monthly_prices.pct_change()

risky_p = monthly_prices[RISKY_TICKERS]
risky_r = monthly_rets[RISKY_TICKERS]
cash_r = monthly_rets[CASH_TICKER]

# 3. Signal at month-end t: 1 if P_t > SMA_10(P_t), else 0
sma = risky_p.rolling(LOOKBACK).mean()
signal = (risky_p > sma).astype(float)

# CRITICAL: Shift signal by 1 month so month t's signal earns month t+1's return
held_weights = signal.shift(1) * (1.0 / len(RISKY_TICKERS))
cash_weight = 1.0 - held_weights.sum(axis=1)

# 4. Align post-warmup sample (first valid month is index 10)
valid_idx = sma.dropna().index[1:]  # skip first SMA month since shift(1) is NaN there
gtaa_ret = (held_weights.loc[valid_idx] * risky_r.loc[valid_idx]).sum(axis=1) + (
    cash_weight.loc[valid_idx] * cash_r.loc[valid_idx]
)
bh_ret = risky_r.loc[valid_idx].mean(axis=1)
rf_ret = cash_r.loc[valid_idx]


def summarize(r: pd.Series, rf: pd.Series, name: str, sig: pd.DataFrame | None = None):
    n_months = len(r)
    years = n_months / 12.0
    equity = (1 + r).cumprod()
    cagr = equity.iloc[-1] ** (1 / years) - 1
    vol = r.std(ddof=1) * np.sqrt(12)
    excess = r - rf
    sharpe = (excess.mean() / excess.std(ddof=1)) * np.sqrt(12)
    downside_std = np.sqrt((np.minimum(excess, 0) ** 2).mean()) * np.sqrt(12)
    sortino = (excess.mean() * 12) / downside_std
    max_dd = (equity / equity.cummax() - 1).min()

    pct_invested = sig.loc[r.index].mean().mean() * 100 if sig is not None else 100.0
    # Total one-way regime switches per year across all 5 sleeves
    trades_yr = sig.loc[r.index].diff().abs().sum().sum() / years if sig is not None else 0.0

    return {
        "Strategy": name,
        "CAGR (%)": round(cagr * 100, 2),
        "Vol (%)": round(vol * 100, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "MaxDD (%)": round(max_dd * 100, 2),
        "% Invested": round(pct_invested, 1),
        "Switches/Yr": round(trades_yr, 1),
    }


summary = pd.DataFrame([
    summarize(bh_ret, rf_ret, "US 5-Asset Buy & Hold"),
    summarize(gtaa_ret, rf_ret, "US GTAA-5 (10M SMA)", signal.shift(1)),
])

print(f"Sample: {valid_idx[0].strftime('%Y-%m')} to {valid_idx[-1].strftime('%Y-%m')}")
print(summary.to_string(index=False))