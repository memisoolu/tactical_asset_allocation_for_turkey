"""Equal-weight backtest of a timing signal against buy-and-hold."""

import pandas as pd

from src.strategies.sma_timing import timing_signals


def backtest(
    prices: pd.DataFrame,
    cash: pd.Series,
    lookback: int = 10,
    signal_prices: pd.DataFrame | None = None,
    cost: float = 0.0,
) -> dict:
    """Timed and buy-and-hold returns per asset, plus equal-weight portfolios.

    prices         month-end levels used for returns (one column per asset)
    cash           monthly return of the cash leg, same index
    signal_prices  levels used for the signal; defaults to `prices`. Passing e.g. prices
                   deflated by CPI or converted to USD changes only WHEN assets are held,
                   not the currency the returns are measured in.
    cost           one-way transaction cost per switch (0.001 = 0.1%), charged to the
                   sleeve in the month a position is entered or exited. The cost of the
                   monthly equal-weight rebalancing is ignored for both strategies.

    The signal at the end of month t applies to the return of month t+1 (no look-ahead).
    Portfolios are rebalanced monthly to equal weights; a sleeve that is out of the market
    earns the cash return.
    """
    if signal_prices is None:
        signal_prices = prices
    rets = prices.pct_change(fill_method=None)
    sig = timing_signals(signal_prices[prices.columns], lookback)

    held = sig.shift(1)                                   # signal at end of t -> return of t+1
    timed = held * rets + (1 - held).mul(cash, axis=0)
    if cost:
        switches = held.diff().abs().fillna(0.0)          # 1 in a month the position changes
        timed = timed - cost * switches

    start = held.dropna().index[0]                        # month after the first valid signal
    rets, timed, held, cash_ = rets.loc[start:], timed.loc[start:], held.loc[start:], cash.loc[start:]

    return {
        "asset_bh": rets,
        "asset_timed": timed,
        "held": held,
        "cash": cash_,
        "port_bh": rets.mean(axis=1).rename("Buy & Hold (EW)"),
        "port_timed": timed.mean(axis=1).rename(f"Timing {lookback}m SMA (EW)"),
    }
