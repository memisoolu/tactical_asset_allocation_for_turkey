"""Faber's moving-average timing signal."""

import pandas as pd


def timing_signals(prices: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    """1 = month-end price above its simple moving average (hold), 0 = below (move to cash).

    Months before the moving average is complete stay NaN.
    """
    sma = prices.rolling(lookback).mean()
    sig = (prices > sma).astype(float)
    return sig.where(sma.notna())
