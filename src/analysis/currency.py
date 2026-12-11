"""Convert monthly returns and price levels between nominal TRY, real TRY and USD.

Converting each asset's return by the same monthly factor converts the whole equal-weight
portfolio exactly, because the weights (including the cash sleeve) sum to one.
"""

import pandas as pd

UNITS = ("nominal_try", "real_try", "usd")


def conversion_factor(unit: str, cpi: pd.Series, usd_try: pd.Series) -> pd.Series:
    """Monthly factor f(t) such that 1 + r_unit = (1 + r_try) * f(t)."""
    if unit == "nominal_try":
        return pd.Series(1.0, index=cpi.index)
    if unit == "real_try":
        return cpi.shift(1) / cpi                    # 1 / (1 + monthly inflation)
    if unit == "usd":
        return usd_try.shift(1) / usd_try            # TRY depreciation lowers USD returns
    raise ValueError(f"unknown unit {unit!r}; choose from {UNITS}")


def convert_returns(returns, unit: str, cpi: pd.Series, usd_try: pd.Series):
    """Convert TRY returns (Series or DataFrame) into `unit`."""
    f = conversion_factor(unit, cpi, usd_try).reindex(returns.index)
    if isinstance(returns, pd.DataFrame):
        return (1 + returns).mul(f, axis=0) - 1
    return (1 + returns) * f - 1


def convert_levels(levels: pd.DataFrame, unit: str, cpi: pd.Series, usd_try: pd.Series) -> pd.DataFrame:
    """Convert TRY price levels into `unit` (used for computing signals)."""
    if unit == "nominal_try":
        return levels
    if unit == "real_try":
        return levels.div(cpi.reindex(levels.index), axis=0)
    if unit == "usd":
        return levels.div(usd_try.reindex(levels.index), axis=0)
    raise ValueError(f"unknown unit {unit!r}; choose from {UNITS}")
