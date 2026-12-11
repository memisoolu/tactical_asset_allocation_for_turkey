"""
Faber timing model on Turkish assets, in three currency units.

Two separate choices are tested:
  - signal unit (RQ3): the 10-month SMA signal is computed on prices in nominal TRY,
    real TRY (deflated by CPI) or USD. This changes WHEN assets are held.
  - reporting unit: every result is reported in nominal TRY, real TRY and USD.
    This changes only how returns are measured, not the decisions.

Main specification (Faber's original rule): signal on nominal TRY prices.
The paper's headline results are in real TRY.

Input : data/processed/turkey_monthly.csv, data/processed/turkey_monthly_extra.csv
Output: results/tables/turkey_portfolio_<L>m.csv        portfolios, all signal x reporting units
        results/tables/turkey_assets_<unit>_<L>m.csv     per-asset results, main signal
        results/backtests/turkey_monthly_returns_<L>m.csv
        results/figures/turkey_real_try_<L>m.png

Usage (from the project root):
    python src/backtesting/run_turkey.py
    python src/backtesting/run_turkey.py --lookback 12
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.currency import UNITS, convert_levels, convert_returns  # noqa: E402
from src.analysis.metrics import format_table, stats, summary_table  # noqa: E402
from src.backtesting.engine import backtest  # noqa: E402
from src.visualization.equity import plot_equity_drawdown  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"
FIGURES = PROJECT_ROOT / "results" / "figures"
BACKTESTS = PROJECT_ROOT / "results" / "backtests"

MAIN_SIGNAL = "nominal_try"
UNIT_LABELS = {"nominal_try": "nominal TRY", "real_try": "real TRY", "usd": "USD"}


def load() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    main = pd.read_csv(PROCESSED / "turkey_monthly.csv", parse_dates=["date"], index_col="date")
    extra = pd.read_csv(PROCESSED / "turkey_monthly_extra.csv", parse_dates=["date"], index_col="date")
    cash = main.pop("CASH").fillna(0.0)
    return main, cash, extra["CPI"], extra["USDTRY"]


def convert_result(res: dict, unit: str, cpi: pd.Series, usd_try: pd.Series) -> dict:
    """Same backtest, returns measured in another unit. Holding decisions are unchanged."""
    out = dict(res)
    for key in ("asset_bh", "asset_timed", "cash", "port_bh", "port_timed"):
        out[key] = convert_returns(res[key], unit, cpi, usd_try)
    out["port_bh"] = out["port_bh"].rename(res["port_bh"].name)
    out["port_timed"] = out["port_timed"].rename(res["port_timed"].name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Faber timing on Turkish assets in three currency units")
    parser.add_argument("--lookback", type=int, default=10, help="SMA length in months (default 10)")
    args = parser.parse_args()
    L = args.lookback
    for d in (TABLES, FIGURES, BACKTESTS):
        d.mkdir(parents=True, exist_ok=True)

    prices, cash, cpi, usd_try = load()

    rows, monthly = [], {}
    results = {}
    for signal_unit in UNITS:
        signal_prices = convert_levels(prices, signal_unit, cpi, usd_try)
        res_try = backtest(prices, cash, L, signal_prices=signal_prices)
        for report_unit in UNITS:
            res = convert_result(res_try, report_unit, cpi, usd_try)
            results[(signal_unit, report_unit)] = res
            for strategy, key in (("Buy & Hold (EW)", "port_bh"), (f"Timing {L}m SMA (EW)", "port_timed")):
                if key == "port_bh" and signal_unit != MAIN_SIGNAL:
                    continue  # buy-and-hold does not depend on the signal
                s = stats(res[key], res["cash"])
                s["% Months Invested"] = res["held"].mean().mean() if key == "port_timed" else 1.0
                rows.append({"report_unit": report_unit, "signal_unit": signal_unit if key == "port_timed" else "-",
                             "strategy": strategy, **s})
                monthly[f"{strategy} | signal {signal_unit} | {report_unit}"] = res[key]

    portfolio = pd.DataFrame(rows).set_index(["report_unit", "strategy", "signal_unit"]).sort_index()
    portfolio.to_csv(TABLES / f"turkey_portfolio_{L}m.csv")
    pd.DataFrame(monthly).to_csv(BACKTESTS / f"turkey_monthly_returns_{L}m.csv", index_label="date")

    for unit in UNITS:
        summary_table(results[(MAIN_SIGNAL, unit)]).to_csv(TABLES / f"turkey_assets_{unit}_{L}m.csv")

    # ------------------------------------------------------------ report
    start, end = results[(MAIN_SIGNAL, "real_try")]["port_bh"].index[[0, -1]]
    print(f"Period: {start:%Y-%m} to {end:%Y-%m} ({len(results[(MAIN_SIGNAL, 'real_try')]['port_bh'])} months), "
          f"SMA = {L} months\n")

    for unit in UNITS:
        print(f"=== Portfolios, returns in {UNIT_LABELS[unit]} ===")
        print(format_table(portfolio.loc[unit][["CAGR", "Volatility", "Sharpe", "Max Drawdown", "Worst Year",
                                                "% Months Invested"]]).to_string())
        print()

    print(f"=== Assets, returns in real TRY, signal on {UNIT_LABELS[MAIN_SIGNAL]} prices ===")
    assets = summary_table(results[(MAIN_SIGNAL, "real_try")])
    print(format_table(assets.iloc[2:][["CAGR", "Volatility", "Sharpe", "Max Drawdown", "% Months Invested",
                                        "Trades / Year"]]).to_string())

    plot_equity_drawdown(
        results[(MAIN_SIGNAL, "real_try")], FIGURES / f"turkey_real_try_{L}m.png",
        title="Faber timing vs. buy & hold, Turkey, equal-weight 5 assets (real TRY)",
        ylabel="Growth of 1 TRY of purchasing power (log)",
    )
    print(f"\nTables saved to {TABLES}")


if __name__ == "__main__":
    main()
