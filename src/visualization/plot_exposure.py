"""
When was each asset held, and what did it earn in and out of the market?

Main specification: signal on nominal TRY prices, returns in real TRY.

Outputs
  results/figures/turkey_exposure_<L>m.png
      A  timeline per asset: months held (blue) vs. months in cash (grey)
      B  share of the portfolio in cash each month
      C  annualised real return of each asset in the months it was held vs. the months
         it was out (what the timing rule avoided), next to what cash earned instead
  results/tables/turkey_exposure_<L>m.csv

Usage (from the project root):
    python src/visualization/plot_exposure.py
    python src/visualization/plot_exposure.py --lookback 12
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.currency import convert_returns  # noqa: E402
from src.backtesting.engine import backtest  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"
FIGURES = PROJECT_ROOT / "results" / "figures"

LABELS = {"BIST100": "BIST 100", "SP500_TRY": "S&P 500 (TRY)", "GOV_BOND_2Y": "Gov. bond 2Y",
          "GOLD": "Gold", "REIT": "REIT (GYO)"}
HELD = "#257de0"        # categorical slot 1 (blue)
OUT = "#f47230"         # categorical slot 2 (orange)
CASH_GREY = "#d9d9d9"
INK, INK_2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def annualised(r: pd.Series) -> float:
    r = r.dropna()
    return (1 + r).prod() ** (12 / len(r)) - 1 if len(r) else np.nan


def exposure_table(res: dict) -> pd.DataFrame:
    rows = {}
    for a in res["asset_bh"].columns:
        held = res["held"][a] == 1
        r, c = res["asset_bh"][a], res["cash"]
        rows[a] = {
            "Months held": int(held.sum()),
            "Months out": int((~held).sum()),
            "% held": held.mean(),
            "Switches": int(res["held"][a].diff().abs().sum()),
            "Ann. return while held": annualised(r[held]),
            "Ann. return while out (avoided)": annualised(r[~held]),
            "Ann. cash return while out": annualised(c[~held]),
            "Cumulative return while held": (1 + r[held]).prod() - 1,
            "Cumulative return while out": (1 + r[~held]).prod() - 1,
        }
    return pd.DataFrame(rows).T


def runs(mask: pd.Series):
    """(start, end) date pairs of consecutive True months."""
    m = mask.astype(int).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    for s, e in zip(edges[::2], edges[1::2]):
        yield mask.index[s], mask.index[e - 1]


def plot(res: dict, table: pd.DataFrame, path: Path, lookback: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK,
                         "xtick.color": INK_2, "ytick.color": INK_2})
    assets = list(res["asset_bh"].columns)
    held = res["held"]
    month = pd.Timedelta(days=30.4)
    first_year = held.index[0].year + (held.index[0].year % 2)
    year_ticks = pd.to_datetime([f"{y}-01-01" for y in range(first_year, held.index[-1].year + 1, 2)])

    fig = plt.figure(figsize=(11, 9.5))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.0, 2.0], hspace=0.55)

    # --- A: timeline -------------------------------------------------------
    ax = fig.add_subplot(gs[0])
    for i, a in enumerate(assets):
        y = len(assets) - 1 - i
        ax.barh(y, held.index[-1] - held.index[0] + month, left=held.index[0] - month,
                height=0.62, color=CASH_GREY, edgecolor="none")
        for s, e in runs(held[a] == 1):
            ax.barh(y, e - s + month, left=s - month, height=0.62, color=HELD, edgecolor="none")
        ax.text(held.index[-1] + 4 * month, y, f"{table.loc[a, '% held']:.0%} held",
                va="center", ha="left", color=INK_2, fontsize=9)
    ax.set_yticks(range(len(assets)), [LABELS.get(a, a) for a in reversed(assets)], color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks(year_ticks, [str(d.year) for d in year_ticks])
    ax.set_xlim(held.index[0] - month, held.index[-1] + 20 * month)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("A. When each asset was held (blue) or parked in cash (grey)", loc="left",
                 color=INK, fontsize=11, fontweight="bold")

    # --- B: cash share -----------------------------------------------------
    ax = fig.add_subplot(gs[1])
    cash_share = 1 - held.mean(axis=1)
    ax.fill_between(cash_share.index, cash_share, step="mid", color=CASH_GREY, linewidth=0)
    ax.step(cash_share.index, cash_share, where="mid", color=INK_2, linewidth=1.2)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.set_xticks(year_ticks, [str(d.year) for d in year_ticks])
    ax.set_xlim(held.index[0] - month, held.index[-1] + 20 * month)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"B. Share of the portfolio in cash (average {cash_share.mean():.0%})", loc="left",
                 color=INK, fontsize=11, fontweight="bold")

    # --- C: returns in vs out ---------------------------------------------
    ax = fig.add_subplot(gs[2])
    x = np.arange(len(assets))
    w = 0.36
    in_r = table["Ann. return while held"].astype(float).to_numpy()
    out_r = table["Ann. return while out (avoided)"].astype(float).to_numpy()
    b1 = ax.bar(x - w / 2 - 0.01, in_r, w, color=HELD, label="Asset return in months held")
    b2 = ax.bar(x + w / 2 + 0.01, out_r, w, color=OUT, label="Asset return in months out (avoided)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + (0.012 if v >= 0 else -0.012), f"{v:+.0%}",
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=INK)
    cash_out = table["Ann. cash return while out"].astype(float).to_numpy()
    ax.scatter(x + w / 2 + 0.01, cash_out, marker="_", s=260, color=INK, linewidths=2, zorder=3,
               label="Cash return in the same months")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, [LABELS.get(a, a) for a in assets], color=INK)
    ax.tick_params(axis="x", length=0)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    lo = min(np.nanmin(out_r), np.nanmin(in_r), 0)
    hi = max(np.nanmax(out_r), np.nanmax(in_r))
    ax.set_ylim(lo * 1.25 - 0.05, hi * 1.2 + 0.05)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("C. Annualised real return of each asset when held vs. when out", loc="left",
                 color=INK, fontsize=11, fontweight="bold")

    start, end = held.index[0], held.index[-1]
    fig.suptitle(f"Faber {lookback}-month SMA timing on Turkish assets, {start:%b %Y} - {end:%b %Y} "
                 f"(signal on nominal TRY prices, returns in real TRY)", x=0.06, ha="left",
                 color=INK, fontsize=11.5)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure saved: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot when each asset was held")
    parser.add_argument("--lookback", type=int, default=10)
    args = parser.parse_args()

    main_df = pd.read_csv(PROCESSED / "turkey_monthly.csv", parse_dates=["date"], index_col="date")
    extra = pd.read_csv(PROCESSED / "turkey_monthly_extra.csv", parse_dates=["date"], index_col="date")
    cash = main_df.pop("CASH").fillna(0.0)

    res = backtest(main_df, cash, args.lookback)
    for key in ("asset_bh", "cash"):
        res[key] = convert_returns(res[key], "real_try", extra["CPI"], extra["USDTRY"])

    table = exposure_table(res)
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"turkey_exposure_{args.lookback}m.csv")

    shown = table.copy()
    for c in shown.columns:
        if c.startswith(("Ann.", "Cumulative", "%")):
            shown[c] = shown[c].map(lambda v: f"{v:+.1%}" if c != "% held" else f"{v:.0%}")
    print(shown.to_string())
    plot(res, table, FIGURES / f"turkey_exposure_{args.lookback}m.png", args.lookback)


if __name__ == "__main__":
    main()
