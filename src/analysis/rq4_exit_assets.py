"""
RQ4: where should money go when the signal says sell?

The signals (10-month SMA on nominal TRY prices) and the asset returns are those of the
main specification; only the exit asset changes:
  ppf            money market fund proxy (overnight rate index)  - main specification
  deposit_try    1-month TRY deposit, rolled monthly
  deposit_usd    1-month USD deposit, rolled monthly, valued in TRY
  gold           gold; the gold sleeve itself exits to the PPF proxy (it cannot park in itself)
  gold_if_up     gold when gold's own signal is "hold", otherwise the PPF proxy

All variants are compared on the period where every exit series exists (deposits start
2007-10). Results are reported in real TRY and USD; Sharpe ratios use the PPF proxy as the
risk-free rate in every variant, so they are comparable.

Output: results/tables/rq4_exit_assets.csv, results/figures/rq4_exit_assets_real_try.png

Usage (from the project root):
    python src/analysis/rq4_exit_assets.py
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.currency import convert_returns  # noqa: E402
from src.analysis.metrics import stats  # noqa: E402
from src.backtesting.engine import backtest  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
TABLES = PROJECT_ROOT / "results" / "tables"
FIGURES = PROJECT_ROOT / "results" / "figures"

SUBPERIODS = [("2007-11", "2017-12", "2007-2017"), ("2018-01", "2023-05", "2018-2023/05"),
              ("2023-06", None, "2023/06-")]
LABELS = {"buy_and_hold": "Buy & hold", "ppf": "Exit to PPF proxy (main)", "deposit_try": "Exit to TRY deposit",
          "deposit_usd": "Exit to USD deposit", "gold": "Exit to gold", "gold_if_up": "Exit to gold if gold trend up"}
COLORS = {"buy_and_hold": "#8c8c8c", "ppf": "#257de0", "deposit_try": "#00b894", "deposit_usd": "#f47230",
          "gold": "#f2a600", "gold_if_up": "#6a4ce2"}


def main() -> None:
    prices = pd.read_csv(PROCESSED / "turkey_monthly.csv", parse_dates=["date"], index_col="date")
    extra = pd.read_csv(PROCESSED / "turkey_monthly_extra.csv", parse_dates=["date"], index_col="date")
    ppf = prices.pop("CASH").fillna(0.0)
    cpi, fx = extra["CPI"], extra["USDTRY"]

    res = backtest(prices, ppf, 10)
    held, rets = res["held"], res["asset_bh"]
    idx = held.index

    gold_r = prices["GOLD"].pct_change(fill_method=None).reindex(idx)
    exit_returns = {
        "ppf": pd.DataFrame({a: ppf.reindex(idx) for a in held.columns}),
        "deposit_try": pd.DataFrame({a: extra["DEP_TRY_INDEX"].pct_change(fill_method=None).reindex(idx)
                                     for a in held.columns}),
        "deposit_usd": pd.DataFrame({a: extra["DEP_USD_INDEX_TRY"].pct_change(fill_method=None).reindex(idx)
                                     for a in held.columns}),
        "gold": pd.DataFrame({a: (ppf if a == "GOLD" else gold_r).reindex(idx) for a in held.columns}),
    }
    gold_up = held["GOLD"] == 1
    exit_returns["gold_if_up"] = pd.DataFrame({a: ppf.reindex(idx) if a == "GOLD"
                                               else gold_r.where(gold_up, ppf.reindex(idx))
                                               for a in held.columns})

    portfolios = {"buy_and_hold": rets.mean(axis=1)}
    for name, ex in exit_returns.items():
        portfolios[name] = (held * rets + (1 - held) * ex).mean(axis=1)
    port = pd.DataFrame(portfolios)

    start = max(exit_returns["deposit_try"].iloc[:, 0].first_valid_index(),
                exit_returns["deposit_usd"].iloc[:, 0].first_valid_index())
    port = port.loc[start:]
    rf = ppf.loc[start:]

    rows = []
    for unit in ("real_try", "usd"):
        p = convert_returns(port, unit, cpi, fx)
        r = convert_returns(rf, unit, cpi, fx)
        for name in port.columns:
            s = stats(p[name], r)
            row = {"unit": unit, "strategy": name, "CAGR": s["CAGR"], "Volatility": s["Volatility"],
                   "Sharpe": s["Sharpe"], "Max Drawdown": s["Max Drawdown"], "Worst Year": s["Worst Year"]}
            for a, b, label in SUBPERIODS:
                sub = p[name].loc[a:b]
                row[f"CAGR {label}"] = (1 + sub).prod() ** (12 / len(sub)) - 1
            rows.append(row)
        if unit == "real_try":
            real = p
    table = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "rq4_exit_assets.csv", index=False)

    print(f"Period: {port.index[0]:%Y-%m} to {port.index[-1]:%Y-%m} ({len(port)} months)\n")
    for unit in ("real_try", "usd"):
        t = table[table.unit == unit].drop(columns="unit").set_index("strategy")
        shown = t.copy()
        for c in shown.columns:
            shown[c] = shown[c].map(lambda v: f"{v:.2f}" if c == "Sharpe" else f"{v:+.1%}")
        print(f"=== Returns in {'real TRY' if unit == 'real_try' else 'USD'} ===")
        print(shown.rename(index=LABELS).to_string())
        print()

    plot(real, FIGURES / "rq4_exit_assets_real_try.png")


def plot(real: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ends = []
    for name in real.columns:
        w = (1 + real[name]).cumprod()
        main = name == "ppf"
        ax.plot(w.index, w, color=COLORS[name], lw=2.2 if main else 1.6,
                ls="--" if name == "buy_and_hold" else "-", label=LABELS[name], zorder=3 if main else 2)
        ends.append((w.iloc[-1], name))
    # direct labels at the right edge, nudged apart so they do not overlap
    ends.sort()
    placed = []
    for v, name in ends:
        y = v
        if placed and y / placed[-1] < 1.06:
            y = placed[-1] * 1.06
        placed.append(y)
        ax.text(real.index[-1] + pd.Timedelta(days=60), y, f"{LABELS[name]}  {v:.2f}", va="center",
                fontsize=8.5, color="#1f1f1f")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_ylabel("Growth of 1 TRY of purchasing power (log)")
    ax.set_xlim(real.index[0], real.index[-1] + pd.Timedelta(days=1600))
    years = pd.to_datetime([f"{y}-01-01" for y in range(real.index[0].year + 1, real.index[-1].year + 1, 2)])
    ax.set_xticks(years, [str(d.year) for d in years])
    import matplotlib.dates as mdates
    ax.spines["bottom"].set_bounds(mdates.date2num(real.index[0]), mdates.date2num(real.index[-1]))
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title(f"RQ4: exit asset choice, Faber 10-month SMA, real TRY, "
                 f"{real.index[0]:%b %Y} - {real.index[-1]:%b %Y}", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Figure saved: {path}")


if __name__ == "__main__":
    main()
