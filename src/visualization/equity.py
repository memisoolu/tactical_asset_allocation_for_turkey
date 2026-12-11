"""Charts shared by the backtest scripts."""

from pathlib import Path


def plot_equity_drawdown(res: dict, path: Path, title: str, ylabel: str = "Growth of 1 unit invested (log)") -> None:
    """Growth of 1 unit and drawdowns for the buy-and-hold and timed portfolios."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for r, color in [(res["port_bh"], "#9a9a9a"), (res["port_timed"], "#1f5fbf")]:
        w = (1 + r).cumprod()
        ax1.plot(w.index, w, label=r.name, color=color, lw=1.8)
        ax2.plot(w.index, w / w.cummax() - 1, color=color, lw=1.4)
    ax1.set_yscale("log")
    # ticks at 1, 1.5, 2, 3, 5, 7 x powers of ten, so narrow ranges still get labels
    ax1.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1.0, 1.5, 2.0, 3.0, 5.0, 7.0)))
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_ylabel(ylabel)
    ax1.set_title(title)
    ax1.legend(frameon=False)
    ax2.set_ylabel("Drawdown")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Figure saved: {path}")
