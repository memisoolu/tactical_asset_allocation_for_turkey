# CLAUDE.md: project context

Research paper for a student investment society (EIS). Applies Faber's 10-month SMA tactical asset allocation model to Turkey, a high-inflation emerging market.

## Language

- Everything in the project is in English: code, variable names, comments, docstrings, printed messages, file names, README, notes and the paper itself. Turkish appears only where it is part of the data (e.g. the EVDS column name `Tarih`, official series or index names); comment it when it shows up in code.
- Chat with the user: the user writes in Turkish; answer in Turkish but keep finance terms in English (buy-and-hold, drawdown, Sharpe ratio, CAGR, look-ahead bias, etc.).

## Research question

Does a 10-month moving-average timing rule improve real, risk-adjusted returns for a Turkish investor compared with buy-and-hold?

- RQ1: Does timing cut drawdowns asset by asset?
- RQ2: Does an equal-weight timed portfolio beat equal-weight buy-and-hold in real TRY?
- RQ3: Does the signal currency matter (nominal TRY vs real TRY vs USD prices)?
- RQ4: Where should money go on an exit signal? Options: money market fund (PPF) proxy, 1-month TRY deposits (`TP.TRY.MT01`), 1-month USD deposits (`TP.USD.MT01`, replaces Eurobonds: no Eurobond index was obtainable), gold.
- RQ5: Do the benefits differ across regimes (crises vs tight-policy periods)?

## Asset universe (decided)

| Faber (US) | This paper (Turkey, TRY) | Status |
|---|---|---|
| US stocks (S&P 500) | BIST 100 Return Index (XU100_CFNNTLTL), EVDS `TP.MK.G.BILESIK` | downloaded |
| Foreign stocks (MSCI EAFE) | S&P 500 (SPY, dividend-adjusted, Yahoo Finance) x USD/TRY | downloaded |
| US 10y Treasury | Turkish government bonds: constant-maturity 2-year par bond, repriced monthly from the investing.com 2-year benchmark yield (`src/preprocessing/build_bond_returns.py`). BIST-KYD indices were not obtainable. | yield data to download |
| Commodities (GSCI) | Gram gold in TRY: EVDS `TP.MK.T.KAP.Y` (to 2018-06) spliced with `TP.ALTINPIYASA.KAP02` (from 2018-07), TRY/kg / 1000 | partly downloaded |
| REITs (NAREIT) | BIST REIT index XGMYO, price index from investing.com (dividends handled by a sensitivity test) | downloaded |
| Cash (90-day T-bill) | Money market fund (PPF) proxy: CBRT interbank overnight rate (`TP.PY.P06.ON`) accrued daily into an index; checked against the BIST TLREF index from 2019 | downloaded |

Not assets, used for conversion only: TUIK CPI (`TP.TUKFIY2025.GENEL`, downloaded) for real TRY; USD/TRY for USD results and for converting global equities.

USD/TRY was deliberately dropped as an asset: holding dollars is a hedge, not an investment.

## Methodology rules (do not break)

- Use total return indices wherever they exist. Price indices understate buy-and-hold and bias results toward timing.
- Signal at month-end t: hold if price > 10-month SMA. The signal applies only to month t+1's return (`shift(1)`). No look-ahead bias.
- Monthly data = last available value of the month (`resample("ME").last()`), never the monthly average.
- Equal weight (20% each), monthly rebalancing.
- Report every result in nominal TRY, real TRY and USD.
- Robustness: lookbacks 6 to 12 months, rebalancing day, transaction costs, bootstrap (Marmi et al. 2013), leave-one-asset-out.

## Data pipeline

1. `config/series.yaml` lists every series (EVDS code or Yahoo ticker, role, output file). `src/data_collection/download_data.py` downloads them into `data/raw/` and never overwrites existing files unless `--refresh` is given. Never edit files in `data/raw/`.
   - `src/data_collection/find_evds_series.py` searches the EVDS catalogue and writes candidate codes to `config/evds_candidates.csv`.
   - EVDS is not reachable from Claude's sandboxes; the user runs EVDS scripts locally.
2. `src/preprocessing/` converts each series to month-end into `data/interim/`.
3. Merge into `data/processed/turkey_monthly.csv`. Columns: one per asset (price/index level), plus `CASH` as a monthly return.
4. `src/backtesting/run_turkey.py` runs the Turkish backtest: signal computed in nominal TRY (main spec), real TRY or USD (RQ3); every result reported in nominal TRY, real TRY and USD. Headline results are in real TRY.
5. `src/analysis/robustness.py` runs the robustness checks in real TRY (lookback, costs, leave-one-out, REIT dividend yield, TLREF cash, sub-periods, random-timing bootstrap) -> `results/tables/robustness_real_try.csv`. The REIT dividend test includes the BIST 100 average dividend yield (2.51% a year, 2006-2025) from `src/analysis/calibrate_dividend_yield.py`. Not done, by decision: rebalancing-day test (needs daily data; bond and REIT series are monthly only, so it is a stated limitation) and MSCI World instead of SPY (URTH starts 2012, would drop the 2008 crisis; S&P 500 is ~70% of MSCI World).
   `src/analysis/rq4_exit_assets.py` -> RQ4 exit asset comparison (2007-11 onwards).
   `src/analysis/compare_faber.py` -> US ETF replication vs. Faber (2013): matches his reported results (2008 the only losing timing year, -1.4% vs. his -0.59%; timing trails B&H 2009-2012; max DD -46.6% vs. -10.5%; 65% invested vs. his ~70%).
   `src/visualization/plot_exposure.py` -> when each asset was held, cash share, returns in vs out.
   Shared code: `src/strategies/sma_timing.py` (signal), `src/backtesting/engine.py` (equal-weight backtest), `src/analysis/metrics.py`, `src/analysis/currency.py` (unit conversion), `src/visualization/equity.py`. `faber_replication.py` (US replication) uses the same modules.

Known data facts:
- `src/preprocessing/build_monthly_dataset.py` builds `data/processed/turkey_monthly.csv` (5 assets + CASH) and `turkey_monthly_extra.csv` (USDTRY, CPI, deposit indices, TLREF, cash index).
- Common sample: 2005-11 to 2026-11. It starts in Nov 2005 because the 2-year yield starts in Sep 2005 and the gold archive has no quotes in Oct 2005. First backtest month with a 10-month SMA: 2006-09.
- Cash proxy (CBRT interbank overnight) earns about 2 percentage points a year less than the BIST TLREF index (2019-2026, correlation 0.99). Kept as the main cash leg: long history, close to money market fund returns after fees, and conservative for timing (lower cash return hurts the timed portfolio). A TLREF-spliced cash leg is a robustness check.
- BIST 100 Return: 2005-01-03 to present, daily. Blank values are Turkish public holidays; do not fill them. The July 2020 index rebasing is already adjusted in EVDS (checked).
- EVDS daily data is fetched in 2-year chunks.
- EVDS returns column names with dots replaced by underscores (`TP.MK.G.BILESIK` becomes `TP_MK_G_BILESIK`).

## Conventions

- The EVDS API key lives in `.env` as `EVDS_API_KEY` and is read with `python-dotenv`. Never write it in code.
- Scripts build paths from `PROJECT_ROOT = Path(__file__).resolve().parents[N]`, never relative to the working directory.
- No hard-coded end dates; use `date.today()`.
- Data checks go in `tests/`.
- Data files are not committed (see `.gitignore`); results tables and figures are.

## Next steps

1. Find EVDS codes for the remaining series and list them in `config/series.yaml`.
2. Write one generic EVDS download script driven by that yaml.
3. Decide the sample start date (the series with the shortest history sets it).
4. Month-end conversion and merge into `turkey_monthly.csv`.
5. First Turkish results with `faber_replication.py`; then extend it to report nominal TRY, real TRY and USD.
6. Initialize git and create a private GitHub repository.
