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
- RQ4: Where should money go on an exit signal? Options: money market fund (PPF) proxy, 1-month TL deposits, Turkish Eurobonds (USD), gold.
- RQ5: Do the benefits differ across regimes (crises vs tight-policy periods)?

## Asset universe (decided)

| Faber (US) | This paper (Turkey, TRY) | Status |
|---|---|---|
| US stocks (S&P 500) | BIST 100 Return Index (XU100_CFNNTLTL), EVDS `TP.MK.G.BILESIK` | downloaded |
| Foreign stocks (MSCI EAFE) | Global equities in TRY: MSCI World or S&P 500 total return x USD/TRY | to do |
| US 10y Treasury | Turkish government bonds: BIST-KYD DIBS index (nominal) | to do |
| Commodities (GSCI) | Gram gold in TRY | to do |
| REITs (NAREIT) | BIST GYO (REIT) index, return version if available | to do |
| Cash (90-day T-bill) | PPF proxy: mix of BIST-KYD Repo (Brut) and BIST-KYD DIBS 91 Gun, mirroring typical money market fund benchmarks | to do |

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

1. `src/data_collection/*.py` downloads from EVDS into `data/raw/`. Never edit files in `data/raw/`.
2. `src/preprocessing/` converts each series to month-end into `data/interim/`.
3. Merge into `data/processed/turkey_monthly.csv`. Columns: one per asset (price/index level), plus `CASH` as a monthly return.
4. `src/backtesting/faber_replication.py --csv data/processed/turkey_monthly.csv` runs the backtest.

Known data facts:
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
