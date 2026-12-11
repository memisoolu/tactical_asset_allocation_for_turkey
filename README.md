# Trend-Following Asset Allocation Under High Inflation: Evidence from Turkey

This project applies Faber's (2007, updated 2013) 10-month moving-average timing model, *A Quantitative Approach to Tactical Asset Allocation*, to Turkish assets. It tests whether a simple, mechanical trend rule protects a Turkish saver's real wealth better than buy-and-hold. Results are reported in nominal TRY, real TRY and USD.

## Status

| Step | Status |
|---|---|
| 1. Replicate Faber on US data | Done (`src/backtesting/faber_replication.py`) |
| 2. Build the Turkish dataset | Done (`src/preprocessing/build_monthly_dataset.py`, 2005-11 to 2026-11) |
| 3. Main tests (RQ1 to RQ5) | Done (`src/backtesting/run_turkey.py`, `src/analysis/rq4_exit_assets.py`, `src/analysis/robustness.py`) |
| 4. Robustness checks | Done (`src/analysis/robustness.py`) |
| 5. Write and publish | Not started (`paper/sections/`) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your own free EVDS API key
```

Get an EVDS API key by registering at the CBRT Electronic Data Delivery System (EVDS).

## Reproducing the results

Data is not included in this repository.

1. Download EVDS and Yahoo Finance series defined in `config/series.yaml` (place Investing.com CSVs for the 2-year benchmark bond yield and BIST REIT `XGMYO` in `data/raw/`):

```bash
python src/data_collection/download_data.py
python tests/check_cpi.py
```

2. Build the synthetic 2-year bond total return series and merge the Turkish monthly dataset:

```bash
python src/preprocessing/build_bond_returns.py
python src/preprocessing/build_monthly_dataset.py
```

3. Run the US replication, Turkish backtest, RQ4 exit-asset comparison, robustness checks and charts:

```bash
python src/backtesting/faber_replication.py                 # US ETFs (optional: --lookback 12)
python src/backtesting/run_turkey.py                        # Turkish 5-asset backtest (nominal TRY, real TRY, USD)
python src/analysis/rq4_exit_assets.py                      # RQ4 exit-asset comparison
python src/analysis/robustness.py                         # Robustness checks in real TRY
python src/visualization/plot_exposure.py                   # Asset exposure and cash-share charts
```

Outputs go to `results/tables`, `results/figures` and `results/backtests`.

## Data sources

| Series | Source | Code / Notes |
|---|---|---|
| BIST 100 Return Index (`XU100_CFNNTLTL`), daily | CBRT EVDS / Borsa Istanbul | `TP.MK.G.BILESIK` |
| Global Equities (`SPY` x `USD/TRY`) | Yahoo Finance & EVDS | `SPY` |
| Turkish 2-Year Government Bond (constant-maturity par bond) | Investing.com | 2Y Benchmark Yield (`build_bond_returns.py`) |
| Gram Gold in TRY | CBRT EVDS | `TP.MK.T.KAP.Y` / `TP.ALTINPIYASA.KAP02` |
| BIST REIT Index (`XGMYO`, price index) | Investing.com | `XGMYO` |
| Cash / PPF Proxy (CBRT interbank O/N) | CBRT EVDS | `TP.PY.P06.ON` |
| CPI, TUIK (2025=100), monthly (conversion only) | CBRT EVDS | `TP.TUKFIY2025.GENEL` |
| US ETFs: `SPY`, `EFA`, `IEF`, `GSG`, `VNQ`; `^IRX` | Yahoo Finance | US replication |

## Project structure

```
config/              series codes (series.yaml) and EVDS candidates
data/raw/            downloaded data, never edited
data/interim/        intermediate series (e.g. synthetic bond returns)
data/processed/      merged monthly datasets (turkey_monthly.csv, turkey_monthly_extra.csv)
src/data_collection/ EVDS, Yahoo Finance and Investing.com download/loader scripts
src/preprocessing/   bond return construction, month-end conversion and merging
src/strategies/      signal rules (sma_timing.py)
src/backtesting/     shared backtest engine, US replication and Turkey runner
src/analysis/        performance metrics, currency conversion, RQ4 and robustness tests
src/visualization/   equity, drawdown and exposure charts
tests/               data and code checks
results/             tables, figures, backtest outputs
paper/sections/      paper drafts
research/            literature notes
```

## Disclaimer

This is academic research on historical data. It is not investment advice.
