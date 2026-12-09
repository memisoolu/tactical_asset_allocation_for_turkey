# Trend-Following Asset Allocation Under High Inflation: Evidence from Turkey

This project applies Faber's (2007, updated 2013) 10-month moving-average timing model, *A Quantitative Approach to Tactical Asset Allocation*, to Turkish assets. It tests whether a simple, mechanical trend rule protects a Turkish saver's real wealth better than buy-and-hold. Results are reported in nominal TRY, real TRY and USD.

## Status

| Step | Status |
|---|---|
| 1. Replicate Faber on US data | Done (`src/backtesting/faber_replication.py`) |
| 2. Build the Turkish dataset | In progress: BIST 100 Return and CPI downloaded |
| 3. Main tests (RQ1 to RQ5) | Not started |
| 4. Robustness checks | Not started |
| 5. Write and publish | Not started |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your own free EVDS API key
```

Get an EVDS API key by registering at the CBRT Electronic Data Delivery System (EVDS).

## Reproducing the results

Data is not included in this repository. Download it with the scripts in `src/data_collection/`:

```bash
python src/data_collection/xu100_data_collection.py   # BIST 100 Return Index, daily
python src/data_collection/cpi_data_collection.py     # TUIK CPI, monthly
python tests/check_cpi.py                             # data checks
```

Replicate Faber's US results:

```bash
python src/backtesting/faber_replication.py                 # Yahoo Finance ETFs
python src/backtesting/faber_replication.py --lookback 12   # different SMA length
```

Outputs go to `results/tables`, `results/figures` and `results/backtests`.

## Data sources

| Series | Source | Code |
|---|---|---|
| BIST 100 Return Index (XU100_CFNNTLTL), daily | CBRT EVDS / Borsa Istanbul | `TP.MK.G.BILESIK` |
| CPI, TUIK (2025=100), monthly | CBRT EVDS | `TP.TUKFIY2025.GENEL` |
| US ETFs: SPY, EFA, IEF, GSG, VNQ; ^IRX | Yahoo Finance | |

## Project structure

```
config/              series codes and parameters
data/raw/            downloaded data, never edited
data/interim/        each series converted to month-end
data/processed/      merged monthly dataset used by the backtests
src/data_collection/ download scripts
src/preprocessing/   cleaning, month-end conversion, merging
src/strategies/      signal rules (10-month SMA)
src/backtesting/     backtest engine and Faber replication
src/analysis/        performance metrics and robustness tests
src/visualization/   charts
tests/               data and code checks
results/             tables, figures, backtest outputs
paper/sections/      paper drafts
research/            literature notes
```

## Disclaimer

This is academic research on historical data. It is not investment advice.
