# Trend-Following Asset Allocation Under High Inflation: Evidence from Turkey

This project applies Faber's (2007, updated 2013) 10-month moving-average timing model, *A Quantitative Approach to Tactical Asset Allocation*, to Turkish assets. It tests whether a simple, mechanical trend rule protects a Turkish saver's real wealth better than buy-and-hold. Results are reported in nominal TRY, real TRY and USD.

## Main results (September 2006 - November 2026, real TRY)

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Equal-weight buy-and-hold | 4.3% | 13.8% | 0.52 | -35.0% |
| Equal-weight timed, 10-month SMA | 5.5% | 11.7% | 0.69 | -21.4% |

- The advantage survives transaction costs, alternative lookbacks and dropping any single asset; a random-timing bootstrap gives a one-sided p-value of 0.084.
- Signals computed on real or dollar prices perform worse than Faber's original nominal-price signal.
- Exiting into dollar deposits or gold instead of lira cash adds return and protection during the 2018-2023 currency crises, at the cost of higher volatility.

## Status

| Step | Status |
|---|---|
| 1. Replicate Faber on US data | Done; matches Faber (2013) on the overlapping years (`src/analysis/compare_faber.py`) |
| 2. Build the Turkish dataset | Done (`src/preprocessing/build_monthly_dataset.py`, 2005-11 to 2026-11) |
| 3. Main tests (RQ1 to RQ5) | Done |
| 4. Robustness checks | Done |
| 5. Write and publish | Full draft written; working paper not yet posted |

## Asset universe

| Faber (US) | This project (Turkey) |
|---|---|
| US stocks | BIST 100 Return Index (total return, TRY) |
| Foreign stocks | S&P 500 (SPY, dividend-adjusted) converted to TRY |
| 10-year Treasuries | Constant-maturity 2-year Turkish government par bond, repriced monthly from the benchmark yield |
| Commodities | Gold, TRY per gram |
| REITs | BIST REIT index (XGMYO), price index |
| 90-day T-bills | Money market fund proxy: interbank overnight rate accrued daily |

## Setup

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your own free EVDS API key
```

Get an EVDS API key by registering at the CBRT Electronic Data Delivery System (EVDS).

## Reproducing the results

Data is not included in this repository. Run every command from the project root, in this order.

**1. Download the EVDS and Yahoo Finance series** listed in `config/series.yaml` (existing files are not overwritten; add `--refresh` to download again):

```bash
python src/data_collection/download_data.py
python tests/check_cpi.py
```

**2. Download two series manually from investing.com** (free account needed). On each page open *Historical Data*, choose *Monthly*, set the range from 01/01/2005 to today, download, and save under `data/raw/` with exactly this name:

| investing.com page | Save as |
|---|---|
| Turkey 2-Year Bond Yield | `data/raw/tr_2y_yield_investing.csv` |
| BIST Real Estate Investment Trusts (XGMYO) | `data/raw/reit_gyo_investing.csv` |

Both the Turkish and the English export formats of investing.com are read correctly.

**3. Build the bond return series and the monthly dataset:**

```bash
python src/preprocessing/build_bond_returns.py
python src/preprocessing/build_monthly_dataset.py
```

**4. Run the analyses:**

```bash
python src/backtesting/faber_replication.py         # US replication with ETFs (needs internet)
python src/analysis/compare_faber.py                # compare it with Faber (2013)
python src/backtesting/run_turkey.py                # Turkish backtest: 3 signal units x 3 reporting units
python src/analysis/rq4_exit_assets.py              # RQ4: exit asset comparison and crisis-window chart
python src/analysis/calibrate_dividend_yield.py     # BIST 100 dividend yield (used by robustness.py)
python src/analysis/robustness.py                   # robustness checks in real TRY
python src/visualization/plot_exposure.py           # when each asset was held, cash share
```

Outputs go to `results/tables`, `results/figures` and `results/backtests`.

`src/data_collection/find_evds_series.py` searches the EVDS catalogue for series codes; it was used to choose the codes in `config/series.yaml` (results in `config/evds_candidates.csv`) and is not needed to reproduce the results. `src/backtesting/us_market_faber.py` is an independently written check of the US replication (it uses SHY as cash).

## Data sources

| Series | Source | Code or ticker | Starts |
|---|---|---|---|
| BIST 100 Return Index (`XU100_CFNNTLTL`) | CBRT EVDS / Borsa Istanbul | `TP.MK.G.BILESIK` | 1997 |
| BIST 100 Price Index (dividend calibration) | CBRT EVDS / Borsa Istanbul | `TP.MK.F.BILESIK` | 1986 |
| S&P 500 ETF, dividend-adjusted | Yahoo Finance | `SPY` | 1993 |
| Turkey 2-year benchmark yield | investing.com | Turkey 2-Year Bond Yield | 2005-09 |
| Gold, Istanbul Gold Exchange (archive), TRY/kg | CBRT EVDS | `TP.MK.T.KAP.Y` | 1995, ends 2018-06 |
| Gold, Borsa Istanbul, TRY/kg | CBRT EVDS | `TP.ALTINPIYASA.KAP02` | 2018-07 |
| BIST REIT index (XGMYO), price | investing.com | BIST Real Estate Investment Trusts | 2005 |
| Interbank overnight rate (cash leg) | CBRT EVDS | `TP.PY.P06.ON` | 1990 |
| BIST TLREF index (cash check) | CBRT EVDS | `TP.BISTTLREF.KAPANIS` | 2019-06 |
| 1-month TRY deposit rate (exit option) | CBRT EVDS | `TP.TRY.MT01` | 2007-10 |
| 1-month USD deposit rate (exit option) | CBRT EVDS | `TP.USD.MT01` | 2007-10 |
| USD/TRY selling rate | CBRT EVDS | `TP.DK.USD.S.YTL` | 1950 |
| Consumer price index, TUIK (2025=100) | CBRT EVDS | `TP.TUKFIY2025.GENEL` | 2005 |
| US ETFs for the replication | Yahoo Finance | `SPY`, `EFA`, `IEF`, `GSG`, `VNQ`, `^IRX` | 2007 (common) |

Borsa Istanbul owns the rights to BIST index data; raw data are therefore not redistributed here.

## Project structure

```
config/              series codes (series.yaml) and EVDS search results
data/raw/            downloaded data, never edited (not in the repository)
data/interim/        each series at month-end, bond returns (not in the repository)
data/processed/      merged monthly datasets (not in the repository)
src/data_collection/ EVDS and Yahoo Finance download, investing.com reader, EVDS catalogue search
src/preprocessing/   bond return construction, month-end conversion and merging
src/strategies/      signal rule (sma_timing.py)
src/backtesting/     backtest engine, US replication, Turkish backtest
src/analysis/        metrics, currency conversion, RQ4, robustness, dividend calibration, Faber comparison
src/visualization/   equity, drawdown and exposure charts
tests/               data checks
results/             tables and figures (committed), monthly backtest outputs (not committed)
paper/               working paper
```

## Author and license

Ahmet Memişoğlu. The code is released under the MIT License (see `LICENSE`). The data are not covered by this license; they belong to their providers (CBRT, Borsa Istanbul, investing.com, Yahoo Finance).

## Disclaimer

This is academic research on historical data. It is not investment advice.
