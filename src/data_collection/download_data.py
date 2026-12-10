"""
Download every series listed in config/series.yaml into data/raw/.

- EVDS series are fetched with the API key stored in .env.
- Daily EVDS series are fetched in 2-year chunks (EVDS limits the size of one request).
- Yahoo Finance series are dividend-adjusted daily closes.
- Existing files are NOT overwritten unless --refresh is given, so data/raw stays untouched.
- Series whose code is still null in the config are skipped with a message.

Usage (from the project root):
    python src/data_collection/download_data.py                  # everything missing
    python src/data_collection/download_data.py --only gold_gram # one series
    python src/data_collection/download_data.py --refresh        # download again, overwrite
"""

import argparse
import os
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = PROJECT_ROOT / "config" / "series.yaml"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def evds_dates(start: date, frequency: str) -> list[tuple[str, str]]:
    """Request windows in EVDS date format (dd-mm-yyyy)."""
    today = date.today()
    if frequency != "daily":
        return [(start.strftime("%d-%m-%Y"), today.strftime("%d-%m-%Y"))]
    windows = []
    for year in range(start.year, today.year + 1, 2):
        begin = max(date(year, 1, 1), start)
        end = min(date(year + 1, 12, 31), today)
        windows.append((begin.strftime("%d-%m-%Y"), end.strftime("%d-%m-%Y")))
    return windows


def download_evds(name: str, spec: dict, start: date, evds) -> pd.DataFrame:
    parts = []
    for begin, end in evds_dates(start, spec["frequency"]):
        parts.append(evds.get_data([spec["code"]], startdate=begin, enddate=end))
        print(f"  {name}: {begin} - {end}")
    return pd.concat(parts, ignore_index=True)


def download_yahoo(spec: dict, start: date) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(spec["ticker"], start=start.isoformat(), auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(f"No data returned for {spec['ticker']}")
    close = raw["Close"].squeeze().rename(spec["ticker"])
    return close.rename_axis("Date").reset_index()


def report(name: str, data: pd.DataFrame, path: Path) -> None:
    value_cols = [c for c in data.columns if c not in ("Tarih", "Date", "YEARWEEK")]
    first = data[value_cols[0]].first_valid_index()
    print(f"  saved {path.name}: {len(data)} rows, first value at row {first}, "
          f"missing {int(data[value_cols].isna().sum().sum())}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download all project series")
    parser.add_argument("--only", help="download only this series key from series.yaml")
    parser.add_argument("--refresh", action="store_true", help="overwrite existing raw files")
    args = parser.parse_args()

    config = yaml.safe_load(CONFIG_FILE.read_text())
    start = date.fromisoformat(config["sample"]["start"])
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    evds = None
    jobs = [("evds", k, v) for k, v in config.get("evds", {}).items()]
    jobs += [("yahoo", k, v) for k, v in config.get("yahoo", {}).items()]

    for source, name, spec in jobs:
        if args.only and name != args.only:
            continue
        path = RAW_DATA_DIR / spec["file"]
        if source == "evds" and not spec.get("code"):
            print(f"- {name}: no EVDS code yet, skipped")
            continue
        if path.exists() and not args.refresh:
            print(f"- {name}: {path.name} already exists, skipped (use --refresh to overwrite)")
            continue

        print(f"- {name}: downloading from {source}")
        if source == "evds":
            if evds is None:
                from evds import evdsAPI

                load_dotenv(PROJECT_ROOT / ".env")
                evds = evdsAPI(os.environ["EVDS_API_KEY"])
            data = download_evds(name, spec, start, evds)
        else:
            data = download_yahoo(spec, start)

        data.to_csv(path, index=False)
        report(name, data, path)


if __name__ == "__main__":
    main()
