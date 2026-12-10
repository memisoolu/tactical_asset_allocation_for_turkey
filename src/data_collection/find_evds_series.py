"""
Search the CBRT EVDS catalogue for the series this project still needs.

EVDS has hundreds of data groups, so instead of guessing series codes this script:
  1. downloads the full list of data groups,
  2. downloads the series list of every data group (cached, so a second run is fast),
  3. saves the full catalogue to data/raw/evds_catalog.csv,
  4. filters it with the keyword rules below and saves the matches to
     config/evds_candidates.csv for review.

Usage (from the project root):
    python src/data_collection/find_evds_series.py
    python src/data_collection/find_evds_series.py --refresh   # ignore the cache

Series and index names in EVDS are Turkish (e.g. "Altın" = gold, "Mevduat" = deposit,
"Gün" = day, "Getiri" = return); the regular expressions below match those names.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from evds import evdsAPI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "raw" / "evds_cache"
CATALOG_FILE = PROJECT_ROOT / "data" / "raw" / "evds_catalog.csv"
CANDIDATES_FILE = PROJECT_ROOT / "config" / "evds_candidates.csv"

# target -> regular expression applied to the series name (case-insensitive).
# Turkish words are part of the EVDS data, not of this code.
SEARCH_RULES = {
    "gov_bonds_dibs": r"KYD.*(?:D[İI]BS|Devlet)",
    "gov_bonds_cpi_linked": r"KYD.*(?:T[ÜU]FE|Enflasyon)",
    "bills_91_day": r"KYD.*91",
    "repo_gross": r"KYD.*Repo",
    "deposit_1_month": r"KYD.*Mevduat",
    "eurobond": r"KYD.*Eurobond",
    "tlref": r"TLREF",
    "reit_gyo": r"(?:GYO|Gayrimenkul|XGMYO)",
    "gold": r"(?:Alt[ıi]n|Gold|K[üu]l[çc]e)",
    "usd_try": r"(?:ABD Dolar|US Dollar|USD)",
    "bist100_price": r"XU100(?![-_]CF)|BIST 100",
}


def load_series_list(evds: evdsAPI, datagroup: str, refresh: bool) -> list[dict]:
    """Return the series of one data group, using a local JSON cache."""
    cache_file = CACHE_DIR / f"{datagroup}.json"
    if cache_file.exists() and not refresh:
        return json.loads(cache_file.read_text())

    for attempt in range(3):
        try:
            series = evds.get_series(datagroup, raw=True)
            break
        except Exception as exc:  # network hiccups: retry with a short pause
            if attempt == 2:
                print(f"  skipped {datagroup}: {exc}")
                return []
            time.sleep(2)

    cache_file.write_text(json.dumps(series, ensure_ascii=False))
    time.sleep(0.2)  # be polite to the EVDS servers
    return series


def build_catalog(evds: evdsAPI, refresh: bool) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    groups = evds.get_sub_categories("", detail=True)
    print(f"{len(groups)} data groups found. Downloading series lists...")

    rows = []
    for i, g in enumerate(groups.itertuples(index=False), start=1):
        code = g.DATAGROUP_CODE
        for s in load_series_list(evds, code, refresh):
            rows.append({
                "datagroup_code": code,
                "datagroup_name": getattr(g, "DATAGROUP_NAME", ""),
                "serie_code": s.get("SERIE_CODE"),
                "serie_name": s.get("SERIE_NAME"),
                "serie_name_eng": s.get("SERIE_NAME_ENG"),
                "frequency": s.get("FREQUENCY_STR") or s.get("FREQUENCY"),
                "start_date": s.get("START_DATE"),
                "end_date": s.get("END_DATE"),
            })
        if i % 50 == 0:
            print(f"  {i}/{len(groups)} data groups done")

    catalog = pd.DataFrame(rows)
    catalog.to_csv(CATALOG_FILE, index=False)
    print(f"Full catalogue saved: {CATALOG_FILE} ({len(catalog)} series)")
    return catalog


def find_candidates(catalog: pd.DataFrame) -> pd.DataFrame:
    text = (
        catalog["serie_name"].fillna("") + " | " + catalog["serie_name_eng"].fillna("")
        + " | " + catalog["datagroup_name"].fillna("")
    )
    hits = []
    for target, pattern in SEARCH_RULES.items():
        mask = text.str.contains(pattern, flags=re.IGNORECASE, regex=True)
        found = catalog[mask].copy()
        found.insert(0, "target", target)
        hits.append(found)
        print(f"{target:<22} {mask.sum():>4} matches")
    return pd.concat(hits, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the EVDS catalogue for project series")
    parser.add_argument("--refresh", action="store_true", help="ignore the cache and download again")
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    evds = evdsAPI(os.environ["EVDS_API_KEY"])

    catalog = build_catalog(evds, args.refresh)
    candidates = find_candidates(catalog)
    CANDIDATES_FILE.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(CANDIDATES_FILE, index=False)
    print(f"\nCandidates saved for review: {CANDIDATES_FILE} ({len(candidates)} rows)")


if __name__ == "__main__":
    main()
