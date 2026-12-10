"""Read monthly historical-data CSV files downloaded from investing.com.

investing.com exports in the language of the site:
  - Turkish site: columns "Tarih", "Şimdi", ... ; dates 01.12.2026 ; numbers 4.133,82 ; "Fark %" like -4,06%
  - English site: columns "Date", "Price", ... ; dates 12/01/2026 ; numbers 4,133.82
Monthly rows are dated on the first day of the month; the value is the month-end close.
This reader returns a float Series indexed by month-end dates.
"""

from pathlib import Path

import pandas as pd

# Column names as they appear in the export ("Şimdi" is Turkish for "Price").
DATE_COLUMNS = ("Date", "Tarih")
PRICE_COLUMNS = ("Price", "Şimdi")


def _to_float(values: pd.Series, turkish: bool) -> pd.Series:
    text = values.astype(str).str.strip().str.replace("%", "", regex=False)
    if turkish:
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        text = text.str.replace(",", "", regex=False)
    return pd.to_numeric(text, errors="coerce")


def read_investing_monthly(path: Path, name: str | None = None) -> pd.Series:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    date_col = next(c for c in DATE_COLUMNS if c in df.columns)
    price_col = next(c for c in PRICE_COLUMNS if c in df.columns)
    turkish = date_col == "Tarih"

    dates = pd.to_datetime(df[date_col], format="%d.%m.%Y" if turkish else "%m/%d/%Y")
    values = _to_float(df[price_col], turkish)

    series = pd.Series(values.to_numpy(), index=dates, name=name or Path(path).stem).sort_index()
    if series.index.duplicated().any():
        raise ValueError(f"{path}: duplicate dates")
    # Monthly bars are labelled with the first day of the month: move them to month-end.
    series.index = (series.index + pd.offsets.MonthEnd(0)).rename("date")
    return series
