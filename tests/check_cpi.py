"""Sanity checks for data/raw/cpi.csv (TUIK CPI downloaded from EVDS)."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# "Tarih" (Turkish for "date") is the column name EVDS assigns; it is part of the raw data.
data = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "cpi.csv")

print("First 5 rows:")
print(data.head())

print("\nLast 5 rows:")
print(data.tail())

print("\nColumn names:")
print(data.columns)

print("\nMissing values:")
print(data.isnull().sum())

print("\nTotal observations:")
print(len(data))

dates = pd.to_datetime(data["Tarih"], format="%Y-%m")
dates = dates.dt.to_period("M")

expected = pd.period_range("2005-01", dates.max(), freq="M")

print("Duplicate dates:", dates.duplicated().sum())
print("Missing months:", expected.difference(dates).tolist())
