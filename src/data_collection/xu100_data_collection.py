
import os
from datetime import date
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from evds import evdsAPI

# 1. Set project and file paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DATA_DIR / "bist100_total_return.csv"

# 2. Connect to the API
load_dotenv(PROJECT_ROOT / ".env")
API_KEY = os.environ["EVDS_API_KEY"]  # stored in .env, never in code
evds = evdsAPI(API_KEY)

# 3. Find the series code for the BIST 100 Return Index
series = evds.get_series("bie_mkbrgn")

result = series[
    series["SERIE_NAME"].str.contains(
        r"XU100[-_]CFNNTLTL",
        case=False,
        na=False
    )
]

if len(result) != 1:
    raise ValueError("Could not uniquely identify the series.")

series_code = result.iloc[0]["SERIE_CODE"]

print("Series code:", series_code)
print("Series name:", result.iloc[0]["SERIE_NAME"])

# 4. Fetch daily data
all_data = []

# EVDS limits the size of one request, so daily data is fetched in 2-year chunks
today = date.today()
for year in range(2005, today.year + 1, 2):

    start_date = f"01-01-{year}"
    end_date = min(date(year + 1, 12, 31), today).strftime("%d-%m-%Y")

    data = evds.get_data(
        [series_code],
        startdate=start_date,
        enddate=end_date
    )

    all_data.append(data)

    print(start_date, "-", end_date, "completed.")

# 5. Combine the data
data = pd.concat(all_data, ignore_index=True)

# 6. Save the CSV file to the correct directory
data.to_csv(OUTPUT_FILE, index=False)

# 7. Validate the data
print("\nFirst 5 rows:")
print(data.head())

print("\nLast 5 rows:")
print(data.tail())

print("\nMissing values:")
print(data.isnull().sum())

print("\nTotal observations:", len(data))
print("\nFile saved:", OUTPUT_FILE)
