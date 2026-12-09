"""Download Turkish CPI (TUIK, 2025=100) from CBRT EVDS into data/raw/cpi.csv."""

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from evds import evdsAPI

# 1. Project paths (same layout as xu100_data_collection.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = RAW_DATA_DIR / "cpi.csv"

# 2. Connect to the API (key stored in .env, never in code)
load_dotenv(PROJECT_ROOT / ".env")
evds = evdsAPI(os.environ["EVDS_API_KEY"])

# 3. Data parameters
series_code = "TP.TUKFIY2025.GENEL"
start_date = "01-01-2005"
end_date = date.today().strftime("%d-%m-%Y")

# 4. Fetch data from EVDS
data = evds.get_data([series_code], startdate=start_date, enddate=end_date)

# 5. Display information about the dataset
print("Total observations:", len(data))
print("Missing values:")
print(data.isnull().sum())

# 6. Save as a CSV file
data.to_csv(OUTPUT_FILE, index=False)
print("Data saved successfully:", OUTPUT_FILE)
