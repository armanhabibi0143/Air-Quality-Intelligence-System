
import os
import time
import requests
import pandas as pd

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

API_KEY = os.getenv("OPENAQ_API_KEY")

BASE_URL = "https://api.openaq.org/v3"

START_DATE = "2024-01-01"

# Automatically use yesterday's date in India
END_DATE = (
    datetime.now(ZoneInfo("Asia/Kolkata")).date()
    - timedelta(days=1)
).isoformat()

# Recheck recent observations for delayed updates
OVERLAP_DAYS = 7

TEST_LIMIT = None

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SENSOR_FILE = RAW_DIR / "openaq_pm25_sensors.csv"
LOCATION_FILE = RAW_DIR / "openaq_locations.csv"
OUTPUT_FILE = RAW_DIR / "pm25_daily_history.csv"
FAILED_FILE = RAW_DIR / "failed_history_requests.csv"

COLUMNS = [
    "date",
    "station_id",
    "sensor_id",
    "station_name",
    "city",
    "parameter",
    "value",
    "unit",
    "percent_coverage",
    "has_flags"
]

# ==========================================
# API SESSION
# ==========================================

session = requests.Session()

session.headers.update({
    "X-API-Key": API_KEY or ""
})

retry = Retry(
    total=5,
    backoff_factor=2,
    status_forcelist=[
        408, 429, 500, 502, 503, 504
    ],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)

# ==========================================
# FETCH DAILY DATA
# ==========================================

def get_daily_data(sensor_id, start_date, end_date):

    records = []
    page = 1

    while True:

        response = session.get(
            f"{BASE_URL}/sensors/{sensor_id}/days",
            params={
                "date_from": start_date,
                "date_to": end_date,
                "limit": 1000,
                "page": page
            },
            timeout=90
        )

        response.raise_for_status()

        results = response.json().get("results", [])

        records.extend(results)

        time.sleep(1)

        if len(results) < 1000:
            break

        page += 1

    return records

# ==========================================
# LOAD EXISTING HISTORICAL DATA
# ==========================================

def load_existing_data():

    if not OUTPUT_FILE.exists():
        return pd.DataFrame(columns=COLUMNS)

    df = pd.read_csv(OUTPUT_FILE)

    missing = set(COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing historical columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.strftime("%Y-%m-%d")

    df["sensor_id"] = pd.to_numeric(
        df["sensor_id"],
        errors="raise"
    ).astype("int64")

    return df[COLUMNS]

# ==========================================
# SAFE DATASET SAVE
# ==========================================

def save_dataset(df):

    df = df.drop_duplicates(
        subset=["sensor_id", "date"],
        keep="last"
    )

    df = df.sort_values(
        ["city", "station_id", "sensor_id", "date"]
    )

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    df.to_csv(
        temporary_file,
        index=False
    )

    # Replace only after successful file writing
    temporary_file.replace(OUTPUT_FILE)

    return df

# ==========================================
# MAIN INCREMENTAL COLLECTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2")
    print("INCREMENTAL POLLUTION DATA COLLECTION")
    print("=" * 65)

    if not API_KEY:
        raise SystemExit("ERROR: OpenAQ API key not found.")

    if not SENSOR_FILE.exists():
        raise SystemExit("ERROR: Sensor CSV not found.")

    if not LOCATION_FILE.exists():
        raise SystemExit("ERROR: Location CSV not found.")

    existing = load_existing_data()

    previous_count = len(existing)

    print(f"Existing records: {previous_count}")
    print(f"Collection end date: {END_DATE}")

    latest_by_sensor = {}

    if not existing.empty:

        latest_by_sensor = (
            existing.groupby("sensor_id")["date"]
            .max()
            .to_dict()
        )

        print(
            "Previous latest observation:",
            existing["date"].max()
        )

    sensors = pd.read_csv(SENSOR_FILE)
    locations = pd.read_csv(LOCATION_FILE)

    city_mapping = locations[
        ["id", "matched_city"]
    ].drop_duplicates("id")

    sensors = sensors.merge(
        city_mapping,
        left_on="location_id",
        right_on="id",
        how="left"
    )

    sensors = sensors.drop_duplicates("sensor_id")

    # Do not exclude sensors based on stale
    # last_reading metadata.

    if TEST_LIMIT is not None:
        sensors = sensors.head(TEST_LIMIT)

    sensors = sensors.reset_index(drop=True)

    print(f"Sensors to process: {len(sensors)}")

    new_records = []
    failed_requests = []
    successful_requests = 0

    for index, sensor in sensors.iterrows():

        sensor_id = int(sensor["sensor_id"])
        station_id = int(sensor["location_id"])

        city = sensor["matched_city"]
        station_name = sensor["location_name"]

        latest_date = latest_by_sensor.get(sensor_id)

        if latest_date:

            start_date = (
                pd.Timestamp(latest_date)
                - pd.Timedelta(days=OVERLAP_DAYS)
            ).strftime("%Y-%m-%d")

            start_date = max(
                START_DATE,
                start_date
            )

        else:

            start_date = START_DATE

            first_reading = pd.to_datetime(
                sensor.get("first_reading"),
                errors="coerce",
                utc=True
            )

            if pd.notna(first_reading):

                start_date = max(
                    START_DATE,
                    first_reading.strftime("%Y-%m-%d")
                )

        if start_date > END_DATE:
            continue

        print(
            f"\n[{index + 1}/{len(sensors)}] "
            f"{city} | Sensor: {sensor_id}"
        )

        print(
            f"  Date range: {start_date} to {END_DATE}"
        )

        start_year = int(start_date[:4])
        end_year = int(END_DATE[:4])

        for year in range(start_year, end_year + 1):

            date_from = max(
                start_date,
                f"{year}-01-01"
            )

            date_to = min(
                END_DATE,
                f"{year}-12-31"
            )

            if date_from > date_to:
                continue

            try:

                records = get_daily_data(
                    sensor_id,
                    date_from,
                    date_to
                )

                successful_requests += 1

                for record in records:

                    period = record.get("period") or {}

                    date_info = (
                        period.get("datetimeFrom") or {}
                    )

                    local_date = date_info.get("local")

                    if not local_date:
                        continue

                    date = local_date[:10]

                    if not start_date <= date <= END_DATE:
                        continue

                    parameter = (
                        record.get("parameter") or {}
                    )

                    coverage = (
                        record.get("coverage") or {}
                    )

                    flags = record.get("flagInfo") or {}

                    new_records.append({

                        "date": date,

                        "station_id": station_id,

                        "sensor_id": sensor_id,

                        "station_name": station_name,

                        "city": city,

                        "parameter": parameter.get(
                            "name", "pm25"
                        ),

                        "value": record.get("value"),

                        "unit": parameter.get(
                            "units", sensor["unit"]
                        ),

                        "percent_coverage": coverage.get(
                            "percentCoverage"
                        ),

                        "has_flags": flags.get(
                            "hasFlags"
                        )
                    })

                print(
                    f"  {year}: {len(records)} records received"
                )

            except requests.exceptions.RequestException as e:

                print(f"  REQUEST FAILED: {e}")

                failed_requests.append({
                    "sensor_id": sensor_id,
                    "date_from": date_from,
                    "date_to": date_to,
                    "error": str(e)
                })

    # ======================================
    # MERGE OLD AND NEW DATA
    # ======================================

    if new_records:

        new_df = pd.DataFrame(
            new_records,
            columns=COLUMNS
        )

        keys = ["sensor_id", "date"]

        old_indexed = existing.drop_duplicates(
            subset=keys,
            keep="last"
        ).set_index(keys)

        new_indexed = new_df.drop_duplicates(
            subset=keys,
            keep="last"
        ).set_index(keys)

        combined = new_indexed.combine_first(
            old_indexed
        ).reset_index()

        combined = combined[COLUMNS]

        combined = save_dataset(combined)

    else:

        combined = existing

        print("\nWARNING: No observations received.")
        print("Existing dataset preserved.")

    if failed_requests:

        pd.DataFrame(failed_requests).to_csv(
            FAILED_FILE,
            index=False
        )

    elif FAILED_FILE.exists():

        FAILED_FILE.unlink()

    # ======================================
    # COLLECTION SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("INCREMENTAL COLLECTION SUMMARY")
    print("=" * 65)

    print(f"Previous records: {previous_count}")
    print(f"Received records: {len(new_records)}")
    print(f"Final records: {len(combined)}")

    print(
        f"Net new records: "
        f"{len(combined) - previous_count}"
    )

    print(
        f"Successful requests: {successful_requests}"
    )

    print(f"Failed requests: {len(failed_requests)}")

    if combined.empty:
        raise SystemExit("ERROR: Dataset is empty.")

    latest_observation = combined["date"].max()

    data_age = (
        pd.Timestamp(
            datetime.now(
                ZoneInfo("Asia/Kolkata")
            ).date()
        )
        - pd.Timestamp(latest_observation)
    ).days

    print(f"Latest observation: {latest_observation}")
    print(f"Data age: {data_age} days")

    print("\nCity-wise latest observations:")

    print(
        combined.groupby("city")["date"].max()
    )

    print(f"\nSaved file: {OUTPUT_FILE}")

    if failed_requests:
        raise SystemExit(
            "COLLECTION PARTIALLY FAILED - REVIEW REQUIRED"
        )

    if successful_requests == 0:
        raise SystemExit(
            "ERROR: No successful API requests."
        )

    if not new_records:
        raise SystemExit(
            "WARNING: No observations received."
        )

    print("\nCOLLECTION COMPLETED SUCCESSFULLY")

if __name__ == "__main__":
    main()