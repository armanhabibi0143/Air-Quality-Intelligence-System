
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import time
import requests
import pandas as pd

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/daily_measurements.csv"

OUTPUT_FILE = ROOT / "data/raw/weather_history.csv"

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

OVERLAP_DAYS = 7

TODAY = datetime.now(
    ZoneInfo("Asia/Kolkata")
).date()

YESTERDAY = pd.Timestamp(
    TODAY - timedelta(days=1)
)


# ==========================================
# CITY CONFIGURATION
# ==========================================

CITIES = {
    "Delhi": (28.6139, 77.2090),
    "Agra": (27.1767, 78.0081),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Mathura": (27.4924, 77.6737)
}


# ==========================================
# WEATHER VARIABLES
# ==========================================

WEATHER_MAPPING = {
    "temperature_2m_mean": "temperature_mean",
    "temperature_2m_max": "temperature_max",
    "temperature_2m_min": "temperature_min",
    "relative_humidity_2m_mean": "humidity_mean",
    "precipitation_sum": "rainfall",
    "wind_speed_10m_mean": "wind_speed_mean",
    "wind_speed_10m_max": "wind_speed_max",
    "wind_direction_10m_dominant": "wind_direction",
    "surface_pressure_mean": "surface_pressure"
}

WEATHER_COLUMNS = list(WEATHER_MAPPING.values())

COLUMNS = [
    "city",
    "date",
    *WEATHER_COLUMNS,
    "latitude",
    "longitude"
]


# ==========================================
# API SESSION AND RETRY
# ==========================================

session = requests.Session()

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
# LOAD POLLUTION DATA
# ==========================================

def load_pollution_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Processed pollution dataset not found."
        )

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.normalize()

    df = df.dropna(subset=["date", "city"])

    df = df[df["date"] <= YESTERDAY]

    if df.empty:
        raise ValueError(
            "No valid pollution observations found."
        )

    return df


# ==========================================
# LOAD EXISTING WEATHER DATA
# ==========================================

def load_existing_weather():

    if not OUTPUT_FILE.exists():

        print("No existing weather dataset.")

        return pd.DataFrame(columns=COLUMNS)

    df = pd.read_csv(OUTPUT_FILE)

    missing = set(COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing weather columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.normalize()

    df = df.drop_duplicates(
        subset=["city", "date"],
        keep="last"
    )

    return df[COLUMNS]


# ==========================================
# FETCH WEATHER DATA
# ==========================================

def fetch_weather(
    city,
    latitude,
    longitude,
    start_date,
    end_date
):

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(WEATHER_MAPPING.keys()),
        "timezone": "Asia/Kolkata"
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=90
    )

    response.raise_for_status()

    result = response.json()

    if "daily" not in result:
        raise ValueError(
            f"No weather response for {city}"
        )

    df = pd.DataFrame(result["daily"])

    df = df.rename(
        columns={
            "time": "date",
            **WEATHER_MAPPING
        }
    )

    df.insert(0, "city", city)

    df["latitude"] = latitude
    df["longitude"] = longitude

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.normalize()

    for column in WEATHER_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Do not treat completely missing weather
    # observations as valid new records.

    df = df.dropna(
        subset=WEATHER_COLUMNS,
        how="all"
    )

    return df[COLUMNS]


# ==========================================
# SAFE DATASET SAVE
# ==========================================

def save_weather(df):

    df = df.sort_values(
        ["city", "date"]
    ).reset_index(drop=True)

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    df.to_csv(
        temporary_file,
        index=False,
        date_format="%Y-%m-%d"
    )

    temporary_file.replace(OUTPUT_FILE)

    return df


# ==========================================
# MAIN INCREMENTAL COLLECTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2")
    print("INCREMENTAL WEATHER DATA COLLECTION")
    print("=" * 65)

    pollution = load_pollution_data()

    existing = load_existing_weather()

    previous_count = len(existing)

    print(f"Existing weather records: {previous_count}")

    new_weather = []
    failed_cities = []

    for city, coordinates in CITIES.items():

        print(f"\nProcessing city: {city}")

        city_pollution = pollution[
            pollution["city"] == city
        ]

        if city_pollution.empty:

            failed_cities.append(city)

            print("No pollution observations found.")

            continue

        pollution_start = city_pollution["date"].min()

        pollution_end = city_pollution["date"].max()

        city_weather = existing[
            existing["city"] == city
        ]

        # Use the latest complete weather observation.

        complete_weather = city_weather.dropna(
            subset=WEATHER_COLUMNS
        )

        if complete_weather.empty:

            start = pollution_start

        else:

            latest = complete_weather["date"].max()

            start = max(
                pollution_start,
                latest - pd.Timedelta(days=OVERLAP_DAYS)
            )

        end = min(
            pollution_end,
            YESTERDAY
        )

        if start > end:

            print("No additional dates to collect.")

            continue

        start_date = start.strftime("%Y-%m-%d")
        end_date = end.strftime("%Y-%m-%d")

        print(
            f"Date range: {start_date} to {end_date}"
        )

        latitude, longitude = coordinates

        try:

            df = fetch_weather(
                city,
                latitude,
                longitude,
                start_date,
                end_date
            )

            if df.empty:

                failed_cities.append(city)

                print("No valid weather records received.")

            else:

                new_weather.append(df)

                print(f"Received records: {len(df)}")

                print(
                    "Latest received date:",
                    df["date"].max().date()
                )

        except Exception as error:

            failed_cities.append(city)

            print(f"Collection failed: {city}")
            print(error)

        time.sleep(2)


    # ======================================
    # VALIDATE COLLECTION
    # ======================================

    if failed_cities:

        raise RuntimeError(
            f"Collection incomplete: {failed_cities}. "
            "Existing weather dataset preserved."
        )

    if not new_weather:

        raise RuntimeError(
            "No new weather records received."
        )


    # ======================================
    # MERGE OLD AND NEW WEATHER DATA
    # ======================================

    new_df = pd.concat(
        new_weather,
        ignore_index=True
    )

    old_indexed = existing.set_index(
        ["city", "date"]
    )

    new_indexed = new_df.drop_duplicates(
        subset=["city", "date"],
        keep="last"
    ).set_index(["city", "date"])

    # Prefer new valid values while preserving
    # existing values when new values are missing.

    combined = new_indexed.combine_first(
        old_indexed
    ).reset_index()

    combined = combined[COLUMNS]

    combined = save_weather(combined)


    # ======================================
    # FINAL COLLECTION SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("WEATHER COLLECTION SUMMARY")
    print("=" * 65)

    print(f"Previous records: {previous_count}")
    print(f"Received records: {len(new_df)}")
    print(f"Final records: {len(combined)}")

    print(
        f"Net new records: "
        f"{len(combined) - previous_count}"
    )

    print(
        f"Total cities: "
        f"{combined['city'].nunique()}"
    )

    print("\nCity-wise weather freshness:")

    complete = combined.dropna(
        subset=WEATHER_COLUMNS
    )

    for city in CITIES:

        city_data = complete[
            complete["city"] == city
        ]

        if city_data.empty:

            print(f"{city}: No complete weather data")

            continue

        latest = city_data["date"].max()

        age = (
            pd.Timestamp(TODAY) - latest
        ).days

        print(
            f"{city}: {latest.date()} "
            f"| Data age: {age} days"
        )

    print("\nMissing values:")

    print(combined.isnull().sum())

    print(f"\nSaved file: {OUTPUT_FILE}")

    print("\nWEATHER COLLECTION COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
