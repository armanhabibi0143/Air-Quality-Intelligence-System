
from pathlib import Path
import argparse
import pandas as pd

from sqlalchemy import text
from cloud_database import get_cloud_engine


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_CITIES = {
    "Delhi", "Agra", "Jaipur", "Lucknow", "Mathura"
}

DATASETS = {
    "raw_pm25_history": {
        "file": RAW_DIR / "pm25_daily_history.csv",
        "keys": ["sensor_id", "date"],
        "columns": [
            "date", "station_id", "sensor_id",
            "station_name", "city", "parameter",
            "value", "unit", "percent_coverage",
            "has_flags"
        ]
    },
    "raw_weather_history": {
        "file": RAW_DIR / "weather_history.csv",
        "keys": ["city", "date"],
        "columns": [
            "city", "date",
            "temperature_mean",
            "temperature_max",
            "temperature_min",
            "humidity_mean",
            "rainfall",
            "wind_speed_mean",
            "wind_speed_max",
            "wind_direction",
            "surface_pressure",
            "latitude", "longitude"
        ]
    }
}


# ==========================================
# DATA VALIDATION
# ==========================================

def validate_dataset(df, config):

    if df.empty:
        raise ValueError("Historical dataset is empty.")

    missing = set(config["columns"]) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[config["columns"]].copy()

    df["date"] = pd.to_datetime(
        df["date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    for column in ["sensor_id", "station_id"]:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column], errors="raise"
            ).astype("int64")

    if df[config["keys"]].isna().any().any():
        raise ValueError("Missing historical record keys.")

    if df.duplicated(config["keys"]).any():
        raise ValueError("Duplicate historical records found.")

    cities = set(df["city"].dropna())

    missing_cities = EXPECTED_CITIES - cities

    if missing_cities:
        raise ValueError(
            f"Missing cities: {missing_cities}"
        )

    return df


# ==========================================
# LOAD LOCAL HISTORY
# ==========================================

def load_local(config):

    path = config["file"]

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    return validate_dataset(df, config)


# ==========================================
# DATABASE TABLE CHECK
# ==========================================

def table_exists(connection, table):

    result = connection.execute(
        text("SELECT to_regclass(:name)"),
        {"name": f"public.{table}"}
    ).scalar()

    return result is not None


# ==========================================
# LOAD CLOUD HISTORY
# ==========================================

def load_cloud(connection, table, config):

    if not table_exists(connection, table):
        raise RuntimeError(
            f"Cloud history table missing: {table}"
        )

    df = pd.read_sql_query(
        text(f'SELECT * FROM public."{table}"'),
        connection
    )

    return validate_dataset(df, config)


# ==========================================
# MERGE HISTORICAL RECORDS
# ==========================================

def merge_history(old, new, config):

    keys = config["keys"]

    old_indexed = old.set_index(keys)
    new_indexed = new.set_index(keys)

    # New valid values take priority.
    # Missing values preserve previous observations.

    combined = new_indexed.combine_first(
        old_indexed
    ).reset_index()

    combined = validate_dataset(
        combined, config
    )

    old_keys = pd.MultiIndex.from_frame(
        old[keys]
    )

    combined_keys = pd.MultiIndex.from_frame(
        combined[keys]
    )

    if not old_keys.isin(combined_keys).all():
        raise RuntimeError(
            "Historical record loss detected."
        )

    return combined


# ==========================================
# SAFE LOCAL SAVE
# ==========================================

def save_local(df, config):

    path = config["file"]

    temporary = path.with_suffix(".tmp")

    df = df.sort_values(config["keys"])

    df.to_csv(temporary, index=False)

    temporary.replace(path)


# ==========================================
# CLOUD HISTORY SAVE
# ==========================================

def save_cloud(engine, initialize=False):

    local_data = {
        table: load_local(config)
        for table, config in DATASETS.items()
    }

    with engine.begin() as connection:

        connection.execute(
            text(
                "SELECT pg_advisory_xact_lock(71412319)"
            )
        )

        for table, config in DATASETS.items():

            local = local_data[table]

            exists = table_exists(
                connection, table
            )

            if exists:

                old = load_cloud(
                    connection, table, config
                )

                combined = merge_history(
                    old, local, config
                )

                previous_count = len(old)

            elif initialize:

                combined = local
                previous_count = 0

            else:

                raise RuntimeError(
                    f"{table} not initialized. "
                    "Run initialize first."
                )

            combined.to_sql(
                table,
                connection,
                schema="public",
                if_exists="replace",
                index=False,
                chunksize=500
            )

            key_columns = ", ".join(
                f'"{key}"'
                for key in config["keys"]
            )

            connection.execute(
                text(
                    f'CREATE UNIQUE INDEX '
                    f'"ux_{table}" '
                    f'ON public."{table}" '
                    f'({key_columns})'
                )
            )

            actual_count = connection.execute(
                text(
                    f'SELECT COUNT(*) '
                    f'FROM public."{table}"'
                )
            ).scalar_one()

            if actual_count != len(combined):
                raise RuntimeError(
                    f"Record count mismatch: {table}"
                )

            if actual_count < previous_count:
                raise RuntimeError(
                    f"Historical data loss: {table}"
                )

            print(f"\nTable: {table}")
            print(f"Previous records: {previous_count}")
            print(f"Final records: {actual_count}")
            print(
                f"Latest date: {combined['date'].max()}"
            )

    print("\nCLOUD HISTORY SAVED SUCCESSFULLY")


# ==========================================
# RESTORE CLOUD HISTORY
# ==========================================

def restore_cloud(engine):

    restored = {}

    with engine.begin() as connection:

        connection.execute(
            text(
                "SELECT pg_advisory_xact_lock(71412319)"
            )
        )

        for table, config in DATASETS.items():

            cloud = load_cloud(
                connection, table, config
            )

            if config["file"].exists():

                local = load_local(config)

                # Prefer cloud values on overlapping keys.
                # Preserve local-only historical records.

                cloud = merge_history(
                    local, cloud, config
                )

            restored[table] = cloud

    for table, df in restored.items():

        save_local(df, DATASETS[table])

        print(f"\nRestored: {table}")
        print(f"Records: {len(df)}")
        print(f"Latest date: {df['date'].max()}")

    print("\nHISTORICAL DATA RESTORED SUCCESSFULLY")


# ==========================================
# CLOUD HISTORY STATUS
# ==========================================

def show_status(engine):

    with engine.connect() as connection:

        for table, config in DATASETS.items():

            df = load_cloud(
                connection, table, config
            )

            print("\n" + "=" * 55)
            print(f"Table: {table}")
            print(f"Total records: {len(df)}")
            print(f"Earliest date: {df['date'].min()}")
            print(f"Latest date: {df['date'].max()}")

            print("\nCity-wise latest observations:")

            print(
                df.groupby("city")["date"].max()
            )


# ==========================================
# MAIN
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Permanent Historical Data Storage"
    )

    parser.add_argument(
        "action",
        choices=[
            "initialize",
            "restore",
            "save",
            "status"
        ]
    )

    args = parser.parse_args()

    print("=" * 60)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2")
    print("PERMANENT HISTORICAL DATA STORAGE")
    print("=" * 60)

    engine = get_cloud_engine()

    try:

        if args.action == "initialize":
            save_cloud(engine, initialize=True)

        elif args.action == "restore":
            restore_cloud(engine)

        elif args.action == "save":
            save_cloud(engine)

        elif args.action == "status":
            show_status(engine)

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
