
from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import argparse
import numpy as np
import pandas as pd

from sqlalchemy import text
from cloud_database import get_cloud_engine


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_FILE = ROOT / "reports/cloud_migration_report.csv"

REPORT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_CITIES = {
    "Delhi",
    "Agra",
    "Jaipur",
    "Lucknow",
    "Mathura"
}

VALID_METHODS = {
    "Persistence Baseline",
    "Original Model",
    "Optimized Model"
}

TABLES = {
    "monitoring_stations":
        ROOT / "data/raw/openaq_locations.csv",

    "daily_measurements":
        ROOT / "data/processed/daily_measurements.csv",

    "weather_history":
        ROOT / "data/processed/clean_weather.csv",

    "pollution_weather":
        ROOT / "data/processed/pollution_weather_merged.csv",

    "ml_features":
        ROOT / "data/processed/features_v2.csv",

    "pm25_predictions":
        ROOT / "reports/next_day_predictions_v2.csv",

    "model_performance":
        ROOT / "reports/optimized_model_metrics_v2.csv",

    "city_prediction_summary":
        ROOT / "reports/city_prediction_summary_v2.csv",

    "hybrid_prediction_coverage":
        ROOT / "reports/hybrid_prediction_coverage_v2.csv"
}

DATE_COLUMNS = [
    "date",
    "target_date",
    "prediction_date",
    "last_observed_date",
    "latest_observation",
    "oldest_observation"
]

REQUIRED_COLUMNS = {
    "monitoring_stations": [
        "id", "matched_city"
    ],

    "daily_measurements": [
        "station_id", "city", "date", "pm25"
    ],

    "weather_history": [
        "city", "date",
        "temperature_mean",
        "humidity_mean",
        "rainfall",
        "wind_speed_mean"
    ],

    "pollution_weather": [
        "station_id", "city", "date", "pm25"
    ],

    "ml_features": [
        "station_id", "city", "target_date"
    ],

    "pm25_predictions": [
        "station_id",
        "city",
        "last_observed_date",
        "prediction_date",
        "last_observed_pm25",
        "optimized_prediction",
        "baseline_prediction",
        "predicted_pm25",
        "model_name",
        "recommended_method",
        "unit",
        "predicted_change",
        "data_age_days",
        "forecast_status",
        "training_overlap",
        "prediction_method",
        "model_eligible",
        "fallback_reason"
    ],

    "city_prediction_summary": [
        "city", "prediction_date",
        "forecast_status", "recommended_method"
    ],

    "hybrid_prediction_coverage": [
        "city"
    ]
}

UNIQUE_KEYS = {
    "monitoring_stations": ["id"],
    "daily_measurements": ["station_id", "date"],
    "weather_history": ["city", "date"],
    "pollution_weather": ["station_id", "date"],
    "ml_features": ["station_id", "target_date"],
    "pm25_predictions": ["station_id"],
    "city_prediction_summary": [
        "city", "prediction_date",
        "forecast_status", "recommended_method"
    ],
    "hybrid_prediction_coverage": ["city"]
}

HISTORICAL_TABLES = {
    "monitoring_stations",
    "daily_measurements",
    "weather_history",
    "pollution_weather"
}

CITY_COVERAGE_TABLES = {
    "daily_measurements",
    "weather_history",
    "pollution_weather",
    "pm25_predictions",
    "city_prediction_summary",
    "hybrid_prediction_coverage"
}

INDEX_CONFIG = {
    "daily_measurements": [
        ["city", "date"],
        ["station_id", "date"]
    ],

    "weather_history": [
        ["city", "date"]
    ],

    "pollution_weather": [
        ["city", "date"],
        ["station_id", "date"]
    ],

    "ml_features": [
        ["station_id", "target_date"]
    ],

    "pm25_predictions": [
        ["city", "prediction_date"],
        ["station_id", "prediction_date"],
        ["forecast_status"],
        ["prediction_method"]
    ],

    "city_prediction_summary": [
        ["city", "prediction_date"]
    ],

    "hybrid_prediction_coverage": [
        ["city"]
    ]
}


# ==========================================
# BOOLEAN VALIDATION
# ==========================================

def parse_boolean(series, column):

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False
    }

    normalized = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    converted = normalized.map(mapping)

    if converted.isna().any():
        raise ValueError(
            f"Invalid boolean values: {column}"
        )

    return converted.astype(bool)


# ==========================================
# LOAD CSV FILE
# ==========================================

def load_csv(file_path):

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError(
            f"Empty dataset: {file_path.name}"
        )

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    if df.columns.duplicated().any():
        raise ValueError(
            f"Duplicate columns: {file_path.name}"
        )

    for column in DATE_COLUMNS:

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="raise"
            ).dt.date

    if "station_id" in df.columns:

        df["station_id"] = (
            df["station_id"].astype("string")
        )

    return df


# ==========================================
# VALIDATE HYBRID PREDICTIONS
# ==========================================

def validate_predictions(df):

    for column in [
        "model_eligible",
        "training_overlap"
    ]:

        df[column] = parse_boolean(
            df[column], column
        )

    required_values = [
        "station_id",
        "city",
        "last_observed_date",
        "prediction_date",
        "last_observed_pm25",
        "baseline_prediction",
        "predicted_pm25",
        "prediction_method",
        "forecast_status",
        "recommended_method"
    ]

    if df[required_values].isna().any().any():
        raise ValueError(
            "Missing mandatory prediction values."
        )

    for column in [
        "predicted_pm25",
        "last_observed_pm25",
        "baseline_prediction"
    ]:

        values = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values: {column}"
            )

        if (values < 0).any():
            raise ValueError(
                f"Negative PM2.5 values: {column}"
            )

        df[column] = values

    if not df["prediction_method"].isin(
        VALID_METHODS
    ).all():

        raise ValueError(
            "Invalid prediction method."
        )

    ineligible = df[~df["model_eligible"]]

    if not ineligible["prediction_method"].eq(
        "Persistence Baseline"
    ).all():

        raise ValueError(
            "Ineligible station has ML prediction."
        )

    baseline = df[
        df["prediction_method"]
        == "Persistence Baseline"
    ]

    if not np.allclose(
        baseline["predicted_pm25"],
        baseline["last_observed_pm25"],
        rtol=0,
        atol=0.01
    ):

        raise ValueError(
            "Persistence prediction mismatch."
        )

    observed = pd.to_datetime(
        df["last_observed_date"]
    )

    predicted = pd.to_datetime(
        df["prediction_date"]
    )

    if not (
        predicted - observed
    ).eq(pd.Timedelta(days=1)).all():

        raise ValueError(
            "Invalid next-day prediction dates."
        )

    today = pd.Timestamp(
        datetime.now(
            ZoneInfo("Asia/Kolkata")
        ).date()
    )

    if (observed > today).any():
        raise ValueError(
            "Future observation dates detected."
        )

    latest = observed.max()

    age = (today - latest).days

    print(f"Latest observation age: {age} days")

    if age > 2:
        print(
            "WARNING: Latest observations are stale."
        )

    print("\nPrediction method distribution:")

    print(
        df["prediction_method"].value_counts()
    )


# ==========================================
# VALIDATE ALL DATASETS
# ==========================================

def validate_dataset(table_name, df):

    required = REQUIRED_COLUMNS.get(
        table_name, []
    )

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"{table_name}: Missing columns: "
            f"{sorted(missing)}"
        )

    keys = UNIQUE_KEYS.get(table_name)

    if keys:

        if df[keys].isna().any().any():
            raise ValueError(
                f"{table_name}: Missing record keys."
            )

        if df.duplicated(keys).any():
            raise ValueError(
                f"{table_name}: Duplicate record keys."
            )

    if table_name in CITY_COVERAGE_TABLES:

        cities = set(df["city"].dropna())

        missing_cities = EXPECTED_CITIES - cities

        if missing_cities:
            raise ValueError(
                f"{table_name}: Missing cities: "
                f"{sorted(missing_cities)}"
            )

    if table_name == "pm25_predictions":
        validate_predictions(df)

    print(
        f"VALIDATED: {table_name} | "
        f"{len(df)} records"
    )

    return df


# ==========================================
# DATABASE SCHEMA INSPECTION
# ==========================================

def get_database_schema(connection, table_name):

    rows = connection.execute(

        text("""
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
            AND table_name = :table_name
            ORDER BY ordinal_position
        """),

        {"table_name": table_name}

    ).fetchall()

    return dict(rows)


def validate_database_schema(
    connection,
    table_name,
    df
):

    schema = get_database_schema(
        connection, table_name
    )

    if not schema:
        raise RuntimeError(
            f"Database table missing: {table_name}"
        )

    database_columns = set(schema)
    csv_columns = set(df.columns)

    missing = database_columns - csv_columns
    unexpected = csv_columns - database_columns

    if missing or unexpected:

        raise RuntimeError(
            f"Schema mismatch: {table_name}. "
            f"Missing CSV columns: {sorted(missing)}. "
            f"Unexpected CSV columns: "
            f"{sorted(unexpected)}."
        )

    if table_name == "pm25_predictions":

        for column in [
            "model_eligible",
            "training_overlap"
        ]:

            if schema.get(column) != "boolean":
                raise RuntimeError(
                    f"Invalid database type: {column}. "
                    "Expected boolean."
                )

    return schema


# ==========================================
# HISTORICAL DATA LOSS PROTECTION
# ==========================================

def normalize_keys(df, keys):

    result = df[keys].copy()

    for column in keys:

        if column in DATE_COLUMNS:

            result[column] = pd.to_datetime(
                result[column],
                errors="raise"
            ).dt.strftime("%Y-%m-%d")

        else:

            result[column] = (
                result[column]
                .astype("string")
                .str.strip()
            )

    return pd.MultiIndex.from_frame(result)


def validate_historical_records(
    connection,
    table_name,
    df
):

    if table_name not in HISTORICAL_TABLES:
        return

    keys = UNIQUE_KEYS[table_name]

    columns = ", ".join(
        f'"{column}"' for column in keys
    )

    existing = pd.read_sql_query(

        text(
            f'SELECT {columns} '
            f'FROM public."{table_name}"'
        ),

        connection

    )

    if existing.empty:
        return

    old_keys = normalize_keys(existing, keys)
    new_keys = normalize_keys(df, keys)

    missing_keys = ~old_keys.isin(new_keys)

    if missing_keys.any():

        raise RuntimeError(
            f"Historical record loss detected: "
            f"{table_name}. "
            f"Missing records: {missing_keys.sum()}"
        )

    print(
        f"HISTORY PROTECTED: {table_name} | "
        f"{len(existing)} existing records"
    )


# ==========================================
# CREATE PIPELINE LOG TABLE
# ==========================================

def create_log_table(connection):

    connection.execute(text("""

        CREATE TABLE IF NOT EXISTS pipeline_logs (

            log_id BIGSERIAL PRIMARY KEY,

            pipeline_name VARCHAR(150),

            status VARCHAR(30),

            records_processed BIGINT,

            message TEXT,

            created_at TIMESTAMPTZ
                DEFAULT CURRENT_TIMESTAMP

        )

    """))


# ==========================================
# SAFE DATABASE UPLOAD
# ==========================================

def upload_table(connection, table_name, df):

    print("\n" + "-" * 60)
    print(f"Uploading: {table_name}")
    print(f"CSV Records: {len(df)}")

    previous_schema = validate_database_schema(
        connection, table_name, df
    )

    previous_count = connection.execute(

        text(
            f'SELECT COUNT(*) '
            f'FROM public."{table_name}"'
        )

    ).scalar_one()

    # Preserve the existing database table.
    # Never use if_exists="replace".
    # DELETE and INSERT run in one transaction.

    connection.execute(

        text(
            f'DELETE FROM public."{table_name}"'
        )

    )

    df.to_sql(

        name=table_name,

        con=connection,

        schema="public",

        if_exists="append",

        index=False,

        chunksize=500

    )

    database_count = connection.execute(

        text(
            f'SELECT COUNT(*) '
            f'FROM public."{table_name}"'
        )

    ).scalar_one()

    if database_count != len(df):
        raise RuntimeError(
            f"Row count mismatch: {table_name}"
        )

    current_schema = get_database_schema(
        connection, table_name
    )

    if current_schema != previous_schema:
        raise RuntimeError(
            f"Database schema changed: {table_name}"
        )

    print(f"Previous Records: {previous_count}")
    print(f"Database Records: {database_count}")
    print("Schema: PROTECTED")
    print("Status: SUCCESS")

    return {
        "table_name": table_name,
        "previous_records": previous_count,
        "csv_records": len(df),
        "database_records": database_count,
        "schema_protected": True,
        "status": "SUCCESS"
    }


# ==========================================
# CREATE DATABASE INDEXES
# ==========================================

def create_indexes(connection):

    print("\nVerifying database indexes...")

    for table_name, column_groups in (
        INDEX_CONFIG.items()
    ):

        for columns in column_groups:

            index_name = (
                f"idx_{table_name}_"
                + "_".join(columns)
            )

            column_names = ", ".join(
                f'"{column}"'
                for column in columns
            )

            connection.execute(text(

                f'CREATE INDEX IF NOT EXISTS '
                f'"{index_name}" '
                f'ON public."{table_name}" '
                f'({column_names})'

            ))


# ==========================================
# MAIN MIGRATION
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate without modifying database"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2")
    print("PROTECTED CLOUD DATABASE MIGRATION")
    print("=" * 65)

    if args.dry_run:
        print("MODE: DRY RUN - NO DATABASE WRITES")

    engine = None
    results = []

    try:

        datasets = {}

        for table_name, file_path in TABLES.items():

            df = load_csv(file_path)

            datasets[table_name] = validate_dataset(
                table_name, df
            )

        engine = get_cloud_engine()

        with engine.begin() as connection:

            if args.dry_run:

                connection.execute(
                    text("SET TRANSACTION READ ONLY")
                )

            else:

                connection.execute(text(
                    "SELECT pg_advisory_xact_lock(71412320)"
                ))

                # Prevent concurrent table modifications
                # while allowing normal dashboard reads.

                for table_name in sorted(TABLES):

                    connection.execute(text(
                        f'LOCK TABLE public."{table_name}" '
                        'IN SHARE ROW EXCLUSIVE MODE'
                    ))

            # Validate all tables before any data changes.

            for table_name, df in datasets.items():

                validate_database_schema(
                    connection, table_name, df
                )

                validate_historical_records(
                    connection, table_name, df
                )

                print(
                    f"SCHEMA VERIFIED: {table_name}"
                )

            if args.dry_run:

                print("\n" + "=" * 65)
                print("DRY RUN VALIDATION PASSED")
                print("NO DATABASE DATA WAS MODIFIED")
                print("=" * 65)

                return

            create_log_table(connection)

            for table_name, df in datasets.items():

                result = upload_table(
                    connection, table_name, df
                )

                results.append(result)

            create_indexes(connection)

            total_records = sum(
                row["database_records"]
                for row in results
            )

            connection.execute(

                text("""
                    INSERT INTO pipeline_logs (
                        pipeline_name,
                        status,
                        records_processed,
                        message
                    )
                    VALUES (
                        :pipeline_name,
                        :status,
                        :records_processed,
                        :message
                    )
                """),

                {
                    "pipeline_name":
                        "protected_cloud_migration",

                    "status": "SUCCESS",

                    "records_processed":
                        total_records,

                    "message":
                        "All datasets uploaded "
                        "with schema protection"
                }

            )

        report = pd.DataFrame(results)

        report["migration_time"] = (
            datetime.now(timezone.utc).isoformat()
        )

        try:

            temporary = REPORT_FILE.with_suffix(".tmp")

            report.to_csv(
                temporary, index=False
            )

            temporary.replace(REPORT_FILE)

        except OSError:

            print(
                "WARNING: Database committed, "
                "but local report could not be saved."
            )

        print("\n" + "=" * 65)
        print("PROTECTED MIGRATION COMPLETED")
        print("=" * 65)

        print(report.to_string(index=False))

        print(f"\nDataset Tables: {len(results)}")
        print(f"Total Records: {total_records}")

        print("Database Schema: PROTECTED")

    except Exception as error:

        print("\n" + "=" * 65)
        print("MIGRATION BLOCKED")
        print("=" * 65)

        print(f"Error Type: {type(error).__name__}")

        if isinstance(
            error,
            (ValueError, RuntimeError, FileNotFoundError)
        ):

            print(f"Reason: {error}")

        else:

            print(
                "Check database connection, permissions, "
                "column types and storage limits."
            )

        print(
            "Uncommitted database changes "
            "have been rolled back."
        )

        raise SystemExit(1) from None

    finally:

        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    main()
