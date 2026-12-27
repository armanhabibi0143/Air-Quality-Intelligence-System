
from pathlib import Path
import argparse

import pandas as pd

from sqlalchemy import text
from cloud_database import get_cloud_engine


# ==========================================================
# PROJECT CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"

TABLES = {
    "data_drift":
        REPORT_DIR / "data_drift_report_v2.csv",

    "model_monitoring":
        REPORT_DIR / "model_monitoring_v2.csv",

    "monitoring_summary":
        REPORT_DIR / "monitoring_summary_v2.csv"
}

DATE_COLUMNS = [
    "evaluation_start",
    "evaluation_end",
    "latest_observation"
]


# ==========================================================
# LOAD AND VALIDATE REPORTS
# ==========================================================

def load_reports():

    datasets = {}

    for table_name, file_path in TABLES.items():

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing report: {file_path.name}"
            )

        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(
                f"Empty report: {file_path.name}"
            )

        df.columns = df.columns.str.strip()

        if df.columns.duplicated().any():
            raise ValueError(
                f"Duplicate columns: {table_name}"
            )

        if df.duplicated().any():
            raise ValueError(
                f"Duplicate records: {table_name}"
            )

        for column in DATE_COLUMNS:

            if column in df.columns:

                df[column] = pd.to_datetime(
                    df[column],
                    errors="raise"
                ).dt.date

        if "monitoring_time" in df.columns:

            df["monitoring_time"] = pd.to_datetime(
                df["monitoring_time"],
                utc=True,
                errors="raise"
            )

        if table_name == "monitoring_summary":

            if len(df) != 1:
                raise ValueError(
                    "Monitoring summary must contain one row."
                )

        datasets[table_name] = df

        print(
            f"VALIDATED: {table_name} | "
            f"{len(df)} records"
        )

    return datasets


# ==========================================================
# DATABASE SCHEMA VALIDATION
# ==========================================================

def get_database_schema(connection, table_name):

    rows = connection.execute(
        text("""
            SELECT
                column_name,
                data_type,
                udt_name,
                is_nullable,
                column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = :table_name
            ORDER BY ordinal_position
        """),
        {"table_name": table_name}
    ).fetchall()

    if not rows:
        raise RuntimeError(
            f"Required database table missing: {table_name}"
        )

    return [tuple(row) for row in rows]


def validate_database_schema(
    connection,
    table_name,
    df
):

    schema = get_database_schema(
        connection,
        table_name
    )

    database_columns = {
        row[0] for row in schema
    }

    csv_columns = set(df.columns)

    missing = database_columns - csv_columns
    unexpected = csv_columns - database_columns

    if missing or unexpected:

        raise ValueError(
            f"Schema mismatch: {table_name} | "
            f"Missing columns: {sorted(missing)} | "
            f"Unexpected columns: {sorted(unexpected)}"
        )

    print(f"SCHEMA VERIFIED: {table_name}")

    return schema


# ==========================================================
# PROTECTED TABLE UPLOAD
# ==========================================================

def upload_table(
    connection,
    table_name,
    df,
    original_schema
):

    print("\n" + "-" * 60)
    print(f"Uploading: {table_name}")

    previous_count = connection.execute(
        text(
            f'SELECT COUNT(*) '
            f'FROM public."{table_name}"'
        )
    ).scalar_one()

    # Preserve the existing table definition,
    # indexes, permissions and constraints.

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

    final_count = connection.execute(
        text(
            f'SELECT COUNT(*) '
            f'FROM public."{table_name}"'
        )
    ).scalar_one()

    if final_count != len(df):

        raise RuntimeError(
            f"Row count mismatch: {table_name}"
        )

    final_schema = get_database_schema(
        connection,
        table_name
    )

    if final_schema != original_schema:

        raise RuntimeError(
            f"Database schema changed: {table_name}"
        )

    print(f"Previous Records: {previous_count}")
    print(f"CSV Records: {len(df)}")
    print(f"Database Records: {final_count}")
    print("Schema: PROTECTED")
    print("Status: SUCCESS")

    return final_count


# ==========================================================
# PIPELINE LOGGING
# ==========================================================

def write_pipeline_log(connection, total_records):

    connection.execute(
        text("""
            INSERT INTO public.pipeline_logs (
                pipeline_name,
                status,
                records_processed,
                message
            )
            VALUES (
                :name,
                :status,
                :records,
                :message
            )
        """),
        {
            "name": "protected_model_monitoring",
            "status": "SUCCESS",
            "records": total_records,
            "message": (
                "Monitoring reports uploaded "
                "with schema protection"
            )
        }
    )


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Protected cloud monitoring upload"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate reports without database writes"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2")
    print("PROTECTED CLOUD MODEL MONITORING")
    print("=" * 65)

    engine = None
    total_records = 0

    try:

        datasets = load_reports()

        engine = get_cloud_engine()

        with engine.begin() as connection:

            if args.dry_run:

                connection.execute(
                    text("SET TRANSACTION READ ONLY")
                )

                print("\nMODE: DRY RUN")

            else:

                connection.execute(
                    text(
                        "SELECT pg_advisory_xact_lock(71412323)"
                    )
                )

                for table_name in sorted(TABLES):

                    connection.execute(
                        text(
                            f'LOCK TABLE public."{table_name}" '
                            f'IN SHARE ROW EXCLUSIVE MODE'
                        )
                    )

            schemas = {}

            # Validate every table before any writes.

            for table_name, df in datasets.items():

                schemas[table_name] = (
                    validate_database_schema(
                        connection,
                        table_name,
                        df
                    )
                )

            if args.dry_run:

                print("\n" + "=" * 65)
                print("MONITORING DRY RUN VALIDATION PASSED")
                print("NO DATABASE DATA WAS MODIFIED")
                print("=" * 65)

                return

            for table_name, df in datasets.items():

                total_records += upload_table(
                    connection,
                    table_name,
                    df,
                    schemas[table_name]
                )

            write_pipeline_log(
                connection,
                total_records
            )

        print("\n" + "=" * 65)
        print("PROTECTED CLOUD MONITORING UPLOAD SUCCESSFUL")
        print("=" * 65)

        print(f"Tables Uploaded: {len(datasets)}")
        print(f"Total Records: {total_records}")
        print("Database Schema: PROTECTED")

    except Exception as error:

        print("\nMONITORING UPLOAD FAILED")
        print(f"Error Type: {type(error).__name__}")

        if isinstance(
            error,
            (ValueError, RuntimeError, FileNotFoundError)
        ):
            print(f"Reason: {error}")

        print("Uncommitted database changes rolled back.")

        raise SystemExit(1) from None

    finally:

        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    main()
