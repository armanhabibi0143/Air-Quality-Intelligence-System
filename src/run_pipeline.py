
from pathlib import Path
from datetime import datetime, timezone

import subprocess
import shlex
import sys
import logging
import time
import argparse

import pandas as pd
import numpy as np

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = ROOT / "logs"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

for directory in [LOG_DIR, REPORT_DIR, MODEL_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RUN_ID = datetime.now(timezone.utc).strftime(
    "%Y%m%d_%H%M%S_%f"
)

LOG_FILE = LOG_DIR / f"pipeline_{RUN_ID}.log"

REPORT_FILE = (
    REPORT_DIR / "pipeline_execution_report.csv"
)

PREDICTION_FILE = (
    REPORT_DIR / "next_day_predictions_v2.csv"
)

# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_FILE,
            encoding="utf-8"
        ),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger("air_quality_pipeline")

# ==========================================
# DATA COLLECTION STEPS
# ==========================================

COLLECTION_STEPS = [

    (
        "Latest Pollution Data Collection",
        "src/collect_history.py"
    ),

    (
        "Pollution Data Cleaning",
        "src/clean_data.py"
    ),

    (
        "Latest Weather Data Collection",
        "src/collect_weather.py"
    ),

    (
        "Pollution and Weather Integration",
        "src/merge_weather.py"
    )

]

# ==========================================
# FEATURE ENGINEERING
# ==========================================

FEATURE_STEPS = [

    (
        "Advanced Feature Engineering",
        "src/features_v2.py"
    )

]

# ==========================================
# MODEL PREPARATION
# ==========================================

MODEL_STEPS = [

    (
        "Machine Learning Model Training",
        "src/train_v2.py"
    ),

    (
        "Model Hyperparameter Optimization",
        "src/tune_model_v2.py"
    )

]

# ==========================================
# PREDICTION AND MONITORING
# ==========================================

PREDICTION_STEPS = [

    (
        "Hybrid PM2.5 Prediction",
        "src/predict_v2.py"
    ),

    (
        "Hybrid Prediction Validation",
        None
    ),

    (
        "Model Monitoring and Data Drift",
        "src/monitor_model.py"
    )

]

# ==========================================
# CLOUD UPLOAD STEPS
# ==========================================

CLOUD_STEPS = [

    (
        "Cloud Database Connection",
        "src/cloud_database.py"
    ),

    (
        "Cloud Database Migration",
        "src/migrate_cloud_data.py"
    ),

    (
        "Cloud Monitoring Upload",
        "src/upload_monitoring.py"
    )

]

# ==========================================
# MODEL AVAILABILITY
# ==========================================

def models_available():

    required_models = [

        MODEL_DIR / "pm25_model_v2.pkl",

        MODEL_DIR / "pm25_model_optimized_v2.pkl"

    ]

    return all(
        path.is_file() and path.stat().st_size > 0
        for path in required_models
    )


# ==========================================
# BUILD PIPELINE
# ==========================================

def build_pipeline(args):

    steps = []

    if not args.skip_collection:

        if args.upload or args.cloud_history:
            steps.append((
                "Restore Permanent Historical Data",
                "src/history_storage.py restore"
            ))

        steps.extend(COLLECTION_STEPS)

    else:

        logger.warning(
            "Collection skipped. Using stored datasets."
        )

    steps.extend(FEATURE_STEPS)

    if args.retrain or not models_available():

        logger.info(
            "Model training and optimization required."
        )

        steps.extend(MODEL_STEPS)

    else:

        logger.info(
            "Existing trained models will be reused."
        )

    steps.extend(PREDICTION_STEPS)

    if args.upload:

        steps.append((
            "Protected Database Dry Run",
            "src/migrate_cloud_data.py --dry-run"
        ))

        if not args.skip_collection:
            steps.append((
                "Save Permanent Historical Data",
                "src/history_storage.py save"
            ))

        steps.extend(CLOUD_STEPS)

    else:

        logger.info(
            "Cloud upload disabled."
        )

    return steps


# ==========================================
# VALIDATE PIPELINE FILES
# ==========================================

def validate_files(steps):

    for name, script in steps:

        if script is None:
            continue

        script_path = ROOT / shlex.split(script)[0]

        if not script_path.is_file():

            raise FileNotFoundError(
                f"Missing script: {script}"
            )

        logger.info(f"Verified: {script}")


# ==========================================
# HYBRID PREDICTION VALIDATION
# ==========================================

def validate_hybrid_predictions():

    logger.info(
        "Validating hybrid prediction reports..."
    )

    required_files = [

        PREDICTION_FILE,

        REPORT_DIR / "city_prediction_summary_v2.csv",

        REPORT_DIR / "hybrid_prediction_coverage_v2.csv"

    ]

    for file in required_files:

        if not file.is_file():

            raise FileNotFoundError(
                f"Missing report: {file.name}"
            )

        if pd.read_csv(file).empty:

            raise ValueError(
                f"Empty report: {file.name}"
            )

    predictions = pd.read_csv(
        PREDICTION_FILE,
        dtype={"station_id": "string"}
    )

    required_columns = {

        "station_id",
        "city",
        "last_observed_date",
        "prediction_date",
        "last_observed_pm25",
        "predicted_pm25",
        "prediction_method",
        "model_eligible",
        "fallback_reason",
        "forecast_status",
        "training_overlap"

    }

    missing_columns = (
        required_columns - set(predictions.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing hybrid columns: "
            f"{sorted(missing_columns)}"
        )

    mandatory_columns = (
        required_columns - {"fallback_reason"}
    )

    if predictions[
        sorted(mandatory_columns)
    ].isna().any().any():

        raise ValueError(
            "Missing mandatory prediction values."
        )

    if predictions["station_id"].duplicated().any():

        raise ValueError(
            "Duplicate station predictions detected."
        )

    pm25 = pd.to_numeric(
        predictions["predicted_pm25"],
        errors="coerce"
    )

    if (
        pm25.isna().any()
        or not np.isfinite(pm25).all()
        or (pm25 < 0).any()
    ):

        raise ValueError(
            "Invalid PM2.5 prediction values."
        )

    observed_dates = pd.to_datetime(
        predictions["last_observed_date"],
        errors="raise"
    ).dt.normalize()

    prediction_dates = pd.to_datetime(
        predictions["prediction_date"],
        errors="raise"
    ).dt.normalize()

    today = (
        pd.Timestamp.now(tz="Asia/Kolkata")
        .normalize()
        .tz_localize(None)
    )

    if (observed_dates > today).any():

        raise ValueError(
            "Future observation dates detected."
        )

    if not (
        prediction_dates
        == observed_dates + pd.Timedelta(days=1)
    ).all():

        raise ValueError(
            "Invalid next-day prediction dates."
        )

    expected_cities = {

        "agra",
        "delhi",
        "jaipur",
        "lucknow",
        "mathura"

    }

    available_cities = set(
        predictions["city"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    missing_cities = (
        expected_cities - available_cities
    )

    if missing_cities:

        raise ValueError(
            f"Missing city coverage: "
            f"{sorted(missing_cities)}"
        )

    allowed_methods = {

        "Persistence Baseline",
        "Original Model",
        "Optimized Model"

    }

    if not predictions[
        "prediction_method"
    ].isin(allowed_methods).all():

        raise ValueError(
            "Unknown prediction method detected."
        )

    boolean_columns = {}

    for column in [
        "model_eligible",
        "training_overlap"
    ]:

        values = (
            predictions[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        if not values.isin(
            ["true", "false", "1", "0"]
        ).all():

            raise ValueError(
                f"Invalid boolean values: {column}"
            )

        boolean_columns[column] = values.isin(
            ["true", "1"]
        )

    eligible = boolean_columns["model_eligible"]

    overlap = boolean_columns["training_overlap"]

    baseline = predictions[
        "prediction_method"
    ].eq("Persistence Baseline")

    if ((~eligible) & (~baseline)).any():

        raise ValueError(
            "Ineligible stations cannot use ML predictions."
        )

    fresh = (
        (prediction_dates >= today)
        & (~overlap)
    )

    latest_observation = observed_dates.max()

    data_age = (
        today - latest_observation
    ).days

    logger.info(
        f"Total Predictions: {len(predictions)}"
    )

    logger.info(
        f"Cities Covered: {len(available_cities)}"
    )

    logger.info(
        f"Model Eligible: {int(eligible.sum())}"
    )

    logger.info(
        f"Baseline Predictions: {int(baseline.sum())}"
    )

    logger.info(
        f"ML Predictions: {int((~baseline).sum())}"
    )

    logger.info(
        f"Current Forecasts: {int(fresh.sum())}"
    )

    logger.info(
        f"Latest Observation: "
        f"{latest_observation.date()}"
    )

    logger.info(
        f"Latest Data Age: {data_age} days"
    )

    if not fresh.any():

        logger.warning(
            "No current forecasts available. "
            "Stored predictions are historical "
            "or training-period estimates."
        )

    if data_age > 2:

        logger.warning(
            "Latest observations are more than "
            "two days old."
        )

    print("\nCity-wise Prediction Coverage:")

    print(
        predictions.groupby("city")
        .size()
        .to_string()
    )

    print("\nPrediction Methods:")

    print(
        predictions["prediction_method"]
        .value_counts()
        .to_string()
    )

    logger.info(
        "HYBRID PREDICTION VALIDATION PASSED"
    )


# ==========================================
# EXECUTE INDIVIDUAL STEP
# ==========================================

def run_step(step_name, script):

    start_time = time.perf_counter()

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    logger.info("=" * 65)
    logger.info(f"STARTING: {step_name}")
    logger.info("=" * 65)

    status = "SUCCESS"
    return_code = 0

    try:

        if script is None:

            validate_hybrid_predictions()

        else:

            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / shlex.split(script)[0]),
                    *shlex.split(script)[1:]
                ],
                cwd=ROOT,
                check=False
            )

            return_code = result.returncode

            if return_code != 0:

                status = "FAILED"

    except Exception as error:

        status = "FAILED"
        return_code = 1

        logger.error(
            f"Execution error: "
            f"{type(error).__name__}: {error}"
        )

    duration = round(
        time.perf_counter() - start_time,
        2
    )

    logger.info(f"Status: {status}")

    logger.info(
        f"Duration: {duration} seconds"
    )

    return {

        "run_id": RUN_ID,

        "step": step_name,

        "script": script or "Internal Validation",

        "status": status,

        "return_code": return_code,

        "duration_seconds": duration,

        "started_at": started_at,

        "completed_at": datetime.now(
            timezone.utc
        ).isoformat()

    }


# ==========================================
# SAVE PIPELINE REPORT
# ==========================================

def save_report(result):

    report = pd.DataFrame([result])

    write_header = (
        not REPORT_FILE.exists()
        or REPORT_FILE.stat().st_size == 0
    )

    report.to_csv(
        REPORT_FILE,
        mode="a",
        header=write_header,
        index=False
    )


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Air Quality Intelligence "
            "Automated Pipeline"
        )
    )

    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload validated cloud datasets"
    )

    parser.add_argument(
        "--skip-collection",
        action="store_true",
        help="Use existing local datasets"
    )

    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Retrain and optimize models"
    )

    parser.add_argument(
        "--cloud-history",
        action="store_true",
        help="Restore cloud history before collection"
    )

    args = parser.parse_args()

    if args.upload and args.skip_collection:
        parser.error(
            "Cloud upload requires full collection. "
            "Remove --skip-collection."
        )

    if args.cloud_history and args.skip_collection:
        parser.error(
            "Cloud history restore requires collection."
        )

    pipeline_start = time.perf_counter()

    logger.info("=" * 65)

    logger.info(
        "AIR QUALITY INTELLIGENCE SYSTEM V2.0"
    )

    logger.info(
        "AUTOMATED FRESH DATA PIPELINE"
    )

    logger.info("=" * 65)

    logger.info(f"Run ID: {RUN_ID}")

    steps = build_pipeline(args)

    try:

        validate_files(steps)

    except Exception as error:

        logger.error(str(error))

        sys.exit(1)

    logger.info(
        f"Total Planned Steps: {len(steps)}"
    )

    results = []

    for index, (step_name, script) in enumerate(
        steps,
        start=1
    ):

        logger.info(
            f"STEP {index}/{len(steps)}"
        )

        result = run_step(
            step_name,
            script
        )

        results.append(result)

        save_report(result)

        if result["status"] == "FAILED":

            logger.error(
                f"Pipeline stopped at: {step_name}"
            )

            break

    report = pd.DataFrame(results)

    successful = int(
        (report["status"] == "SUCCESS").sum()
    )

    failed = int(
        (report["status"] == "FAILED").sum()
    )

    total_duration = round(
        time.perf_counter() - pipeline_start,
        2
    )

    logger.info("=" * 65)

    logger.info(
        "PIPELINE EXECUTION SUMMARY"
    )

    logger.info("=" * 65)

    print(
        report[
            [
                "step",
                "status",
                "duration_seconds"
            ]
        ].to_string(index=False)
    )

    logger.info(
        f"Successful Steps: {successful}"
    )

    logger.info(
        f"Failed Steps: {failed}"
    )

    logger.info(
        f"Total Duration: {total_duration}s"
    )

    logger.info(f"Log File: {LOG_FILE}")

    logger.info(f"Report File: {REPORT_FILE}")

    if failed == 0:

        logger.info(
            "AUTOMATED PIPELINE "
            "COMPLETED SUCCESSFULLY"
        )

    else:

        logger.error(
            "PIPELINE EXECUTION FAILED"
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
