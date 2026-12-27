
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILE = ROOT / "models/pm25_model_optimized_v2.pkl"

ORIGINAL_MODEL_FILE = ROOT / "models/pm25_model_v2.pkl"

FEATURE_FILE = ROOT / "data/processed/prediction_features_v2.csv"

TRAINING_FILE = ROOT / "data/processed/features_v2.csv"

REPORT_DIR = ROOT / "reports"

PREDICTION_FILE = REPORT_DIR / "next_day_predictions_v2.csv"

CITY_SUMMARY_FILE = REPORT_DIR / "city_prediction_summary_v2.csv"

COVERAGE_FILE = REPORT_DIR / "hybrid_prediction_coverage_v2.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD OPTIMIZED MODEL
# ==========================================

def load_model():

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            "Optimized model not found. "
            "Run tune_model_v2.py first."
        )

    bundle = joblib.load(MODEL_FILE)

    print(f"Model: {bundle['model_name']}")
    print(f"Version: {bundle['version']}")
    print(f"Model Features: {len(bundle['features'])}")

    print(
        "Recommended Method:",
        bundle["recommended_method"]
    )

    return bundle


# ==========================================
# LOAD PREDICTION DATA
# ==========================================

def load_prediction_data():

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            "Prediction features not found."
        )

    df = pd.read_csv(FEATURE_FILE)

    if df.empty:

        raise ValueError(
            "Prediction dataset is empty."
        )

    required_columns = [
        "station_id",
        "city",
        "date",
        "target_date",
        "pm25"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isna().any().any():

        raise ValueError(
            "Missing station, date or PM2.5 information."
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.normalize()

    df["target_date"] = pd.to_datetime(
        df["target_date"],
        errors="raise"
    ).dt.normalize()

    for column in ["station_id", "city", "season"]:

        if column in df.columns:

            df[column] = df[column].astype("string").astype(object)

    df["pm25"] = pd.to_numeric(
        df["pm25"],
        errors="raise"
    )

    valid_pm25 = (
        np.isfinite(df["pm25"])
        & (df["pm25"] >= 0)
    )

    if not valid_pm25.all():

        raise ValueError(
            "Invalid observed PM2.5 values found."
        )

    if df["station_id"].duplicated().any():

        raise ValueError(
            "Multiple prediction rows for a station."
        )

    if not (
        df["target_date"]
        == df["date"] + pd.Timedelta(days=1)
    ).all():

        raise ValueError(
            "Invalid prediction dates."
        )

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).normalize().tz_localize(None)

    if (df["date"] > today).any():

        raise ValueError(
            "Future observation dates found."
        )

    df = df.reset_index(drop=True)

    print(f"\nPrediction Records: {len(df)}")
    print(f"Total Cities: {df['city'].nunique()}")
    print(f"Total Stations: {df['station_id'].nunique()}")

    return df


# ==========================================
# VALIDATE MODEL FEATURES
# ==========================================

def get_feature_eligibility(df, features):

    missing_columns = [
        column for column in features
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing model feature columns: {missing_columns}"
        )

    feature_data = df[features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    eligible = feature_data.notna().all(axis=1)

    return eligible


# ==========================================
# ORIGINAL MODEL REFITTING
# ==========================================

def get_original_predictions(df, optimized_bundle):

    if not ORIGINAL_MODEL_FILE.exists():

        raise FileNotFoundError(
            "Original model not found."
        )

    original_bundle = joblib.load(
        ORIGINAL_MODEL_FILE
    )

    original_features = original_bundle["features"]

    eligible = get_feature_eligibility(
        df,
        original_features
    )

    predictions = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    if not eligible.any():

        return predictions

    training = pd.read_csv(TRAINING_FILE)

    training["target_date"] = pd.to_datetime(
        training["target_date"],
        errors="raise"
    )

    for column in ["station_id", "city", "season"]:

        if column in training.columns:

            training[column] = training[column].astype("string").astype(object)

    cutoff = pd.Timestamp(
        optimized_bundle["train_end_date"]
    )

    training = training[
        training["target_date"] <= cutoff
    ].copy()

    training = training.replace(
        [np.inf, -np.inf],
        np.nan
    )

    training = training.dropna(
        subset=original_features + ["target_pm25"]
    )

    if training.empty:

        raise ValueError(
            "No valid original model training records."
        )

    original_model = clone(
        original_bundle["model"]
    )

    original_model.fit(
        training[original_features],
        training["target_pm25"]
    )

    values = original_model.predict(
        df.loc[eligible, original_features]
    )

    values = np.asarray(values, dtype=float)

    values = np.where(
        np.isfinite(values),
        np.maximum(values, 0),
        np.nan
    )

    predictions.loc[eligible] = values

    return predictions


# ==========================================
# HYBRID PREDICTION ENGINE
# ==========================================

def generate_predictions(df, bundle):

    model = bundle["model"]

    features = bundle["features"]

    recommended_method = bundle["recommended_method"]

    valid_methods = [
        "Persistence Baseline",
        "Original Model",
        "Optimized Model"
    ]

    if recommended_method not in valid_methods:

        raise ValueError(
            f"Unknown recommended method: {recommended_method}"
        )

    # --------------------------------------
    # MODEL ELIGIBILITY
    # --------------------------------------

    eligible = get_feature_eligibility(
        df,
        features
    )

    if "prediction_method" in df.columns:

        eligible = eligible & (
            df["prediction_method"] == "Model Eligible"
        )

    print("\nPREDICTION ELIGIBILITY")
    print("-" * 60)

    print("Model Eligible Stations:", int(eligible.sum()))

    print(
        "Baseline Fallback Stations:",
        int((~eligible).sum())
    )

    # --------------------------------------
    # PERSISTENCE BASELINE
    # --------------------------------------

    baseline_predictions = df["pm25"].astype(float)

    # --------------------------------------
    # OPTIMIZED MODEL PREDICTIONS
    # --------------------------------------

    optimized_predictions = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    if eligible.any():

        values = model.predict(
            df.loc[eligible, features]
        )

        values = np.asarray(
            values,
            dtype=float
        )

        values = np.where(
            np.isfinite(values),
            np.maximum(values, 0),
            np.nan
        )

        optimized_predictions.loc[eligible] = values

    # --------------------------------------
    # ORIGINAL MODEL PREDICTIONS
    # --------------------------------------

    original_predictions = pd.Series(
        np.nan,
        index=df.index,
        dtype=float
    )

    if recommended_method == "Original Model":

        if eligible.any():

            original_predictions.loc[eligible] = (
                get_original_predictions(
                    df.loc[eligible].copy(),
                    bundle
                )
            )

    # --------------------------------------
    # FINAL PREDICTION SELECTION
    # --------------------------------------

    final_predictions = baseline_predictions.copy()

    prediction_methods = pd.Series(
        "Persistence Baseline",
        index=df.index,
        dtype=object
    )

    fallback_reasons = pd.Series(
        "",
        index=df.index,
        dtype=object
    )

    fallback_reasons.loc[~eligible] = (
        "Incomplete model features"
    )

    if recommended_method == "Optimized Model":

        usable = (
            eligible
            & optimized_predictions.notna()
        )

        final_predictions.loc[usable] = (
            optimized_predictions.loc[usable]
        )

        prediction_methods.loc[usable] = (
            "Optimized Model"
        )

        fallback_reasons.loc[eligible & ~usable] = (
            "Invalid optimized model prediction"
        )

    elif recommended_method == "Original Model":

        usable = (
            eligible
            & original_predictions.notna()
        )

        final_predictions.loc[usable] = (
            original_predictions.loc[usable]
        )

        prediction_methods.loc[usable] = (
            "Original Model"
        )

        fallback_reasons.loc[eligible & ~usable] = (
            "Original model prediction unavailable"
        )

    else:

        fallback_reasons.loc[eligible] = (
            "Persistence Baseline recommended"
        )

    # --------------------------------------
    # BUILD FINAL RESULTS
    # --------------------------------------

    results = pd.DataFrame({

        "station_id": df["station_id"],

        "city": df["city"],

        "last_observed_date": df["date"],

        "prediction_date": df["target_date"],

        "last_observed_pm25": baseline_predictions,

        "optimized_prediction": optimized_predictions,

        "baseline_prediction": baseline_predictions,

        "predicted_pm25": final_predictions,

        "model_name": bundle["model_name"],

        "recommended_method": recommended_method,

        "unit": "ug/m3",

        "prediction_method": prediction_methods,

        "model_eligible": eligible,

        "fallback_reason": fallback_reasons

    })

    results["predicted_change"] = (
        results["predicted_pm25"]
        - results["last_observed_pm25"]
    )

    # --------------------------------------
    # DATA FRESHNESS
    # --------------------------------------

    today = pd.Timestamp.now(
        tz="Asia/Kolkata"
    ).normalize().tz_localize(None)

    results["data_age_days"] = (
        today - results["last_observed_date"]
    ).dt.days

    results["forecast_status"] = np.select(

        [
            results["prediction_date"] < today,

            results["prediction_date"] == today
        ],

        [
            "Historical Forecast",

            "Today's Forecast"
        ],

        default="Future Forecast"

    )

    # --------------------------------------
    # TRAINING PERIOD OVERLAP
    # --------------------------------------

    cutoff = pd.Timestamp(
        bundle["train_end_date"]
    )

    results["training_overlap"] = (
        results["prediction_date"] <= cutoff
    )

    results.loc[
        results["training_overlap"],
        "forecast_status"
    ] = "Training-period Estimate"

    if results["predicted_pm25"].isna().any():

        raise ValueError(
            "Missing final predictions detected."
        )

    return results


# ==========================================
# CITY-WISE PREDICTION SUMMARY
# ==========================================

def create_city_summary(results):

    summary = results.groupby(

        [
            "city",
            "prediction_date",
            "forecast_status",
            "recommended_method"
        ],

        as_index=False

    ).agg(

        total_stations=(
            "station_id", "nunique"
        ),

        average_current_pm25=(
            "last_observed_pm25", "mean"
        ),

        average_predicted_pm25=(
            "predicted_pm25", "mean"
        ),

        average_optimized_pm25=(
            "optimized_prediction", "mean"
        ),

        minimum_predicted_pm25=(
            "predicted_pm25", "min"
        ),

        maximum_predicted_pm25=(
            "predicted_pm25", "max"
        ),

        average_predicted_change=(
            "predicted_change", "mean"
        ),

        model_eligible_stations=(
            "model_eligible", "sum"
        ),

        baseline_stations=(
            "prediction_method",
            lambda x: (
                x == "Persistence Baseline"
            ).sum()
        ),

        ml_prediction_stations=(
            "prediction_method",
            lambda x: (
                x != "Persistence Baseline"
            ).sum()
        )

    )

    return summary.round(2)


# ==========================================
# PREDICTION COVERAGE REPORT
# ==========================================

def create_coverage_report(results):

    coverage = results.groupby(
        "city",
        as_index=False
    ).agg(

        total_stations=(
            "station_id", "nunique"
        ),

        model_eligible_stations=(
            "model_eligible", "sum"
        ),

        baseline_stations=(
            "prediction_method",
            lambda x: (
                x == "Persistence Baseline"
            ).sum()
        ),

        ml_prediction_stations=(
            "prediction_method",
            lambda x: (
                x != "Persistence Baseline"
            ).sum()
        ),

        latest_observation=(
            "last_observed_date", "max"
        ),

        oldest_observation=(
            "last_observed_date", "min"
        ),

        current_forecast_stations=(
            "forecast_status",
            lambda x: x.isin([
                "Today's Forecast",
                "Future Forecast"
            ]).sum()
        )

    )

    coverage["model_eligibility_percent"] = (

        coverage["model_eligible_stations"]
        / coverage["total_stations"]
        * 100

    ).round(2)

    coverage["baseline_usage_percent"] = (

        coverage["baseline_stations"]
        / coverage["total_stations"]
        * 100

    ).round(2)

    return coverage


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("HYBRID PM2.5 PREDICTION ENGINE")
    print("=" * 65)

    bundle = load_model()

    df = load_prediction_data()

    results = generate_predictions(
        df,
        bundle
    )

    summary = create_city_summary(results)

    coverage = create_coverage_report(results)

    results = results.sort_values(
        ["prediction_date", "city", "station_id"]
    )

    # --------------------------------------
    # SAVE REPORTS
    # --------------------------------------

    results.round(4).to_csv(
        PREDICTION_FILE,
        index=False
    )

    summary.to_csv(
        CITY_SUMMARY_FILE,
        index=False
    )

    coverage.to_csv(
        COVERAGE_FILE,
        index=False
    )

    # --------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------

    print("\nSTATION-WISE PREDICTIONS")
    print("-" * 60)

    print(
        results.head(10)
        .round(2)
        .to_string(index=False)
    )

    print("\nCITY-WISE PREDICTION SUMMARY")
    print("-" * 60)

    print(summary.to_string(index=False))

    print("\nHYBRID PREDICTION COVERAGE")
    print("-" * 60)

    print(coverage.to_string(index=False))

    print("\nPREDICTION METHODS")
    print("-" * 60)

    print(
        results["prediction_method"].value_counts()
    )

    print("\nFORECAST STATUS")
    print("-" * 60)

    print(
        results["forecast_status"].value_counts()
    )

    print("\nFINAL SUMMARY")
    print("-" * 60)

    print(f"Total Predictions: {len(results)}")

    print(
        f"Total Cities: {results['city'].nunique()}"
    )

    print(
        "Model Eligible Stations:",
        int(results["model_eligible"].sum())
    )

    print(
        "ML Prediction Stations:",
        int(
            (
                results["prediction_method"]
                != "Persistence Baseline"
            ).sum()
        )
    )

    print(
        "Baseline Prediction Stations:",
        int(
            (
                results["prediction_method"]
                == "Persistence Baseline"
            ).sum()
        )
    )

    print(
        "Recommended Method:",
        bundle["recommended_method"]
    )

    print("\nSaved Files:")

    print(PREDICTION_FILE)
    print(CITY_SUMMARY_FILE)
    print(COVERAGE_FILE)

    print("\n" + "=" * 65)
    print("HYBRID PM2.5 PREDICTION COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
