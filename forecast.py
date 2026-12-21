"""Generate a recursive forecast from our saved XGBoost pipeline, without training."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE_DIR / "models" / "final_xgboost.joblib"
DEFAULT_OUTPUT = BASE_DIR / "results" / "generated_forecast.csv"
KEYS = ["date", "store", "item"]


def create_advanced_features(date, combinations, sales_history, start_date):
    """Build the same features as model_training.ipynb."""
    future = combinations.copy()
    future["day"] = date.day
    future["quarter"] = date.quarter
    future["is_weekend"] = int(date.dayofweek >= 5)
    future["month_sin"] = np.sin(2 * np.pi * (date.month - 1) / 12)
    future["month_cos"] = np.cos(2 * np.pi * (date.month - 1) / 12)
    future["day_of_week_sin"] = np.sin(2 * np.pi * date.dayofweek / 7)
    future["day_of_week_cos"] = np.cos(2 * np.pi * date.dayofweek / 7)
    future["time_index"] = (date - start_date).days
    days_in_year = 366 if date.is_leap_year else 365
    future["day_of_year_sin"] = np.sin(2 * np.pi * (date.dayofyear - 1) / days_in_year)
    future["day_of_year_cos"] = np.cos(2 * np.pi * (date.dayofyear - 1) / days_in_year)

    for lag in (1, 7, 14, 28, 364, 365):
        future[f"lag_{lag}"] = sales_history[-lag]

    for window in (7, 14, 28):
        future[f"rolling_mean_{window}"] = sales_history[-window:].mean(axis=0)
        future[f"rolling_std_{window}"] = sales_history[-window:].std(axis=0, ddof=1)
    return future


def generate_forecast(artifact, days=90):
    """Generate forecasts from the last actual observation stored in the artifact."""
    if not isinstance(days, int) or not 1 <= days <= 92:
        raise ValueError("Forecast horizon must be between 1 and 92 days.")

    required = {"model", "features", "start_date", "history"}
    missing = required.difference(artifact)
    if missing:
        raise ValueError(f"Model artifact is missing: {sorted(missing)}")

    model = artifact["model"]
    features = list(artifact["features"])
    start_date = pd.Timestamp(artifact["start_date"])
    history = artifact["history"].copy()
    history.index = pd.DatetimeIndex(history.index)
    history = history.sort_index().tail(365)

    if len(history) != 365 or history.empty:
        raise ValueError("The model artifact must contain 365 days of actual sales history.")
    if not history.index.equals(pd.date_range(end=history.index.max(), periods=365)):
        raise ValueError("The saved sales dates must be consecutive and unique.")
    if not isinstance(history.columns, pd.MultiIndex) or list(history.columns.names) != ["store", "item"]:
        raise ValueError("Sales history columns must be a store-item MultiIndex.")
    if history.columns.has_duplicates or history.shape[1] == 0:
        raise ValueError("Store-item combinations must be unique and nonempty.")
    last_date = history.index.max()
    if "last_training_date" in artifact and pd.Timestamp(artifact["last_training_date"]) != last_date:
        raise ValueError("Last training date and saved history do not match.")

    sales_history = history.to_numpy(dtype=float, copy=True)
    if not np.isfinite(sales_history).all() or (sales_history < 0).any():
        raise ValueError("Saved sales history contains missing, infinite, or negative values.")
    combinations = history.columns.to_frame(index=False)
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=days, freq="D")

    predictions = []
    for date in forecast_dates:
        future = create_advanced_features(date, combinations, sales_history, start_date)
        absent = set(features).difference(future.columns)
        if absent:
            raise ValueError(f"Required model features are not supported: {sorted(absent)}")
        y_pred = np.asarray(model.predict(future[features]), dtype=float).reshape(-1)
        if len(y_pred) != len(combinations) or not np.isfinite(y_pred).all():
            raise ValueError(f"Invalid model predictions for {date:%Y-%m-%d}.")
        y_pred = np.maximum(y_pred, 0)
        block = combinations.copy()
        block["date"] = date
        block["prediction"] = y_pred
        predictions.append(block)
        sales_history = np.vstack([sales_history, y_pred])[-365:]

    result = pd.concat(predictions, ignore_index=True)[KEYS + ["prediction"]]
    if len(result) != days * len(combinations) or result.duplicated(KEYS).any():
        raise ValueError("Forecast output has missing or duplicate combinations.")
    return result


def verify_against_reference(result, reference_path):
    """Compare regenerated forecasts with the notebook's saved forecast."""
    reference = pd.read_csv(reference_path, parse_dates=["date"])
    comparison = result.merge(
        reference[KEYS + ["prediction"]],
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("_new", "_saved"),
    )
    if comparison["prediction_saved"].isna().any():
        raise ValueError("The saved reference does not contain every requested forecast row.")
    np.testing.assert_allclose(
        comparison["prediction_new"],
        comparison["prediction_saved"],
        rtol=1e-5, atol=1e-5,
        err_msg="Regenerated forecasts differ from the saved notebook predictions.",
    )
    print("Verified: regenerated predictions match the notebook forecast.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=90, help="Forecast days (1-92, default 90).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Compare with results/final_forecast.csv before saving.")
    args = parser.parse_args()

    # Only load trusted joblib files created by your own training notebook.
    artifact = joblib.load(args.model)
    result = generate_forecast(artifact, args.days)
    if args.verify:
        verify_against_reference(result, BASE_DIR / "results" / "final_forecast.csv")

    if args.output.resolve() == args.model.resolve():
        raise ValueError("Output cannot overwrite the saved model.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Forecast dates: {result['date'].min():%Y-%m-%d} to {result['date'].max():%Y-%m-%d}")
    print(f"Forecast rows: {len(result):,}")
    print(f"Saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
