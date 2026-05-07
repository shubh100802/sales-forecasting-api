from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict
import argparse
import importlib.util
import json

import joblib
import pandas as pd

from config import (
    ALL_METRICS_FILE,
    BEST_MODELS_FILE,
    DATA_FILE,
    FORECAST_HORIZON,
    FORECASTS_DIR,
    METRICS_DIR,
    DRY_RUN_DEFAULT_STATE,
    MIN_TRAIN_POINTS,
    MODELS_DIR,
    PLOTS_DIR,
)
from models.arima_model import ARIMAForecaster
from models.lstm_model import LSTMForecaster
from models.prophet_model import ProphetForecaster
from models.xgboost_model import XGBoostForecaster
from preprocessing.feature_engineering import (
    build_state_datasets,
    create_train_validation_split,
    inspect_dataset,
    validate_state_frame,
)
from utils.evaluation import calculate_metrics
from utils.helpers import ensure_dir, get_logger, load_json, plot_actual_vs_predicted, sanitize_filename, save_dataframe, save_json


LOGGER = get_logger("forecasting.train")
FAILED_METRIC_VALUE = 999999999.0


class ForecastTrainingService:
    def __init__(self, data_file: Path = DATA_FILE) -> None:
        """Initialize the training service and ensure artifact directories exist."""
        self.data_file = Path(data_file)
        ensure_dir(FORECASTS_DIR)
        ensure_dir(PLOTS_DIR)
        ensure_dir(METRICS_DIR)
        ensure_dir(MODELS_DIR)

    def _validate_data_file(self) -> None:
        """Ensure the source Excel file exists before training."""
        if not self.data_file.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.data_file}. Place the Excel file there before training."
            )

    def _persist_model(self, state: str, model_name: str, model_object: object) -> str:
        """Persist the selected best model artifact for a state."""
        state_key = sanitize_filename(state)
        model_dir = MODELS_DIR / state_key
        ensure_dir(model_dir)

        if model_name == "lstm":
            keras_model_path = model_dir / "lstm.keras"
            metadata_path = model_dir / "lstm_meta.pkl"
            model_object.model.save(keras_model_path)
            joblib.dump(model_object.artifacts, metadata_path)
            return str(keras_model_path)

        extension = "pkl"
        model_path = model_dir / f"{model_name}.{extension}"
        with model_path.open("wb") as file:
            pickle.dump(model_object, file)
        return str(model_path)

    def _evaluate_arima(self, train_df: pd.DataFrame, validation_df: pd.DataFrame) -> tuple[dict, pd.DataFrame, ARIMAForecaster]:
        """Train and validate the ARIMA/SARIMA model for one state."""
        model = ARIMAForecaster().fit(train_df["sales"])
        predictions = model.forecast(len(validation_df))
        metrics = calculate_metrics(validation_df["sales"].to_numpy(), predictions)
        prediction_frame = pd.DataFrame(
            {"date": validation_df["date"], "actual": validation_df["sales"], "predicted": predictions}
        )
        return metrics, prediction_frame, model

    def _evaluate_prophet(self, train_df: pd.DataFrame, validation_df: pd.DataFrame) -> tuple[dict, pd.DataFrame, ProphetForecaster]:
        """Train and validate the Prophet model for one state."""
        model = ProphetForecaster().fit(train_df[["date", "sales"]])
        predictions = model.forecast(len(validation_df))
        metrics = calculate_metrics(validation_df["sales"].to_numpy(), predictions)
        prediction_frame = pd.DataFrame(
            {"date": validation_df["date"], "actual": validation_df["sales"], "predicted": predictions}
        )
        return metrics, prediction_frame, model

    def _evaluate_xgboost(self, train_df: pd.DataFrame, validation_df: pd.DataFrame) -> tuple[dict, pd.DataFrame, XGBoostForecaster]:
        """Train and validate the XGBoost model for one state."""
        model = XGBoostForecaster().fit(train_df)
        predictions = model.forecast(train_df[["date", "sales"]], len(validation_df))
        metrics = calculate_metrics(validation_df["sales"].to_numpy(), predictions)
        prediction_frame = pd.DataFrame(
            {"date": validation_df["date"], "actual": validation_df["sales"], "predicted": predictions}
        )
        return metrics, prediction_frame, model

    def _evaluate_lstm(self, train_df: pd.DataFrame, validation_df: pd.DataFrame) -> tuple[dict, pd.DataFrame, LSTMForecaster]:
        """Train and validate the LSTM model for one state."""
        model = LSTMForecaster().fit(train_df["sales"])
        predictions = model.forecast(train_df["sales"], len(validation_df))
        metrics = calculate_metrics(validation_df["sales"].to_numpy(), predictions)
        prediction_frame = pd.DataFrame(
            {"date": validation_df["date"], "actual": validation_df["sales"], "predicted": predictions}
        )
        return metrics, prediction_frame, model

    def _plot_and_save_validation(self, state: str, model_name: str, prediction_frame: pd.DataFrame) -> None:
        """Persist validation predictions and a comparison plot."""
        state_key = sanitize_filename(state)
        save_dataframe(prediction_frame, FORECASTS_DIR / f"{state_key}_{model_name}_validation.csv")
        plot_actual_vs_predicted(
            actual_dates=prediction_frame["date"],
            actual_values=prediction_frame["actual"],
            predicted_dates=prediction_frame["date"],
            predicted_values=prediction_frame["predicted"],
            title=f"{state} | {model_name.upper()} Validation Forecast",
            file_path=PLOTS_DIR / f"{state_key}_{model_name}_validation.png",
        )

    def _fit_best_model_on_full_series(self, model_name: str, state_frame: pd.DataFrame) -> tuple[object, pd.DataFrame]:
        """Refit the winning model on the full state history and forecast ahead."""
        future_dates = pd.date_range(
            start=state_frame["date"].max() + pd.Timedelta(days=1),
            periods=FORECAST_HORIZON,
            freq="D",
        )

        if model_name == "arima":
            model = ARIMAForecaster().fit(state_frame["sales"])
            forecast = model.forecast(FORECAST_HORIZON)
        elif model_name == "prophet":
            model = ProphetForecaster().fit(state_frame[["date", "sales"]])
            forecast = model.forecast(FORECAST_HORIZON)
        elif model_name == "xgboost":
            model = XGBoostForecaster().fit(state_frame)
            forecast = model.forecast(state_frame[["date", "sales"]], FORECAST_HORIZON)
        elif model_name == "lstm":
            model = LSTMForecaster().fit(state_frame["sales"])
            forecast = model.forecast(state_frame["sales"], FORECAST_HORIZON)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")

        forecast_frame = pd.DataFrame({"date": future_dates, "forecast": forecast})
        return model, forecast_frame

    def inspect_data(self) -> dict:
        """Inspect the configured Excel dataset and log the detected schema."""
        self._validate_data_file()
        profile = inspect_dataset(str(self.data_file))
        profile["dependency_status"] = self.get_dependency_status()
        LOGGER.info("Dataset inspection:\n%s", json.dumps(profile, indent=2))
        return profile

    def get_dependency_status(self) -> dict:
        """Return installed/missing status for required runtime dependencies."""
        packages = [
            "pandas",
            "numpy",
            "sklearn",
            "statsmodels",
            "prophet",
            "xgboost",
            "tensorflow",
            "fastapi",
            "uvicorn",
            "openpyxl",
            "matplotlib",
            "joblib",
        ]
        return {package: importlib.util.find_spec(package) is not None for package in packages}

    def train_sample_state(self, requested_state: str | None = None) -> dict:
        """Run a dry test for one sample state end-to-end."""
        self._validate_data_file()
        state_datasets = build_state_datasets(str(self.data_file))
        if not state_datasets:
            raise ValueError("No states were produced by preprocessing.")

        if requested_state:
            matching = [state for state in state_datasets if state.lower() == requested_state.lower()]
            if not matching:
                raise KeyError(f"Requested sample state '{requested_state}' was not found.")
            state = matching[0]
        else:
            eligible_states = [state for state, frame in state_datasets.items() if len(frame) >= MIN_TRAIN_POINTS]
            if not eligible_states:
                raise ValueError("No state has enough history for the sample dry test.")
            state = sorted(eligible_states)[0]

        state_frame = state_datasets[state]
        validate_state_frame(state_frame, state, MIN_TRAIN_POINTS)
        train_df, validation_df = create_train_validation_split(state_frame)

        results: Dict[str, dict] = {}
        evaluators = {
            "arima": self._evaluate_arima,
            "prophet": self._evaluate_prophet,
            "xgboost": self._evaluate_xgboost,
            "lstm": self._evaluate_lstm,
        }

        for model_name, evaluator in evaluators.items():
            try:
                metrics, prediction_frame, _ = evaluator(train_df, validation_df)
                self._plot_and_save_validation(state, model_name, prediction_frame)
                results[model_name] = metrics
            except Exception as exc:
                LOGGER.exception("Dry test failed for %s | %s: %s", state, model_name, exc)
                results[model_name] = {
                    "rmse": FAILED_METRIC_VALUE,
                    "mae": FAILED_METRIC_VALUE,
                    "mape": FAILED_METRIC_VALUE,
                    "error": str(exc),
                }

        valid_results = {name: metrics for name, metrics in results.items() if metrics["rmse"] != FAILED_METRIC_VALUE}
        if not valid_results:
            raise ValueError("Dry test could not complete because all model evaluations failed.")

        best_model_name = min(valid_results, key=lambda name: valid_results[name]["rmse"])
        best_model, forecast_frame = self._fit_best_model_on_full_series(best_model_name, state_frame)
        model_path = self._persist_model(state, best_model_name, best_model)

        state_key = sanitize_filename(state)
        save_dataframe(forecast_frame, FORECASTS_DIR / f"{state_key}_future_forecast.csv")
        plot_actual_vs_predicted(
            actual_dates=state_frame["date"].tail(90),
            actual_values=state_frame["sales"].tail(90),
            predicted_dates=forecast_frame["date"],
            predicted_values=forecast_frame["forecast"],
            title=f"{state} | Dry Test Future Forecast ({best_model_name.upper()})",
            file_path=PLOTS_DIR / f"{state_key}_dry_test_future_forecast.png",
        )

        summary = {
            "state": state,
            "best_model": best_model_name,
            "metrics": results,
            "model_path": model_path,
            "forecast_file": str(FORECASTS_DIR / f"{state_key}_future_forecast.csv"),
        }
        LOGGER.info("Dry test summary:\n%s", json.dumps(summary, indent=2))
        return summary

    def train_all_states(self) -> dict:
        """Train all mandatory models for each state and save outputs."""
        self._validate_data_file()
        state_datasets = build_state_datasets(str(self.data_file))
        all_metrics: Dict[str, Dict[str, dict]] = {}
        best_models: Dict[str, dict] = {}

        for state, state_frame in state_datasets.items():
            LOGGER.info("Training models for state: %s", state)
            try:
                validate_state_frame(state_frame, state, MIN_TRAIN_POINTS)
            except Exception as exc:
                LOGGER.warning("Skipping %s: %s", state, exc)
                continue

            train_df, validation_df = create_train_validation_split(state_frame)

            state_results: Dict[str, dict] = {}

            evaluators = {
                "arima": self._evaluate_arima,
                "prophet": self._evaluate_prophet,
                "xgboost": self._evaluate_xgboost,
                "lstm": self._evaluate_lstm,
            }

            for model_name, evaluator in evaluators.items():
                try:
                    metrics, prediction_frame, _ = evaluator(train_df, validation_df)
                    state_results[model_name] = metrics
                    self._plot_and_save_validation(state, model_name, prediction_frame)
                    LOGGER.info("%s | %s metrics: %s", state, model_name, metrics)
                except Exception as exc:
                    LOGGER.exception("Training failed for %s | %s: %s", state, model_name, exc)
                    state_results[model_name] = {
                        "rmse": FAILED_METRIC_VALUE,
                        "mae": FAILED_METRIC_VALUE,
                        "mape": FAILED_METRIC_VALUE,
                    }

            valid_results = {
                name: metrics for name, metrics in state_results.items() if metrics["rmse"] != FAILED_METRIC_VALUE
            }
            if not valid_results:
                LOGGER.warning("No models succeeded for state %s.", state)
                continue

            best_model_name = min(valid_results, key=lambda name: valid_results[name]["rmse"])
            best_model, forecast_frame = self._fit_best_model_on_full_series(best_model_name, state_frame)
            model_path = self._persist_model(state, best_model_name, best_model)

            state_key = sanitize_filename(state)
            save_dataframe(forecast_frame, FORECASTS_DIR / f"{state_key}_future_forecast.csv")
            plot_actual_vs_predicted(
                actual_dates=state_frame["date"].tail(90),
                actual_values=state_frame["sales"].tail(90),
                predicted_dates=forecast_frame["date"],
                predicted_values=forecast_frame["forecast"],
                title=f"{state} | Best Model Future Forecast ({best_model_name.upper()})",
                file_path=PLOTS_DIR / f"{state_key}_future_forecast.png",
            )

            all_metrics[state] = state_results
            best_models[state] = {
                "best_model": best_model_name,
                "metrics": valid_results[best_model_name],
                "model_path": model_path,
                "forecast_file": str(FORECASTS_DIR / f"{state_key}_future_forecast.csv"),
            }

        save_json(all_metrics, ALL_METRICS_FILE)
        save_json(best_models, BEST_MODELS_FILE)

        if not best_models:
            raise ValueError(
                "No states were trained successfully. Check dataset size, column names, and installed dependencies."
            )

        return {
            "status": "success",
            "message": "Training completed successfully.",
            "trained_states": sorted(best_models.keys()),
            "best_models": {state: payload["best_model"] for state, payload in best_models.items()},
        }

    def get_best_model(self, state: str) -> dict:
        """Return the best saved model metadata for a state."""
        data = self._load_best_models()
        state_key = self._resolve_state_name(state, data)
        return data[state_key]

    def get_metrics(self, state: str) -> dict:
        """Return evaluation metrics for all models for a state."""
        metrics = self._load_all_metrics()
        state_key = self._resolve_state_name(state, metrics)
        return metrics[state_key]

    def get_forecast(self, state: str) -> dict:
        """Return the saved 8-week forecast for a state."""
        best_model_payload = self.get_best_model(state)
        state_key = sanitize_filename(state)
        forecast_file = Path(best_model_payload.get("forecast_file", FORECASTS_DIR / f"{state_key}_future_forecast.csv"))
        if not forecast_file.exists():
            raise FileNotFoundError(f"Forecast file not found for state '{state}'. Run training first.")
        forecast_frame = pd.read_csv(forecast_file)
        forecast_frame["date"] = pd.to_datetime(forecast_frame["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        return {
            "state": state,
            "horizon_days": len(forecast_frame),
            "best_model": best_model_payload["best_model"],
            "forecast": forecast_frame.to_dict(orient="records"),
        }

    def _load_best_models(self) -> dict:
        """Load best-model metadata from disk."""
        if not BEST_MODELS_FILE.exists():
            raise FileNotFoundError("Best models file not found. Run training first.")
        return load_json(BEST_MODELS_FILE)

    def _load_all_metrics(self) -> dict:
        """Load all model metrics from disk."""
        if not ALL_METRICS_FILE.exists():
            raise FileNotFoundError("Metrics file not found. Run training first.")
        return load_json(ALL_METRICS_FILE)

    def _resolve_state_name(self, requested_state: str, payload: dict) -> str:
        """Resolve a state name from stored metadata using case-insensitive matching."""
        for state in payload.keys():
            if state.lower() == requested_state.lower():
                return state
        raise KeyError(f"State '{requested_state}' was not found.")


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI for dataset inspection, dry-run, and full training."""
    parser = argparse.ArgumentParser(description="Train and inspect the forecasting system.")
    parser.add_argument("--inspect", action="store_true", help="Inspect dataset schema and profile details.")
    parser.add_argument("--dry-run", action="store_true", help="Train and forecast for one sample state only.")
    parser.add_argument("--state", type=str, default=DRY_RUN_DEFAULT_STATE, help="Optional state name for dry-run.")
    return parser


if __name__ == "__main__":
    service = ForecastTrainingService()
    args = build_argument_parser().parse_args()
    try:
        if args.inspect:
            print(json.dumps(service.inspect_data(), indent=2))
        elif args.dry_run:
            print(json.dumps(service.train_sample_state(args.state), indent=2))
        else:
            print(json.dumps(service.train_all_states(), indent=2))
    except Exception as exc:
        LOGGER.error("CLI execution failed: %s", exc)
        print(json.dumps({"status": "error", "detail": str(exc)}, indent=2))
        raise SystemExit(1)
