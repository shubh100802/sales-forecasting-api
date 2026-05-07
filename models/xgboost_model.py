from __future__ import annotations

import numpy as np
import pandas as pd

from preprocessing.feature_engineering import create_future_feature_row


class XGBoostForecaster:
    feature_columns = [
        "lag_1",
        "lag_7",
        "lag_30",
        "rolling_mean_7",
        "rolling_std_7",
        "rolling_mean_30",
        "rolling_std_30",
        "month",
        "day_of_week",
        "quarter",
        "is_weekend",
        "is_holiday",
    ]

    def __init__(self) -> None:
        self.model = None

    def fit(self, frame: pd.DataFrame) -> "XGBoostForecaster":
        """Fit an XGBoost regressor on lag and calendar features."""
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError("XGBoost is not installed. Please install the dependencies from requirements.txt.") from exc

        training_frame = frame.dropna(subset=self.feature_columns + ["sales"]).copy()
        if training_frame.empty:
            raise ValueError("No training rows available for XGBoost after feature engineering.")

        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
        self.model.fit(training_frame[self.feature_columns], training_frame["sales"])
        return self

    def forecast(self, history_frame: pd.DataFrame, horizon: int) -> np.ndarray:
        """Generate recursive future predictions using engineered features."""
        if self.model is None:
            raise ValueError("XGBoost model is not fitted.")

        history_series = history_frame["sales"].astype(float).copy().reset_index(drop=True)
        history_dates = pd.to_datetime(history_frame["date"]).copy().reset_index(drop=True)
        last_date = history_dates.iloc[-1]
        predictions: list[float] = []

        for step in range(1, horizon + 1):
            forecast_date = last_date + pd.Timedelta(days=step)
            feature_row = create_future_feature_row(history_series, forecast_date)
            feature_frame = pd.DataFrame([feature_row], columns=self.feature_columns)
            prediction = float(self.model.predict(feature_frame)[0])
            prediction = max(prediction, 0.0)
            predictions.append(prediction)
            history_series.loc[len(history_series)] = prediction

        return np.asarray(predictions, dtype=float)
