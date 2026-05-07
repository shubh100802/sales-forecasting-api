from __future__ import annotations

import numpy as np
import pandas as pd


class ProphetForecaster:
    def __init__(self) -> None:
        self.model = None

    def fit(self, frame: pd.DataFrame) -> "ProphetForecaster":
        """Fit a Prophet model on a date/sales frame."""
        try:
            from prophet import Prophet
        except ImportError as exc:
            raise ImportError("Prophet is not installed. Please install the dependencies from requirements.txt.") from exc

        prophet_frame = frame[["date", "sales"]].rename(columns={"date": "ds", "sales": "y"}).copy()

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="additive",
        )
        self.model.fit(prophet_frame)
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        """Forecast future values with the fitted Prophet model."""
        if self.model is None:
            raise ValueError("Prophet model is not fitted.")

        future = self.model.make_future_dataframe(periods=horizon, freq="D", include_history=False)
        forecast = self.model.predict(future)
        return np.maximum(forecast["yhat"].to_numpy(dtype=float), 0.0)
