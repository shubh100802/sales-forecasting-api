from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class ARIMAResult:
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    aic: float


class ARIMAForecaster:
    def __init__(self) -> None:
        self.fitted_model = None
        self.best_config: Optional[ARIMAResult] = None

    def _candidate_configs(self, series_length: int) -> list[tuple[tuple[int, int, int], tuple[int, int, int, int]]]:
        """Return a compact search space of ARIMA and SARIMA candidate settings."""
        base_orders = [(p, 1, q) for p, q in product([0, 1, 2], [0, 1, 2])]
        if series_length >= 90:
            seasonal_orders = [(0, 0, 0, 0), (1, 0, 1, 7), (1, 1, 1, 7)]
        else:
            seasonal_orders = [(0, 0, 0, 0)]
        return [(order, seasonal) for order in base_orders for seasonal in seasonal_orders]

    def fit(self, series: pd.Series) -> "ARIMAForecaster":
        """Fit the best ARIMA/SARIMA candidate using AIC-based selection."""
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        clean_series = pd.Series(series).astype(float).reset_index(drop=True)
        best_aic = np.inf
        best_model = None
        best_result = None

        for order, seasonal_order in self._candidate_configs(len(clean_series)):
            try:
                model = SARIMAX(
                    clean_series,
                    order=order,
                    seasonal_order=seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fitted = model.fit(disp=False)
                if fitted.aic < best_aic:
                    best_aic = fitted.aic
                    best_model = fitted
                    best_result = ARIMAResult(order=order, seasonal_order=seasonal_order, aic=float(fitted.aic))
            except Exception:
                continue

        if best_model is None or best_result is None:
            raise ValueError("ARIMA/SARIMA training failed for all candidate configurations.")

        self.fitted_model = best_model
        self.best_config = best_result
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        """Forecast future values from the fitted ARIMA/SARIMA model."""
        if self.fitted_model is None:
            raise ValueError("ARIMA model is not fitted.")

        predictions = self.fitted_model.forecast(steps=horizon)
        return np.maximum(np.asarray(predictions, dtype=float), 0.0)
