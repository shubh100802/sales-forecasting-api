from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Calculate RMSE, MAE, and MAPE for forecast evaluation."""
    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    epsilon = 1e-8

    rmse = float(np.sqrt(mean_squared_error(actual_array, predicted_array)))
    mae = float(mean_absolute_error(actual_array, predicted_array))
    mape = float(np.mean(np.abs((actual_array - predicted_array) / np.maximum(np.abs(actual_array), epsilon))) * 100)

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
    }
