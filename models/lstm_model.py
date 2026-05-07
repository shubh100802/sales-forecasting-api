from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from config import LSTM_BATCH_SIZE, LSTM_EPOCHS, LSTM_SEQUENCE_LENGTH, RANDOM_SEED


@dataclass
class LSTMArtifacts:
    scaler: MinMaxScaler
    sequence_length: int


class LSTMForecaster:
    def __init__(self) -> None:
        self.model = None
        self.artifacts: LSTMArtifacts | None = None

    def _build_sequences(self, scaled_values: np.ndarray, sequence_length: int) -> tuple[np.ndarray, np.ndarray]:
        """Convert a scaled univariate series into supervised LSTM sequences."""
        features, targets = [], []
        for index in range(sequence_length, len(scaled_values)):
            features.append(scaled_values[index - sequence_length:index, 0])
            targets.append(scaled_values[index, 0])

        if not features:
            raise ValueError("Not enough observations to create LSTM sequences.")

        x = np.asarray(features, dtype=float).reshape(-1, sequence_length, 1)
        y = np.asarray(targets, dtype=float)
        return x, y

    def fit(self, series: pd.Series) -> "LSTMForecaster":
        """Fit a simple LSTM model on the historical sales series."""
        try:
            import tensorflow as tf
            from tensorflow.keras import Sequential
            from tensorflow.keras.layers import Dense, LSTM
        except ImportError as exc:
            raise ImportError("TensorFlow is not installed. Please install the dependencies from requirements.txt.") from exc

        tf.random.set_seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

        values = pd.Series(series).astype(float).dropna().to_numpy().reshape(-1, 1)
        if len(values) <= LSTM_SEQUENCE_LENGTH:
            raise ValueError(
                f"Not enough observations for LSTM. Need more than {LSTM_SEQUENCE_LENGTH}, found {len(values)}."
            )
        scaler = MinMaxScaler()
        scaled_values = scaler.fit_transform(values)

        x_train, y_train = self._build_sequences(scaled_values, LSTM_SEQUENCE_LENGTH)

        model = Sequential(
            [
                LSTM(64, activation="tanh", input_shape=(LSTM_SEQUENCE_LENGTH, 1)),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        model.fit(
            x_train,
            y_train,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH_SIZE,
            verbose=0,
        )

        self.model = model
        self.artifacts = LSTMArtifacts(scaler=scaler, sequence_length=LSTM_SEQUENCE_LENGTH)
        return self

    def forecast(self, history_series: pd.Series, horizon: int) -> np.ndarray:
        """Forecast future values recursively and inverse-transform them."""
        if self.model is None or self.artifacts is None:
            raise ValueError("LSTM model is not fitted.")

        raw_history = pd.Series(history_series).astype(float).to_numpy().reshape(-1, 1)
        scaled_history = self.artifacts.scaler.transform(raw_history).flatten().tolist()
        predictions: list[float] = []

        for _ in range(horizon):
            window = np.asarray(scaled_history[-self.artifacts.sequence_length:], dtype=float).reshape(1, self.artifacts.sequence_length, 1)
            scaled_prediction = float(self.model.predict(window, verbose=0)[0][0])
            scaled_history.append(scaled_prediction)
            prediction = self.artifacts.scaler.inverse_transform(np.array([[scaled_prediction]], dtype=float))[0][0]
            predictions.append(max(float(prediction), 0.0))

        return np.asarray(predictions, dtype=float)
