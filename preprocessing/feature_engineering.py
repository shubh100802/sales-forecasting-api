from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import FORECAST_HORIZON, LAG_WINDOWS, ROLLING_WINDOWS


@dataclass
class DatasetMetadata:
    date_column: str
    state_column: str
    target_column: str


def inspect_dataset(file_path: str) -> dict:
    """Inspect the raw Excel dataset and return schema/profile details."""
    df = pd.read_excel(file_path)
    metadata = detect_columns(df)

    date_series = pd.to_datetime(df[metadata.date_column], errors="coerce")
    state_series = df[metadata.state_column].astype(str).str.strip()

    profile = {
        "row_count": int(len(df)),
        "column_names": list(df.columns),
        "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "null_values": {column: int(count) for column, count in df.isnull().sum().to_dict().items()},
        "unique_states": sorted(state_series.dropna().unique().tolist()),
        "date_range": {
            "min": None if date_series.dropna().empty else str(date_series.min()),
            "max": None if date_series.dropna().empty else str(date_series.max()),
        },
        "detected_columns": asdict(metadata),
    }
    return profile


def detect_columns(df: pd.DataFrame) -> DatasetMetadata:
    """Infer the date, state, and target columns from common dataset names."""
    normalized = {column.lower().strip(): column for column in df.columns}

    date_candidates = ["date", "ds", "timestamp", "order_date", "week", "period"]
    state_candidates = ["state", "region", "province", "location", "market"]
    target_candidates = ["sales", "sale", "target", "revenue", "amount", "y"]

    def pick(candidates: list[str]) -> str:
        for candidate in candidates:
            if candidate in normalized:
                return normalized[candidate]
        raise ValueError(f"Unable to detect required column from candidates: {candidates}")

    return DatasetMetadata(
        date_column=pick(date_candidates),
        state_column=pick(state_candidates),
        target_column=pick(target_candidates),
    )


def load_sales_data(file_path: str) -> Tuple[pd.DataFrame, DatasetMetadata]:
    """Load the Excel dataset and normalize it into date, state, sales columns."""
    df = pd.read_excel(file_path)
    metadata = detect_columns(df)

    frame = df[[metadata.date_column, metadata.state_column, metadata.target_column]].copy()
    frame.columns = ["date", "state", "sales"]
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["state"] = frame["state"].astype(str).str.strip()
    frame["sales"] = pd.to_numeric(frame["sales"], errors="coerce")
    frame = frame.dropna(subset=["date", "state"])
    frame = frame.sort_values(["state", "date"]).reset_index(drop=True)
    return frame, metadata


def fill_missing_dates_and_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Resample each state to daily frequency and fill missing values."""
    completed_frames: list[pd.DataFrame] = []

    for state, state_frame in frame.groupby("state", sort=True):
        if state_frame.empty:
            continue

        daily = (
            state_frame.set_index("date")
            .sort_index()[["sales"]]
            .resample("D")
            .sum(min_count=1)
        )

        daily["sales"] = daily["sales"].interpolate(method="time")
        daily["sales"] = daily["sales"].fillna(0.0)
        daily["state"] = state
        daily = daily.reset_index()
        completed_frames.append(daily)

    return pd.concat(completed_frames, ignore_index=True)


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Generate lag, rolling, and calendar features for each state series."""
    features = frame.copy()
    features = features.sort_values(["state", "date"]).reset_index(drop=True)
    holiday_calendar = USFederalHolidayCalendar()
    holidays = holiday_calendar.holidays(
        start=features["date"].min(), end=features["date"].max() + pd.Timedelta(days=365)
    )

    for lag in LAG_WINDOWS:
        features[f"lag_{lag}"] = features.groupby("state")["sales"].shift(lag)

    for window in ROLLING_WINDOWS:
        shifted = features.groupby("state")["sales"].shift(1)
        features[f"rolling_mean_{window}"] = shifted.groupby(features["state"]).rolling(window).mean().reset_index(level=0, drop=True)
        features[f"rolling_std_{window}"] = shifted.groupby(features["state"]).rolling(window).std().reset_index(level=0, drop=True)

    features["month"] = features["date"].dt.month
    features["day_of_week"] = features["date"].dt.dayofweek
    features["quarter"] = features["date"].dt.quarter
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype(int)
    features["is_holiday"] = features["date"].isin(holidays).astype(int)

    rolling_std_columns = [column for column in features.columns if column.startswith("rolling_std_")]
    features[rolling_std_columns] = features[rolling_std_columns].fillna(0.0)
    return features


def create_train_validation_split(frame: pd.DataFrame, horizon: int = FORECAST_HORIZON) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create a chronological train/validation split with no data leakage."""
    if len(frame) <= horizon:
        raise ValueError(f"Not enough observations for horizon {horizon}. Found {len(frame)} rows.")

    train = frame.iloc[:-horizon].copy()
    validation = frame.iloc[-horizon:].copy()
    return train, validation


def build_state_datasets(file_path: str) -> Dict[str, pd.DataFrame]:
    """Build feature-enriched state-level datasets from the raw Excel file."""
    raw_frame, _ = load_sales_data(file_path)
    validate_raw_data(raw_frame)
    completed = fill_missing_dates_and_values(raw_frame)
    featured = add_time_features(completed)
    return {
        state: state_frame.reset_index(drop=True)
        for state, state_frame in featured.groupby("state", sort=True)
    }


def validate_raw_data(frame: pd.DataFrame) -> None:
    """Validate raw sales data before resampling and feature engineering."""
    if frame.empty:
        raise ValueError("The dataset is empty after basic column normalization.")

    if frame["date"].isna().all():
        raise ValueError("All detected date values are invalid.")

    if frame["state"].isna().all() or not frame["state"].astype(str).str.strip().any():
        raise ValueError("State column is empty after normalization.")

    duplicate_mask = frame.duplicated(subset=["state", "date"], keep=False)
    if duplicate_mask.any():
        duplicate_count = int(duplicate_mask.sum())
        raise ValueError(f"Found {duplicate_count} duplicate state/date timestamps in the raw dataset.")


def validate_state_frame(frame: pd.DataFrame, state: str, min_history: int) -> None:
    """Validate one state series before model training."""
    if frame.empty:
        raise ValueError(f"State '{state}' has no rows after preprocessing.")

    if frame["date"].isna().any():
        raise ValueError(f"State '{state}' still contains invalid dates after preprocessing.")

    if len(frame) < min_history:
        raise ValueError(
            f"State '{state}' has insufficient historical records: {len(frame)} rows, requires at least {min_history}."
        )

    if frame.duplicated(subset=["date"]).any():
        raise ValueError(f"State '{state}' contains duplicate timestamps after preprocessing.")


def create_future_feature_row(history: pd.Series, forecast_date: pd.Timestamp) -> dict:
    """Create one recursive feature row for tree-based future forecasting."""
    values = history.astype(float).tolist()
    if not values:
        raise ValueError("History is empty. Cannot build future features.")

    def lag_value(lag: int) -> float:
        return float(values[-lag]) if len(values) >= lag else float(values[0])

    def rolling_mean(window: int) -> float:
        window_values = values[-window:] if len(values) >= window else values
        return float(np.mean(window_values))

    def rolling_std(window: int) -> float:
        window_values = values[-window:] if len(values) >= window else values
        return float(np.std(window_values, ddof=0))

    holiday_calendar = USFederalHolidayCalendar()
    holiday_dates = holiday_calendar.holidays(start=forecast_date, end=forecast_date)

    row = {
        "lag_1": lag_value(1),
        "lag_7": lag_value(7),
        "lag_30": lag_value(30),
        "rolling_mean_7": rolling_mean(7),
        "rolling_std_7": rolling_std(7),
        "rolling_mean_30": rolling_mean(30),
        "rolling_std_30": rolling_std(30),
        "month": forecast_date.month,
        "day_of_week": forecast_date.dayofweek,
        "quarter": forecast_date.quarter,
        "is_weekend": int(forecast_date.dayofweek in [5, 6]),
        "is_holiday": int(len(holiday_dates) > 0),
    }
    return row
