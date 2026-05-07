from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd


def ensure_dir(path: Path) -> None:
    """Create a directory if it does not already exist."""
    path.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Return a shared application logger with a standard format."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    return logging.getLogger(name)


def sanitize_filename(value: str) -> str:
    """Convert a free-form label into a filesystem-safe identifier."""
    normalized = value.strip().lower().replace(" ", "_")
    return re.sub(r"[^a-z0-9_]+", "", normalized)


def save_json(data: Any, file_path: Path) -> None:
    """Persist a Python object to a JSON file."""
    ensure_dir(file_path.parent)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, default=str)


def load_json(file_path: Path) -> Any:
    """Load and return JSON content from disk."""
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_dataframe(frame: pd.DataFrame, file_path: Path) -> None:
    """Persist a DataFrame to CSV."""
    ensure_dir(file_path.parent)
    frame.to_csv(file_path, index=False)


def plot_actual_vs_predicted(
    actual_dates: pd.Series,
    actual_values: pd.Series,
    predicted_dates: pd.Series,
    predicted_values: pd.Series,
    title: str,
    file_path: Path,
) -> None:
    """Save an actual-vs-predicted line plot to disk."""
    import matplotlib.pyplot as plt

    ensure_dir(file_path.parent)
    plt.figure(figsize=(12, 6))
    plt.plot(actual_dates, actual_values, label="Actual", linewidth=2)
    plt.plot(predicted_dates, predicted_values, label="Predicted", linewidth=2)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(file_path)
    plt.close()
