# Sales Forecasting API

Production-style end-to-end time series forecasting system built with Python and FastAPI. The application reads sales data from Excel, preprocesses and validates the data state-wise, trains multiple forecasting models, selects the best model automatically, and serves forecasts through REST APIs.

## Overview

This project is designed to forecast the next `8 weeks` (`56 days`) of sales for each state using historical sales data. It follows backend engineering best practices with modular code, validation, model persistence, structured outputs, and API-first delivery.

## Key Features

- Forecasts the next `56` days of sales for each state
- Trains and compares `ARIMA/SARIMA`, `Prophet`, `XGBoost`, and `LSTM`
- Uses chronological validation to avoid time-series leakage
- Detects and maps dataset columns automatically
- Handles missing dates and missing sales values through resampling and interpolation
- Generates lag, rolling, and calendar-based features
- Selects the best model using the lowest `RMSE`
- Saves forecasts, metrics, plots, and persisted model artifacts
- Exposes training and forecast retrieval through FastAPI endpoints

## Architecture

The system is organized into clear functional layers:

### 1. Data Layer

- Source file: `data/sales.xlsx`
- Loads Excel data using `pandas`
- Auto-detects the date, state, and sales columns from common names
- Inspects schema, null values, date range, and unique states

### 2. Preprocessing Layer

Implemented in `preprocessing/feature_engineering.py`.

Responsibilities:

- Parse dates safely
- Normalize source columns to `date`, `state`, and `sales`
- Sort records chronologically
- Validate duplicates, empty states, invalid dates, and short histories
- Resample each state to daily frequency
- Fill missing sales values using interpolation and fallback zero-fill

### 3. Feature Engineering Layer

Generated features include:

- `lag_1`
- `lag_7`
- `lag_30`
- `rolling_mean_7`
- `rolling_std_7`
- `rolling_mean_30`
- `rolling_std_30`
- `month`
- `day_of_week`
- `quarter`
- `is_weekend`
- `is_holiday`

### 4. Modeling Layer

Implemented in `models/`.

- `arima_model.py` handles ARIMA/SARIMA model search and forecasting
- `prophet_model.py` wraps Prophet training and forecasting
- `xgboost_model.py` performs supervised feature-based forecasting with recursive inference
- `lstm_model.py` handles sequence generation, scaling, LSTM fitting, and inverse-transformed predictions

### 5. Training Orchestration Layer

Implemented in `train.py`.

Responsibilities:

- Inspect dataset readiness
- Train all required models state-wise
- Run a dry test for one sample state
- Calculate `RMSE`, `MAE`, and `MAPE`
- Pick the best model using the lowest `RMSE`
- Persist models to disk
- Save forecast CSVs, metrics JSON files, and plots

### 6. API Layer

Implemented in `api/main.py`.

Responsibilities:

- Health status endpoint
- Full training trigger
- Best-model lookup per state
- Metrics lookup per state
- Forecast retrieval per state
- Structured JSON responses with FastAPI + Pydantic

## Request Flow

```text
Excel Dataset
   ->
Schema Detection + Validation
   ->
State-wise Resampling + Feature Engineering
   ->
Chronological Train / Validation Split
   ->
Train ARIMA / Prophet / XGBoost / LSTM
   ->
Evaluate RMSE / MAE / MAPE
   ->
Select Best Model
   ->
Persist Model + Save Outputs
   ->
Serve Results via FastAPI
```

## Project Structure

```text
forecasting-system/
├── api/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── data/
│   ├── .gitkeep
│   └── sales.xlsx
├── models/
│   ├── __init__.py
│   ├── arima_model.py
│   ├── prophet_model.py
│   ├── xgboost_model.py
│   └── lstm_model.py
├── outputs/
│   ├── forecasts/
│   ├── metrics/
│   ├── models/
│   └── plots/
├── preprocessing/
│   ├── __init__.py
│   └── feature_engineering.py
├── utils/
│   ├── __init__.py
│   ├── evaluation.py
│   └── helpers.py
├── .gitignore
├── config.py
├── README.md
├── requirements.txt
└── train.py
```

## Dataset Requirements

Place the Excel dataset at:

```text
data/sales.xlsx
```

The loader attempts to detect:

- **Date column labels:** `date`, `ds`, `timestamp`, `order_date`, `week`, `period`
- **State column labels:** `state`, `region`, `province`, `location`, `market`
- **Sales column labels:** `sales`, `sale`, `target`, `revenue`, `amount`, `y`

## Validation Rules

The pipeline validates the following before training:

- Empty dataset after normalization
- Invalid or fully missing date column
- Empty state labels
- Duplicate `state + date` records in the raw dataset
- Duplicate dates after state-level preprocessing
- Insufficient historical records for a state
- Missing forecast artifacts when API requests are made

## Model Training Logic

For each state:

1. Normalize and sort historical data
2. Resample to daily frequency
3. Create lag and rolling features
4. Split data chronologically:

```python
train = df.iloc[:-56]
validation = df.iloc[-56:]
```

5. Train all four mandatory models
6. Evaluate each model using:
   - `RMSE`
   - `MAE`
   - `MAPE`
7. Select the best model by lowest `RMSE`
8. Refit the best model on the full state history
9. Generate and save the next `56-day` forecast

## API Endpoints

### `GET /`

Returns service health status.

Sample response:

```json
{
  "status": "ok",
  "service": "forecasting-system"
}
```

### `POST /train`

Triggers full training for all eligible states.

Sample response:

```json
{
  "status": "success",
  "message": "Training completed successfully.",
  "trained_states": ["California", "Texas"],
  "best_models": {
    "California": "xgboost",
    "Texas": "prophet"
  }
}
```

### `GET /forecast/{state}`

Returns the next `56-day` forecast for a specific state.

Sample response:

```json
{
  "state": "California",
  "horizon_days": 56,
  "best_model": "xgboost",
  "forecast": [
    {
      "date": "2025-01-01",
      "forecast": 1250.44
    },
    {
      "date": "2025-01-02",
      "forecast": 1239.18
    }
  ]
}
```

### `GET /best-model/{state}`

Returns the selected best model and its validation metrics.

Sample response:

```json
{
  "state": "California",
  "best_model": "xgboost",
  "metrics": {
    "rmse": 118.3321,
    "mae": 95.2844,
    "mape": 8.1203
  }
}
```

### `GET /metrics/{state}`

Returns validation metrics for all trained models for that state.

Sample response:

```json
{
  "state": "California",
  "metrics": {
    "arima": {
      "rmse": 140.21,
      "mae": 109.11,
      "mape": 9.53
    },
    "prophet": {
      "rmse": 121.77,
      "mae": 97.45,
      "mape": 8.44
    },
    "xgboost": {
      "rmse": 118.33,
      "mae": 95.28,
      "mape": 8.12
    },
    "lstm": {
      "rmse": 130.56,
      "mae": 101.07,
      "mape": 8.98
    }
  }
}
```

## CLI Usage

Run from the `forecasting-system` directory.

### Inspect dataset

```bash
python train.py --inspect
```

### Dry run on one sample state

```bash
python train.py --dry-run
```

### Dry run on a specific state

```bash
python train.py --dry-run --state California
```

### Full training

```bash
python train.py
```

### Run API

```bash
uvicorn api.main:app --reload
```

## Setup Instructions

### 1. Create virtual environment

```bash
python -m venv venv
```

### 2. Activate environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add dataset

Copy the Excel file into:

```text
data/sales.xlsx
```

### 5. Inspect and train

```bash
python train.py --inspect
python train.py --dry-run
python train.py
```

## Output Artifacts

Generated outputs are saved under `outputs/`:

- `outputs/forecasts/<state>_future_forecast.csv`
- `outputs/forecasts/<state>_<model>_validation.csv`
- `outputs/plots/<state>_<model>_validation.png`
- `outputs/plots/<state>_future_forecast.png`
- `outputs/metrics/all_metrics.json`
- `outputs/metrics/best_models.json`
- `outputs/models/<state>/...`

## Logging and Error Handling

- Centralized logging is configured in `utils/helpers.py`
- CLI returns JSON-style error messages on failure
- API returns structured HTTP errors using FastAPI exceptions
- Training skips invalid states while continuing for valid ones

## Model Persistence

- Classical and tree-based models are persisted using `pickle`
- LSTM artifacts are persisted using Keras model save format plus `joblib`
- Best-model metadata is stored in `outputs/metrics/best_models.json`

## Screenshots

- `[Placeholder] Swagger UI`
- `[Placeholder] Validation plots`
- `[Placeholder] Future forecast plots`

## Future Improvements

- Add Docker and container-first deployment
- Add background jobs for long-running training
- Add experiment tracking and model registry
- Add richer holiday calendars per geography
- Add authentication and rate limiting
- Add CI/CD and automated test coverage

## Repository Labels / Topics

Suggested GitHub topics for this repository:

- `fastapi`
- `time-series`
- `forecasting`
- `machine-learning`
- `python`
- `xgboost`
- `lstm`
- `prophet`
- `sales-forecasting`

## Tech Stack

- Python
- FastAPI
- Pandas
- NumPy
- Scikit-learn
- Statsmodels
- Prophet
- XGBoost
- TensorFlow / Keras
- Matplotlib
- Uvicorn

