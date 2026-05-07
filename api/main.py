from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from api.schemas import BestModelResponse, ErrorResponse, ForecastResponse, HealthResponse, MetricsResponse, TrainResponse
from train import ForecastTrainingService
from utils.helpers import get_logger


LOGGER = get_logger("forecasting.api")
app = FastAPI(
    title="Time Series Forecasting Service",
    version="1.0.0",
    description="Production-style FastAPI service for multi-model state-level sales forecasting.",
)
service = ForecastTrainingService()


@app.get("/", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", service="forecasting-system")


@app.post(
    "/train",
    response_model=TrainResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    tags=["Training"],
)
def train_models() -> TrainResponse:
    """Run the full training pipeline for every state."""
    try:
        result = service.train_all_states()
        return TrainResponse(**result)
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.exception("Training API validation failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Training API failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get(
    "/forecast/{state}",
    response_model=ForecastResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Forecast"],
)
def get_forecast(state: str) -> ForecastResponse:
    """Return the saved 56-day forecast for one state."""
    try:
        result = service.get_forecast(state)
        return ForecastResponse(**result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get(
    "/best-model/{state}",
    response_model=BestModelResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Metadata"],
)
def get_best_model(state: str) -> BestModelResponse:
    """Return the winning model and metrics for one state."""
    try:
        result = service.get_best_model(state)
        return BestModelResponse(state=state, best_model=result["best_model"], metrics=result["metrics"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get(
    "/metrics/{state}",
    response_model=MetricsResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Metadata"],
)
def get_metrics(state: str) -> MetricsResponse:
    """Return metrics for all trained models for one state."""
    try:
        metrics = service.get_metrics(state)
        return MetricsResponse(state=state, metrics=metrics)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.exception_handler(Exception)
def unhandled_exception_handler(_, exc: Exception) -> JSONResponse:
    """Convert unhandled exceptions into a generic JSON error response."""
    LOGGER.exception("Unhandled API error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})
