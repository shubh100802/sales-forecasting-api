from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str


class TrainResponse(BaseModel):
    status: str
    message: str
    trained_states: List[str]
    best_models: Dict[str, str]


class ForecastPoint(BaseModel):
    date: str
    forecast: float


class ForecastResponse(BaseModel):
    state: str
    horizon_days: int = Field(..., description="Forecast horizon in days")
    best_model: str
    forecast: List[ForecastPoint]


class BestModelResponse(BaseModel):
    state: str
    best_model: str
    metrics: Dict[str, float]


class MetricsResponse(BaseModel):
    state: str
    metrics: Dict[str, Dict[str, float]]


class ErrorResponse(BaseModel):
    detail: str

