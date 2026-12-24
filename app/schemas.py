"""Pydantic request / response schemas."""

from math import isfinite

from pydantic import BaseModel, Field, field_validator


class PredictionRequest(BaseModel):
    features: list[float] = Field(..., min_length=1, description="Numeric feature vector")
    model_version: str | None = Field(None, description="Optional model version override")
    return_proba: bool = Field(False, description="Also return per-class probabilities (classifiers only)")

    @field_validator("features")
    @classmethod
    def _features_must_be_finite(cls, v: list[float]) -> list[float]:
        # NaN/inf slip through `list[float]` but poison inference: the model
        # returns NaN and the JSON response can't encode it. Reject them here.
        if not all(isfinite(x) for x in v):
            raise ValueError("features must be finite (no NaN or infinity)")
        return v


class BatchPredictionRequest(BaseModel):
    instances: list[list[float]] = Field(..., min_length=1, description="Feature vectors to score in one call")
    model_version: str | None = Field(None, description="Optional model version override")
    return_proba: bool = Field(False, description="Also return per-class probabilities (classifiers only)")

    @field_validator("instances")
    @classmethod
    def _instances_must_be_finite_and_rectangular(cls, v: list[list[float]]) -> list[list[float]]:
        # A batch is one matrix handed to a single model.predict, so the rows
        # have to share a width; a ragged batch would otherwise surface as an
        # opaque numpy error. Finiteness is rejected for the same reason as the
        # single-vector case: NaN/inf poison inference and can't be serialized.
        width = len(v[0])
        if width == 0:
            raise ValueError("each instance must have at least one feature")
        for row in v:
            if len(row) != width:
                raise ValueError("every instance must have the same number of features")
            if not all(isfinite(x) for x in row):
                raise ValueError("features must be finite (no NaN or infinity)")
        return v


class PredictionResponse(BaseModel):
    # A string for a classifier trained on string targets, a number otherwise.
    prediction: float | str
    model_version: str
    latency_ms: float
    # Omitted unless the request set return_proba; one entry per class in the
    # model's class order.
    probabilities: list[float] | None = None
    # The class label for each probabilities entry, in the same order, so a
    # caller can map a probability to its class. Present with probabilities,
    # null when the model exposes no class labels.
    classes: list[float | str] | None = None


class BatchPredictionResponse(BaseModel):
    predictions: list[float | str]
    model_version: str
    latency_ms: float
    # Omitted unless the request set return_proba; one probability row per
    # instance, in the same order as predictions.
    probabilities: list[list[float]] | None = None
    # Class labels shared by every probability row, in column order. Present
    # with probabilities, null when the model exposes no class labels.
    classes: list[float | str] | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class ReloadResponse(BaseModel):
    reloaded: bool
    version: str


class ModelsResponse(BaseModel):
    versions: list[str]
    default: str


class ModelInfoResponse(BaseModel):
    version: str
    is_default: bool
    # Feature vector width the model expects, so a caller can size its request
    # instead of discovering the count from a 422. Null for a model that takes
    # any length (the built-in dummy).
    n_features: int | None = None
    # Whether return_proba will work against this version (it exposes
    # predict_proba), rather than the caller finding out from a 422.
    supports_proba: bool
    # Class labels in the order return_proba emits them, so a caller can tell
    # which probability column is which class before scoring. Null when the
    # version has no predict_proba or records no labels.
    classes: list[float | str] | None = None
