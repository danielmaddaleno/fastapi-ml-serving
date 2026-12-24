"""Prediction and model-reload endpoints."""

import asyncio
import logging
import math
import secrets
import time
from collections.abc import Iterable

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.config import settings
from app.models.registry import ModelReloadError, ProbabilityNotSupported
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelInfoResponse,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
    ReloadResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _inference_error(exc: Exception) -> HTTPException:
    """Map an exception raised by a registry inference call to an HTTP error.

    KeyError means the pinned version was never loaded (404). ValueError is
    sklearn rejecting the input, most often a wrong feature count (422).
    Anything else is unexpected: log it server-side, but keep the raw text out
    of the response since it can expose internals.
    """
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ProbabilityNotSupported):
        # The version resolved fine but can't produce probabilities, so it's a
        # 422 about the request's return_proba, not a missing-model 404.
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=422, detail=str(exc))
    logger.exception("Unexpected error during inference")
    return HTTPException(status_code=500, detail="Internal error during inference")


def _reject_non_finite(values: Iterable[float | str], version: str) -> None:
    """Fail with a 500 if the model emitted a non-finite output value.

    A model can return NaN/inf under numerical instability even on finite
    input. The JSON encoder renders those as null, so the client gets a 200
    whose prediction (or a probability) reads as null, a silent bad answer it
    can't tell from a real one. This guards the label and, when return_proba
    was set, the probability row that rides the same response: predict_proba
    can go non-finite the same way predict can.

    A string label from a classifier trained on string targets can't be
    non-finite, so only the numeric outputs are checked.
    """
    numbers = [v for v in values if isinstance(v, (int, float))]
    if not all(math.isfinite(v) for v in numbers):
        logger.error("Model %s produced a non-finite output", version)
        raise HTTPException(status_code=500, detail="Model produced a non-finite prediction")


def _require_reload_token(authorization: str | None = Header(default=None)) -> None:
    """Gate /reload behind a bearer token when ML_RELOAD_TOKEN is set.

    Unset, the endpoint stays open so the demo keeps working. Set, each reload
    must send Authorization: Bearer <token>, compared in constant time so a
    wrong token leaks nothing through timing.
    """
    expected = settings.reload_token
    if not expected:
        return
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing reload token")


@router.get("/models", response_model=ModelsResponse)
async def list_models(request: Request) -> ModelsResponse:
    """List the versions loaded in the registry and the default one.

    /predict and /reload take a version to pin, but nothing told a caller
    which versions are loadable; /health surfaces only the default. Return the
    set so clients and operators can pick a version instead of guessing and
    getting a 404.
    """
    registry = request.app.state.registry
    return ModelsResponse(versions=registry.versions, default=registry.default_version)


@router.get("/models/{version}", response_model=ModelInfoResponse)
async def model_info(request: Request, version: str) -> ModelInfoResponse:
    """Describe one loaded version: its feature count and proba support.

    /models says which versions exist; this says enough about one to call it
    right the first time. A caller reads the expected feature width and whether
    return_proba is available here, instead of sizing a request by trial and
    reading the answer off a 422.
    """
    registry = request.app.state.registry
    try:
        info = registry.describe(version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ModelInfoResponse(
        version=info.version,
        is_default=info.version == registry.default_version,
        n_features=info.n_features,
        supports_proba=info.supports_proba,
        classes=info.classes,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, payload: PredictionRequest) -> PredictionResponse:
    registry = request.app.state.registry
    # Pin the version once and both score and report under it. The response's
    # model_version names the model that produced the number, so it has to be
    # the value handed to predict, not a fresh read of the default taken after
    # inference that a /reload on another worker thread could have moved.
    version = payload.model_version or registry.default_version
    start = time.perf_counter()
    try:
        # registry.predict() is a synchronous, CPU-bound sklearn call. Running
        # it inline would block the event loop for the duration of inference,
        # so it goes to a worker thread and the route awaits the result.
        if payload.return_proba:
            prediction, probabilities, classes = await asyncio.to_thread(
                registry.predict_with_proba, payload.features, version
            )
        else:
            prediction = await asyncio.to_thread(registry.predict, payload.features, version)
            probabilities = None
            classes = None
    except Exception as exc:
        raise _inference_error(exc) from exc

    outputs = [prediction, *probabilities] if probabilities is not None else [prediction]
    _reject_non_finite(outputs, version)

    latency_ms = (time.perf_counter() - start) * 1000
    return PredictionResponse(
        prediction=prediction,
        model_version=version,
        latency_ms=round(latency_ms, 3),
        probabilities=probabilities,
        classes=classes,
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: Request, payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Score many feature vectors in one request.

    One round trip and one vectorized model.predict for the whole batch,
    instead of a request per row. Version resolution and error mapping match
    /predict, and predictions come back in the order the instances were sent.
    """
    registry = request.app.state.registry
    version = payload.model_version or registry.default_version
    start = time.perf_counter()
    try:
        if payload.return_proba:
            predictions, probabilities, classes = await asyncio.to_thread(
                registry.predict_batch_with_proba, payload.instances, version
            )
        else:
            predictions = await asyncio.to_thread(registry.predict_batch, payload.instances, version)
            probabilities = None
            classes = None
    except Exception as exc:
        raise _inference_error(exc) from exc

    outputs = list(predictions)
    if probabilities is not None:
        outputs += [p for row in probabilities for p in row]
    _reject_non_finite(outputs, version)

    latency_ms = (time.perf_counter() - start) * 1000
    return BatchPredictionResponse(
        predictions=predictions,
        model_version=version,
        latency_ms=round(latency_ms, 3),
        probabilities=probabilities,
        classes=classes,
    )


@router.post("/reload", response_model=ReloadResponse, dependencies=[Depends(_require_reload_token)])
async def reload_model(request: Request, version: str = "production") -> ReloadResponse:
    """Re-read a model from disk without restarting the process.

    Lets you retrain and drop a new `artifacts/model.joblib` in place, then
    pick up the change with a single call instead of a deploy.
    """
    registry = request.app.state.registry
    try:
        reloaded = await asyncio.to_thread(registry.reload, version)
    except ModelReloadError as exc:
        # The new artifact on disk can't be read right now (a retrain writing
        # it, or an incompatible pickle). The previous model is untouched and
        # still serving, so answer 503 to say "try again" rather than 500.
        raise HTTPException(
            status_code=503,
            detail=f"Model version '{version}' could not be reloaded; previous model still serving",
        ) from exc
    if not reloaded:
        raise HTTPException(
            status_code=404,
            detail=f"Model version '{version}' was not loaded from a file",
        )
    return ReloadResponse(reloaded=True, version=version)
