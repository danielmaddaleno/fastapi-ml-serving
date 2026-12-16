"""Tests for the GET /models version-listing endpoint."""

import pytest
from httpx import ASGITransport, AsyncClient


@pytest.mark.anyio
async def test_models_lists_only_the_dummy_before_an_artifact_loads(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["versions"] == ["dummy"]
    assert data["default"] == "dummy"


@pytest.mark.anyio
async def test_models_lists_the_trained_version_and_marks_it_default(app_with_model):
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.get("/models")
    data = resp.json()
    assert data["versions"] == ["dummy", "production"]
    assert data["default"] == "production"


@pytest.mark.anyio
async def test_a_version_from_models_can_be_pinned_on_predict(app_with_model):
    # The point of listing versions is that a caller can pin one and have it
    # accepted, rather than guess and get a 404.
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        listed = await client.get("/models")
        version = listed.json()["versions"][-1]
        features = [0.0] * 30
        predicted = await client.post("/predict", json={"model_version": version, "features": features})
    assert predicted.status_code == 200
    assert predicted.json()["model_version"] == version


@pytest.mark.anyio
async def test_model_info_reports_the_width_a_predict_needs(app_with_model):
    # The feature count from /models/{version} is the one /predict accepts:
    # read it, send a vector that wide, and the call goes through instead of
    # bouncing off a 422.
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        info = await client.get("/models/production")
        data = info.json()
        predicted = await client.post(
            "/predict",
            json={"model_version": "production", "features": [0.0] * data["n_features"]},
        )
    assert info.status_code == 200
    assert data["version"] == "production"
    assert data["is_default"] is True
    assert data["n_features"] == 30
    assert data["supports_proba"] is True
    assert predicted.status_code == 200


@pytest.mark.anyio
async def test_model_info_for_the_dummy_shows_no_fixed_width_or_proba(app_with_model):
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.get("/models/dummy")
    data = resp.json()
    assert resp.status_code == 200
    assert data["is_default"] is False
    assert data["n_features"] is None
    assert data["supports_proba"] is False
    assert data["classes"] is None


@pytest.mark.anyio
async def test_model_info_classes_match_a_proba_response(app_with_model):
    # The classes from /models/{version} are the ones a return_proba response
    # lines its probability columns up by: read the order here, then the
    # probabilities come back in it, so a caller can target a class without a
    # throwaway scored request first.
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        info = await client.get("/models/production")
        scored = await client.post(
            "/predict",
            json={"model_version": "production", "return_proba": True, "features": [0.0] * 30},
        )
    classes = info.json()["classes"]
    assert classes == [0.0, 1.0]
    assert classes == scored.json()["classes"]


@pytest.mark.anyio
async def test_model_info_for_an_unknown_version_is_404(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/models/nope")
    assert resp.status_code == 404
