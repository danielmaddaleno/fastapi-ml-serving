"""Tests for the /predict and /reload endpoints."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import settings


@pytest.mark.anyio
async def test_predict_success(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0, 3.0, 4.0]})
    assert resp.status_code == 200
    data = resp.json()
    assert "prediction" in data
    assert "latency_ms" in data
    assert data["model_version"] == "dummy"


@pytest.mark.anyio
async def test_predict_empty_features(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": []})
    assert resp.status_code == 422  # validation error


@pytest.mark.anyio
async def test_predict_non_finite_features_rejected(app):
    # Infinity/NaN can only arrive as raw JSON literals (json.loads accepts
    # them). The validator rejects the vector, and the response must stay a
    # clean 422 rather than crashing the error handler while echoing "inf".
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict",
            content='{"features": [1.0, Infinity]}',
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 422
    assert resp.json()["detail"][0]["loc"] == ["body", "features"]


@pytest.mark.anyio
async def test_predict_reports_the_version_it_scored_with(app):
    # The response's model_version has to be the version the registry actually
    # scored under. Resolving the default a second time after inference could
    # name a different model if a reload moved the default in between, so the
    # route must report the same value it passed to predict. Here the registry
    # records what version reached it; the stand-in default would differ from
    # the None an unpinned request used to forward.
    class RecordingRegistry:
        default_version = "production"

        def __init__(self) -> None:
            self.scored_with = "unset"

        def predict(self, features, version=None):
            self.scored_with = version
            return 0.5

    recording = RecordingRegistry()
    app.state.registry = recording

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0]})

    assert resp.status_code == 200
    assert recording.scored_with == "production"
    assert resp.json()["model_version"] == recording.scored_with


@pytest.mark.anyio
async def test_predict_unknown_version(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict",
            json={"features": [1.0], "model_version": "nonexistent"},
        )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_predict_wrong_feature_count_is_422(app, tmp_path):
    # Load a real model that expects a fixed number of features (the breast
    # cancer pipeline expects 30), then send a vector of the wrong length.
    # sklearn raises ValueError, which the route should surface as a 422
    # client error rather than a 500.
    from scripts.train_toy_model import train

    model_path = tmp_path / "model.joblib"
    train(model_path, random_state=0)
    app.state.registry.load("production", model_path)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict",
            json={"features": [1.0, 2.0, 3.0], "model_version": "production"},
        )
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_predict_return_proba_includes_class_probabilities(app_with_model):
    # The trained logistic regression exposes predict_proba, so return_proba
    # yields a full probability row alongside the label.
    body = {"model_version": "production", "features": [0.0] * 30, "return_proba": True}
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.post("/predict", json=body)
    assert resp.status_code == 200
    data = resp.json()
    probs = data["probabilities"]
    classes = data["classes"]
    assert len(probs) == 2
    assert sum(probs) == pytest.approx(1.0)
    # classes names the class each probability belongs to, in the same order,
    # so the label maps to its probability without assuming the class order.
    assert classes == [0.0, 1.0]
    assert data["prediction"] == classes[probs.index(max(probs))]


@pytest.mark.anyio
async def test_predict_omits_probabilities_by_default(app_with_model):
    body = {"model_version": "production", "features": [0.0] * 30}
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.post("/predict", json=body)
    assert resp.status_code == 200
    data = resp.json()
    assert data["probabilities"] is None
    # No probability row means there is nothing for classes to label either.
    assert data["classes"] is None


@pytest.mark.anyio
async def test_predict_return_proba_on_model_without_proba_is_422(app):
    # The built-in dummy has no predict_proba. Asking for probabilities is a
    # 422 about the request, not a silent fall back to the label alone.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0], "return_proba": True})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_predict_non_finite_prediction_is_500(app):
    # A model can emit NaN/inf on finite input. The JSON encoder renders that
    # as null, so without a guard the client gets a 200 with prediction=null
    # and no sign anything broke. The route must turn it into a 500 instead.
    class NanRegistry:
        default_version = "production"

        def predict(self, features, version=None):
            return float("nan")

    app.state.registry = NanRegistry()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 500


@pytest.mark.anyio
async def test_predict_non_finite_probability_is_500(app):
    # The label can be finite while a probability in the same response is not
    # (predict_proba goes non-finite the same way predict can). That row would
    # otherwise serialize to a null the caller can't distinguish from a real
    # probability, so it has to fail the request too, not just the label.
    class NanProbaRegistry:
        default_version = "production"

        def predict_with_proba(self, features, version=None):
            return 0.0, [float("nan"), 0.3], [0.0, 1.0]

    app.state.registry = NanProbaRegistry()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0], "return_proba": True})
    assert resp.status_code == 500


@pytest.mark.anyio
async def test_reload_unknown_version(app):
    # "dummy" was built in memory, not loaded from a file, so there is
    # nothing on disk to re-read.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/reload", params={"version": "dummy"})
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_reload_missing_version(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/reload", params={"version": "nope"})
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_reload_requires_token_when_configured(app, monkeypatch):
    # With ML_RELOAD_TOKEN set, the auth check runs before the handler, so a
    # request with no credentials is rejected (401) regardless of version.
    monkeypatch.setattr(settings, "reload_token", "s3cret")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/reload", params={"version": "production"})
    assert resp.status_code == 401


@pytest.mark.anyio
async def test_reload_rejects_wrong_token(app, monkeypatch):
    monkeypatch.setattr(settings, "reload_token", "s3cret")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/reload",
            params={"version": "production"},
            headers={"Authorization": "Bearer wrong"},
        )
    assert resp.status_code == 401


@pytest.mark.anyio
async def test_reload_corrupt_artifact_returns_503_and_keeps_serving(app_with_model, model_path):
    # The fixture loaded "production" from model_path. Overwrite that file with
    # bytes joblib can't read, as a mid-write retrain would, then reload: the
    # route answers 503 instead of a bare 500, and the previously loaded model
    # keeps serving predictions.
    body = {"model_version": "production", "features": [0.0] * 30}
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        assert (await client.post("/predict", json=body)).status_code == 200

        model_path.write_bytes(b"corrupt artifact")
        resp = await client.post("/reload", params={"version": "production"})
        assert resp.status_code == 503

        assert (await client.post("/predict", json=body)).status_code == 200


@pytest.mark.anyio
async def test_reload_accepts_matching_token(app_with_model, monkeypatch):
    # The matching bearer token gets past the gate, and the production model
    # loaded by the fixture is re-read from its path.
    monkeypatch.setattr(settings, "reload_token", "s3cret")
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.post(
            "/reload",
            params={"version": "production"},
            headers={"Authorization": "Bearer s3cret"},
        )
    assert resp.status_code == 200
    assert resp.json() == {"reloaded": True, "version": "production"}


@pytest.mark.anyio
async def test_predict_returns_a_string_label(app):
    # A classifier trained on string targets predicts a string. The route used
    # to assume a numeric label and float()-cast it to a 422; it now rides
    # through to the response unchanged.
    class StringLabelRegistry:
        default_version = "production"

        def predict(self, features, version=None):
            return "churn"

    app.state.registry = StringLabelRegistry()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] == "churn"
    assert data["model_version"] == "production"


@pytest.mark.anyio
async def test_predict_proba_carries_string_class_labels(app):
    # return_proba against a string-labeled classifier: the probability row is
    # still numeric, but the label and the class names it lines up with are
    # strings. The non-finite guard runs over the numbers only, so a string
    # label does not trip it.
    class StringProbaRegistry:
        default_version = "production"

        def predict_with_proba(self, features, version=None):
            return "churn", [0.2, 0.8], ["stay", "churn"]

    app.state.registry = StringProbaRegistry()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict", json={"features": [1.0, 2.0], "return_proba": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] == "churn"
    assert data["classes"] == ["stay", "churn"]
    assert data["probabilities"] == [0.2, 0.8]
