"""Tests for the /predict/batch endpoint and ModelRegistry.predict_batch."""

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.models.dummy import DummyModel
from app.models.registry import ModelRegistry


@pytest.mark.anyio
async def test_batch_scores_every_row_in_order(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict/batch",
            json={"instances": [[0.0, 1.0], [2.0, 2.0], [10.0, 0.0]]},
        )
    assert resp.status_code == 200
    data = resp.json()
    # The dummy returns the per-row mean, so the response pins down both the
    # values and that order is preserved across the batch.
    assert data["predictions"] == [0.5, 2.0, 5.0]
    assert data["model_version"] == "dummy"
    assert "latency_ms" in data


@pytest.mark.anyio
async def test_batch_reports_the_version_it_scored_with(app):
    # Same contract as /predict: the reported model_version is the version the
    # batch was scored under, not a second read of the default taken after the
    # call returns.
    class RecordingRegistry:
        default_version = "production"

        def __init__(self) -> None:
            self.scored_with = "unset"

        def predict_batch(self, instances, version=None):
            self.scored_with = version
            return [0.5 for _ in instances]

    recording = RecordingRegistry()
    app.state.registry = recording

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict/batch", json={"instances": [[1.0, 2.0], [3.0, 4.0]]})

    assert resp.status_code == 200
    assert recording.scored_with == "production"
    assert resp.json()["model_version"] == recording.scored_with


@pytest.mark.anyio
async def test_batch_single_row_matches_predict(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        one = await client.post("/predict", json={"features": [1.0, 2.0, 3.0, 4.0]})
        batch = await client.post("/predict/batch", json={"instances": [[1.0, 2.0, 3.0, 4.0]]})
    assert batch.json()["predictions"] == [one.json()["prediction"]]


@pytest.mark.anyio
async def test_batch_empty_is_422(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict/batch", json={"instances": []})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_batch_ragged_rows_rejected(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict/batch", json={"instances": [[1.0, 2.0], [3.0]]})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_batch_non_finite_rejected(app):
    # Infinity only arrives as a raw JSON literal; it must be refused with a
    # clean 422, the same as the single-vector endpoint does.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict/batch",
            content='{"instances": [[1.0, Infinity]]}',
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_batch_unknown_version_is_404(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict/batch",
            json={"instances": [[1.0]], "model_version": "nonexistent"},
        )
    assert resp.status_code == 404


@pytest.mark.anyio
async def test_batch_wrong_feature_count_is_422(app_with_model):
    # The production pipeline expects 30 features; sklearn raises ValueError on
    # the wrong width, which must surface as a 422 for the whole batch.
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.post(
            "/predict/batch",
            json={"instances": [[1.0, 2.0, 3.0]], "model_version": "production"},
        )
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_batch_return_proba_gives_a_row_per_instance(app_with_model):
    body = {"model_version": "production", "instances": [[0.0] * 30, [1.0] * 30], "return_proba": True}
    async with AsyncClient(transport=ASGITransport(app=app_with_model), base_url="http://test") as client:
        resp = await client.post("/predict/batch", json=body)
    assert resp.status_code == 200
    data = resp.json()
    probs = data["probabilities"]
    assert len(probs) == 2
    assert all(len(row) == 2 and sum(row) == pytest.approx(1.0) for row in probs)
    # One set of class labels covers every row, in the probabilities column order.
    assert data["classes"] == [0.0, 1.0]


@pytest.mark.anyio
async def test_batch_return_proba_on_model_without_proba_is_422(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict/batch", json={"instances": [[1.0, 2.0]], "return_proba": True})
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_batch_non_finite_probability_is_500(app):
    # A non-finite probability in one row would serialize to a null the caller
    # can't tell from a real one, same silent bad answer the single endpoint
    # guards against. The whole batch has to fail, covering the probability
    # rows and not only the labels.
    class NanProbaRegistry:
        default_version = "production"

        def predict_batch_with_proba(self, instances, version=None):
            return [0.0 for _ in instances], [[float("nan"), 0.3] for _ in instances], [0.0, 1.0]

    app.state.registry = NanProbaRegistry()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict/batch",
            json={"instances": [[1.0, 2.0]], "return_proba": True},
        )
    assert resp.status_code == 500


def test_registry_predict_batch_one_call_per_batch():
    registry = ModelRegistry()
    registry.load_default()

    preds = registry.predict_batch([[1.0, 3.0], [4.0, 4.0]])

    assert preds == [2.0, 4.0]


def test_registry_predict_batch_unknown_version_raises_keyerror():
    registry = ModelRegistry()
    registry.load_default()

    with pytest.raises(KeyError):
        registry.predict_batch([[1.0]], version="nonexistent")


def test_registry_predict_batch_matches_single_predict():
    registry = ModelRegistry()
    registry.load_default()

    rows = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    batched = registry.predict_batch(rows)
    one_by_one = [registry.predict(row) for row in rows]

    assert batched == one_by_one


def test_dummy_predict_handles_a_2d_batch():
    # The registry stacks the batch into one 2-D array; the model has to return
    # one prediction per row, not collapse the whole matrix to a single value.
    model = DummyModel()
    out = model.predict(np.array([[1.0, 3.0], [10.0, 20.0]]))
    assert out.tolist() == [2.0, 15.0]


@pytest.mark.anyio
async def test_batch_returns_string_labels(app):
    # Same widening as /predict: a batch scored by a string-labeled classifier
    # comes back as the string labels, one per row, not a float cast that 422s.
    class StringLabelRegistry:
        default_version = "production"

        def predict_batch(self, instances, version=None):
            return ["stay", "churn"]

    app.state.registry = StringLabelRegistry()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/predict/batch", json={"instances": [[1.0, 2.0], [3.0, 4.0]]})
    assert resp.status_code == 200
    assert resp.json()["predictions"] == ["stay", "churn"]
