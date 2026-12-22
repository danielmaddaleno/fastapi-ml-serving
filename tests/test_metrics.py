"""Tests for the /metrics endpoint and PrometheusMiddleware."""

import asyncio

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.middleware.metrics import (
    _LATENCY_BUCKETS,
    PrometheusMiddleware,
    _escape_label_value,
)

# prometheus_client's Histogram.DEFAULT_BUCKETS, minus the +Inf bound the
# middleware appends on its own. Pinned here so the histogram can't quietly
# drift off the default set it claims to expose.
PROMETHEUS_CLIENT_DEFAULT_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    7.5,
    10.0,
)


def test_escape_label_value_escapes_prometheus_special_chars():
    # A path with a double-quote would otherwise close the endpoint="..."
    # label early and corrupt every following line of the scrape.
    assert _escape_label_value('GET_/pre"dict') == 'GET_/pre\\"dict'
    assert _escape_label_value("GET_/a\\b") == "GET_/a\\\\b"
    assert _escape_label_value("GET_/a\nb") == "GET_/a\\nb"
    assert _escape_label_value("GET_/health") == "GET_/health"


@pytest.mark.anyio
async def test_metrics_returns_prometheus_text(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/metrics")

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/plain")
    body = resp.text
    assert "# HELP http_requests_total" in body
    assert "# TYPE http_requests_total counter" in body


@pytest.mark.anyio
async def test_metrics_counts_requests_by_endpoint(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/health")
        await client.get("/health")
        resp = await client.get("/metrics")

    body = resp.text
    assert 'http_requests_total{endpoint="GET_/health",code="200"} 2' in body


@pytest.mark.anyio
async def test_metrics_counts_requests_by_status_code(app):
    # The same route can both succeed and fail; the counter has to keep those
    # apart or there is no way to compute an error rate from the scrape. A
    # dummy prediction returns 200, and pinning an unknown version 404s.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/predict", json={"features": [0.1, 0.2, 0.3]})
        await client.post("/predict", json={"features": [0.1, 0.2], "model_version": "nope"})
        resp = await client.get("/metrics")

    body = resp.text
    assert 'http_requests_total{endpoint="POST_/predict",code="200"} 1' in body
    assert 'http_requests_total{endpoint="POST_/predict",code="404"} 1' in body


@pytest.mark.anyio
async def test_metrics_exposes_latency_histogram(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/health")
        await client.get("/health")
        resp = await client.get("/metrics")

    body = resp.text
    assert "# TYPE http_request_latency_seconds histogram" in body
    # A histogram carries _bucket (with an le label), _sum, and _count series.
    assert 'http_request_latency_seconds_bucket{endpoint="GET_/health",le="0.005"}' in body
    assert 'http_request_latency_seconds_bucket{endpoint="GET_/health",le="+Inf"} 2' in body
    assert 'http_request_latency_seconds_count{endpoint="GET_/health"} 2' in body
    assert 'http_request_latency_seconds_sum{endpoint="GET_/health"}' in body


def test_latency_buckets_match_prometheus_client_defaults():
    # The code and docs promise the latency bounds are prometheus_client's
    # default set so a dashboard built against that library transfers
    # unchanged. Three of the defaults (0.075, 0.75, 7.5) had been dropped, so
    # the le series those bounds produce were missing from every scrape and the
    # promise did not hold.
    assert _LATENCY_BUCKETS == PROMETHEUS_CLIENT_DEFAULT_BUCKETS


@pytest.mark.anyio
async def test_latency_histogram_le_labels_are_exactly_the_bounds(app):
    # Each finite bucket's le label is its bound rendered by str(), and the set
    # of finite le labels in a scrape is exactly the bounds. A second,
    # hand-written list of label strings would pass the earlier bounds check
    # yet still render the wrong le here if it drifted; reading the labels back
    # out of the scrape catches that.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/health")
        resp = await client.get("/metrics")

    body = resp.text
    rendered = set()
    for line in body.splitlines():
        if line.startswith('http_request_latency_seconds_bucket{endpoint="GET_/health"'):
            le = line.split('le="', 1)[1].split('"', 1)[0]
            rendered.add(le)

    assert rendered == {str(bound) for bound in _LATENCY_BUCKETS} | {"+Inf"}


@pytest.mark.anyio
async def test_latency_buckets_are_cumulative_and_capped_by_count(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for _ in range(3):
            await client.get("/health")
        resp = await client.get("/metrics")

    counts = []
    for line in resp.text.splitlines():
        if line.startswith('http_request_latency_seconds_bucket{endpoint="GET_/health"'):
            counts.append(int(line.rsplit(" ", 1)[1]))

    # Cumulative buckets never decrease as le grows, and the final +Inf bucket
    # accounts for every observation.
    assert counts == sorted(counts)
    assert counts[-1] == 3


@pytest.mark.anyio
async def test_metrics_disabled_unroutes_endpoint_and_timing(model_path, monkeypatch):
    # ML_ENABLE_METRICS=false drops PrometheusMiddleware, which both serves
    # /metrics and stamps the X-Process-Time header. With it gone, /metrics has
    # no route left (404) and ordinary responses carry no timing header, while
    # the rest of the app keeps working.
    from app.config import settings
    from app.main import create_app

    monkeypatch.setattr(settings, "enable_metrics", False)
    disabled_app = create_app()
    async with disabled_app.router.lifespan_context(disabled_app):
        async with AsyncClient(transport=ASGITransport(app=disabled_app), base_url="http://test") as client:
            metrics_resp = await client.get("/metrics")
            health_resp = await client.get("/health")

    assert metrics_resp.status_code == 404
    assert health_resp.status_code == 200
    assert "x-process-time" not in health_resp.headers


@pytest.mark.anyio
async def test_metrics_enabled_by_default_stamps_timing(app):
    # The flipside: with metrics on (the default), the middleware is present
    # and every response carries the X-Process-Time header it sets.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")

    assert "x-process-time" in resp.headers


@pytest.mark.anyio
async def test_in_progress_gauge_is_exposed_and_zero_when_idle(app):
    # The gauge is always present, and once a request has returned nothing is
    # in flight, so it reads 0. The /metrics scrape itself returns before the
    # count goes up, so it never counts itself.
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        await client.get("/health")
        resp = await client.get("/metrics")

    body = resp.text
    assert "# TYPE http_requests_in_progress gauge" in body
    assert "http_requests_in_progress 0" in body


@pytest.mark.anyio
async def test_in_progress_gauge_counts_a_request_still_in_flight():
    # A request parked inside the middleware must show up in the gauge while it
    # is still running, which is the whole point: the request counter and the
    # latency histogram only move once it finishes. Hold a route open on an
    # event, scrape mid-flight, then release it and confirm the gauge unwinds.
    entered = asyncio.Event()
    release = asyncio.Event()

    inflight_app = FastAPI()
    inflight_app.add_middleware(PrometheusMiddleware)

    @inflight_app.get("/slow")
    async def slow() -> dict[str, bool]:
        entered.set()
        await release.wait()
        return {"ok": True}

    transport = ASGITransport(app=inflight_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        slow_request = asyncio.create_task(client.get("/slow"))
        await entered.wait()

        during = await client.get("/metrics")
        assert "http_requests_in_progress 1" in during.text

        release.set()
        await slow_request

        after = await client.get("/metrics")

    assert "http_requests_in_progress 0" in after.text


@pytest.mark.anyio
async def test_metrics_counts_unhandled_exception_as_500():
    # A route that raises rather than returns gets its 500 from
    # ServerErrorMiddleware, above PrometheusMiddleware. The counter has to
    # record that 500 anyway, or the code=~"5.." error rate silently drops the
    # worst failures. Build a minimal app so we can mount a route that raises.
    raising_app = FastAPI()
    raising_app.add_middleware(PrometheusMiddleware)

    @raising_app.get("/boom")
    async def boom():
        raise RuntimeError("unhandled")

    transport = ASGITransport(app=raising_app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/boom")
        assert resp.status_code == 500
        metrics = await client.get("/metrics")

    assert 'http_requests_total{endpoint="GET_/boom",code="500"} 1' in metrics.text
    assert 'http_request_latency_seconds_count{endpoint="GET_/boom"} 1' in metrics.text


@pytest.mark.anyio
async def test_metrics_state_does_not_leak_across_apps(app):
    # A second app, built the same way conftest builds `app`, must start
    # with its own empty counters rather than inheriting the first app's
    # request count. This is what moving PrometheusMiddleware's counters
    # off the class and onto the instance actually buys us.
    from app.main import create_app

    other_app = create_app()
    async with other_app.router.lifespan_context(other_app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            await client.get("/health")

        async with AsyncClient(transport=ASGITransport(app=other_app), base_url="http://test") as client:
            resp = await client.get("/metrics")

    assert 'endpoint="GET_/health"' not in resp.text
