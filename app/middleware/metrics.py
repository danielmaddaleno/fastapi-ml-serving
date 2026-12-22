"""Lightweight Prometheus-style metrics middleware."""

from __future__ import annotations

import time
from collections import defaultdict

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response
from starlette.types import ASGIApp

# Upper bounds (seconds) for the latency histogram, matching
# prometheus_client.Histogram's defaults so existing dashboards and
# histogram_quantile() queries transfer unchanged. The le label on each
# bucket line is this bound rendered by str(), so the bounds are the one
# place a bucket is defined: a parallel list of label strings would mislabel
# the histogram the moment it drifted from the bounds here.
_LATENCY_BUCKETS: tuple[float, ...] = (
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


def _escape_label_value(value: str) -> str:
    """Escape a string for use as a Prometheus label value.

    The exposition format requires backslash, double-quote, and newline to be
    escaped inside a label value. Request paths can legitimately contain a
    double-quote (e.g. a probe hitting ``/pre"dict``), and interpolating one
    raw would close the ``endpoint="..."`` quote early and corrupt the whole
    ``/metrics`` payload, so every scrape after it fails to parse.
    """
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Collects request count and a latency histogram per endpoint.

    The request count is split by response status code as well as endpoint, so
    error rate (how many requests returned 5xx/4xx) is derivable from the
    scrape; the latency histogram stays per endpoint, since a latency
    distribution sliced per status code is rarely what a dashboard wants.

    Exposes a ``/metrics`` endpoint in Prometheus text format. Counters live
    on the middleware instance, not on the class, so each app (and each test
    that builds its own app) gets an independent set of counters instead of
    sharing global state across every FastAPI instance in the process.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)
        self._request_count: dict[tuple[str, int], int] = defaultdict(int)
        self._latency_sum: dict[str, float] = defaultdict(float)
        self._latency_count: dict[str, int] = defaultdict(int)
        self._latency_buckets: dict[str, list[int]] = defaultdict(lambda: [0] * len(_LATENCY_BUCKETS))
        # Requests currently in flight. The counter and the histogram above only
        # move when a request returns, so a pile-up of slow inferences stays
        # invisible in them until it clears; this gauge shows it while it builds.
        self._in_progress = 0

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path == "/metrics":
            return self._render_metrics()

        start = time.perf_counter()
        # Bracket the whole handling of the request so the gauge reflects what
        # is being worked on right now. finally runs on the raise path too, so
        # an unhandled exception does not strand the count one above zero.
        self._in_progress += 1
        try:
            try:
                response = await call_next(request)
            except Exception:
                # A route that raises returns no response here: the 500 the
                # client receives is synthesized by ServerErrorMiddleware, which
                # sits above this middleware. Recording only call_next's return
                # value would leave those requests out of http_requests_total,
                # so the code=~"5.." error rate in docs/metrics.md would miss
                # unhandled failures. Count it as a 500, then re-raise so the
                # 500 is produced.
                self._record(request, 500, time.perf_counter() - start)
                raise
            elapsed = time.perf_counter() - start
            self._record(request, response.status_code, elapsed)
            response.headers["X-Process-Time"] = f"{elapsed:.4f}"
            return response
        finally:
            self._in_progress -= 1

    def _record(self, request: Request, status_code: int, elapsed: float) -> None:
        # Label by the matched route template (e.g. "/predict"), which the
        # router records on the scope during call_next, rather than the raw
        # request path. An unmatched request (404) has no route, so bucket all
        # of them under one label instead of minting a fresh Prometheus time
        # series per URL. Otherwise anyone probing random paths would grow the
        # /metrics payload without bound and slow every scrape.
        route = request.scope.get("route")
        endpoint = getattr(route, "path", None) or "<unmatched>"
        label = f"{request.method}_{endpoint}"
        # Status code is a second count dimension: a 200 prediction and a 500
        # failure on the same route are different events to alert on. Codes are
        # a small bounded set, so endpoint x code stays bounded the same way
        # the route templating keeps endpoint bounded.
        self._request_count[(label, status_code)] += 1
        self._latency_sum[label] += elapsed
        self._latency_count[label] += 1
        self._observe_latency(label, elapsed)

    def _observe_latency(self, label: str, elapsed: float) -> None:
        # Buckets are cumulative (le = less-than-or-equal), so an observation
        # lands in every bound it is under, not just the tightest one.
        counts = self._latency_buckets[label]
        for i, bound in enumerate(_LATENCY_BUCKETS):
            if elapsed <= bound:
                counts[i] += 1

    def _render_metrics(self) -> PlainTextResponse:
        lines: list[str] = [
            "# HELP http_requests_total Total request count",
            "# TYPE http_requests_total counter",
        ]
        for (label, code), count in self._request_count.items():
            endpoint = _escape_label_value(label)
            lines.append(f'http_requests_total{{endpoint="{endpoint}",code="{code}"}} {count}')

        lines += [
            "# HELP http_request_latency_seconds Request latency distribution",
            "# TYPE http_request_latency_seconds histogram",
        ]
        for label, total in self._latency_count.items():
            endpoint = _escape_label_value(label)
            for bound, bucket_count in zip(_LATENCY_BUCKETS, self._latency_buckets[label]):
                lines.append(
                    f'http_request_latency_seconds_bucket{{endpoint="{endpoint}",le="{bound}"}} {bucket_count}'
                )
            # The +Inf bucket holds every observation, so it equals the count.
            lines.append(f'http_request_latency_seconds_bucket{{endpoint="{endpoint}",le="+Inf"}} {total}')
            lines.append(f'http_request_latency_seconds_sum{{endpoint="{endpoint}"}} {self._latency_sum[label]:.6f}')
            lines.append(f'http_request_latency_seconds_count{{endpoint="{endpoint}"}} {total}')

        # Unlabelled on purpose: the route template is only on the scope once the
        # router has matched the request, which is after this count goes up, so
        # there is no bounded endpoint label to attach at that point.
        lines += [
            "# HELP http_requests_in_progress Requests currently being handled",
            "# TYPE http_requests_in_progress gauge",
            f"http_requests_in_progress {self._in_progress}",
        ]

        return PlainTextResponse("\n".join(lines) + "\n")
