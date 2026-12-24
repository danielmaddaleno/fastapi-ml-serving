![Tests](https://github.com/danielmaddaleno/fastapi-ml-serving/actions/workflows/tests.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

# fastapi-ml-serving

A small FastAPI service for serving a scikit-learn model: a versioned model
registry, health/readiness probes, hot reload from disk, and a hand-rolled
Prometheus `/metrics` endpoint. No async I/O to speak of (the model lives in
memory), but inference still runs off the event loop in a worker thread so
one slow prediction doesn't stall every other request in flight.

## Run it

```bash
pip install -r requirements.txt
python scripts/train_toy_model.py   # optional: writes artifacts/model.joblib
uvicorn app.main:app --reload
```

The training step is optional. Skip it and the app still starts, serving a
built-in dummy model (`app/models/dummy.py`, returns the mean of the input
vector) under version `"dummy"`. Run it and you also get a real
`LogisticRegression` fit on scikit-learn's breast cancer dataset, loaded as
version `"production"` and used as the default for requests that don't pin a
version.

Until that artifact loads, `/ready` answers 503. The dummy keeps `/predict`
and `/health` responding so you can look at the service, but it is not a
model to route traffic to, so the readiness probe does not count it.

With no artifact on disk the default is the dummy:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, 0.5, 0.3, 0.8]}'
# {"prediction":0.425,"model_version":"dummy","latency_ms":0.22}
```

The dummy model accepts any feature vector length. The trained one expects
the 30 features from `sklearn.datasets.load_breast_cancer`:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"model_version": "production", "features": [17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]}'
# {"prediction":0.0,"model_version":"production","latency_ms":0.63}
```

`GET /models` lists what you can pin, so you don't have to guess a version
and get a 404:

```bash
curl http://localhost:8000/models
# {"versions":["dummy","production"],"default":"production"}
```

`GET /models/{version}` describes one of them, so you can size a request to
match before sending it rather than reading the feature count off a 422.
`n_features` is how wide a vector that version expects (null when it takes
any length, as the dummy does), `supports_proba` says whether `return_proba`
will work, and `classes` lists the class labels in the order a `return_proba`
response puts them, so you can pick the column to threshold on before scoring
anything (null when the version has no probabilities to report):

```bash
curl http://localhost:8000/models/production
# {"version":"production","is_default":true,"n_features":30,"supports_proba":true,"classes":[0.0,1.0]}
```

To score more than one row, post them to `/predict/batch` as `instances`
(each the same length) and get predictions back in the same order, from a
single vectorized model call rather than one request per row:

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"instances": [[0.1, 0.5, 0.3, 0.8], [0.2, 0.2, 0.2, 0.2]]}'
# {"predictions":[0.425,0.2],"model_version":"dummy","latency_ms":0.28}
```

By default `/predict` returns only the predicted label. Set `return_proba`
to also get the per-class probability row, plus `classes`, the class label
for each entry in that row, so a client can tell which probability belongs
to which class and threshold or rank on the one it cares about instead of
the argmax alone. It works on `/predict/batch` too (one probability row per
instance, one shared `classes` list). A model without `predict_proba`,
including the built-in dummy, answers 422:

The toy model has numeric labels (`0`/`1`), so `prediction` and `classes`
come back as numbers above. A classifier trained on string targets (say
`"benign"`/`"malignant"`) predicts those strings, and `prediction` and
`classes` are the strings instead.

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"model_version": "production", "return_proba": true, "features": [17.99,10.38,122.8,1001,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189]}'
# {"prediction":0.0,"model_version":"production","latency_ms":0.71,"probabilities":[0.999,0.001],"classes":[0.0,1.0]}
```

## Endpoints

| Method | Path | What it does |
|---|---|---|
| `GET` | `/health` | Liveness: always 200, plus whether the trained model is loaded and the default version |
| `GET` | `/ready` | 200 once the trained model is loaded, 503 before that |
| `GET` | `/models` | List the loaded versions and which one is the default |
| `GET` | `/models/{version}` | Describe one version: expected feature count, whether it supports `return_proba`, and its class labels in probability-column order |
| `POST` | `/predict` | Run inference on one feature vector, optionally pinning `model_version` and requesting `return_proba` |
| `POST` | `/predict/batch` | Score many feature vectors in one call (`instances`), one vectorized model call; `return_proba` supported |
| `POST` | `/reload?version=production` | Re-read a model from its original file path, no restart |
| `GET` | `/metrics` | Request counts and a latency histogram, Prometheus text format |

`PredictionResponse` from the OpenAPI schema FastAPI generates at `/docs`:

```json
{
  "title": "PredictionResponse",
  "type": "object",
  "required": ["prediction", "model_version", "latency_ms"],
  "properties": {
    "prediction": {"anyOf": [{"type": "number"}, {"type": "string"}], "title": "Prediction"},
    "model_version": {"type": "string", "title": "Model Version"},
    "latency_ms": {"type": "number", "title": "Latency Ms"},
    "probabilities": {
      "anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}],
      "title": "Probabilities",
      "description": "Per-class probabilities, present only when return_proba was set"
    },
    "classes": {
      "anyOf": [{"type": "array", "items": {"anyOf": [{"type": "number"}, {"type": "string"}]}}, {"type": "null"}],
      "title": "Classes",
      "description": "Class label for each probabilities entry, in the same order"
    }
  }
}
```

## How a request flows

1. `app/main.py` builds the `FastAPI` app. On startup, the lifespan handler
   loads the dummy model, then tries `settings.model_path`
   (`artifacts/model.joblib`, overridable via `ML_MODEL_PATH`) and loads
   that too if the file is there. If that load fails (truncated file, or one
   pickled by an incompatible sklearn build) it is logged and startup
   continues on the dummy, with `/ready` still at 503.
2. `POST /predict` validates the body against `PredictionRequest`
   (`app/schemas.py`), then hands off to `ModelRegistry.predict`
   (`app/models/registry.py`) via `asyncio.to_thread` so the sklearn call
   doesn't block the event loop.
3. `POST /reload` calls `joblib.load` again on the same path a version was
   first loaded from. Useful after retraining without a redeploy; it does
   not discover new files, only re-reads known ones. When `ML_RELOAD_TOKEN`
   is set the request must carry a matching `Authorization: Bearer` header.
4. `PrometheusMiddleware` (`app/middleware/metrics.py`) wraps every request,
   timing it and bumping a per-endpoint counter, unless the path is
   `/metrics` itself.

See [docs/metrics.md](docs/metrics.md) for the actual `/metrics` output and
what it does and doesn't track.

## Project layout

```
app/
  main.py             FastAPI app factory and lifespan (model loading)
  config.py           Settings, read from ML_-prefixed env vars
  schemas.py          Request / response Pydantic models
  models/
    registry.py       ModelRegistry: load, reload, predict, version
    dummy.py          Built-in fallback model
  routes/
    predict.py        POST /predict, POST /reload
    health.py         GET /health, GET /ready
  middleware/
    metrics.py        Prometheus-text /metrics
scripts/
  train_toy_model.py  Trains and writes artifacts/model.joblib
tests/                pytest + httpx, one file per router/module
Dockerfile            Multi-stage build
docker-compose.yml
```

## Configuration

Everything is an environment variable, `ML_`-prefixed, read by
`app/config.py`'s `Settings` (pydantic-settings):

| Variable | Default | Meaning |
|---|---|---|
| `ML_MODEL_PATH` | `artifacts/model.joblib` | Where the lifespan looks for a trained model |
| `ML_MODEL_VERSION` | `1.0.0` | Free-text version label, not currently surfaced anywhere |
| `ML_LOG_LEVEL` | `INFO` | Passed through to `logging` |
| `ML_RELOAD_TOKEN` | (unset) | When set, `/reload` requires `Authorization: Bearer <this value>` |
| `ML_MAX_REQUEST_BYTES` | `1048576` | Reject a request body larger than this with 413; set to 0 to disable |
| `ML_WORKERS` | `1` | Not read by the app itself; set uvicorn's `--workers` separately if you scale out |
| `ML_ENABLE_METRICS` | `true` | Mount the metrics middleware and `/metrics`; set false to drop both (no timing, `/metrics` returns 404) |

`ML_WORKERS` exists on `Settings` but nothing reads it: scaling out is the
server's job, so set uvicorn's `--workers` instead. Listed here rather than
hidden, since that's the honest state of the code.

## Docker

```bash
python scripts/train_toy_model.py   # optional, see docker-compose.yml
docker compose up --build
```

`Dockerfile` is two stages: a `builder` that installs dependencies with
`pip install --user`, and a `runtime` stage that copies only that installed
`.local` directory plus `app/` into a fresh `python:3.11-slim`, running as a
non-root user. No compilers or build headers end up in the final image.
`artifacts/` is not baked in at build time (it's gitignored, may not exist
yet); `docker-compose.yml` mounts it read-only instead, so retraining on the
host and restarting the container is enough to pick up a new model.

## Development

```bash
make install-dev  # requirements-dev.txt + editable install
make train         # writes artifacts/model.joblib
make test          # pytest -v
make lint          # black --check + flake8 + mypy
make format        # black + isort
```

`requirements.txt` is runtime-only (what the app imports to run);
`requirements-dev.txt` adds test and lint tooling on top of it.

## Known gaps

- `ModelRegistry` locks its in-memory state, so a `/reload` and a `/predict`
  on different worker threads stay consistent. The lock stops at the process
  edge, though: each uvicorn worker keeps its own copy, so a `/reload` on one
  worker leaves the others serving the model they already had.
- `/reload` is unauthenticated by default. Set `ML_RELOAD_TOKEN` to require
  an `Authorization: Bearer <token>` header on every reload; leave it unset
  only in a trusted or demo environment.
- The request body cap (`ML_MAX_REQUEST_BYTES`, 1 MiB by default) is counted
  on the bytes actually received, so it holds even when `Content-Length` is
  absent or understated. It bounds the raw body, not the parsed vector: a
  payload under the cap with an unreasonable feature count still reaches the
  model, so size `ML_MAX_REQUEST_BYTES` for the largest vector you expect.

## License

MIT
