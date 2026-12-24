"""Model registry: load, cache, and version ML models."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

logger = logging.getLogger(__name__)

# Version the built-in dummy model is registered under. It is a stand-in that
# keeps the service answering, not something to route real traffic to.
FALLBACK_VERSION = "dummy"

# A prediction or class label. sklearn keeps the dtype of the target it was
# fit on, so a classifier trained on strings ("benign"/"malignant", "churn")
# predicts strings. float() would blow up on those, so string labels pass
# through and only numeric ones are coerced to float.
Label = float | str


def _as_label(value: Any) -> Label:
    if isinstance(value, str):  # numpy's str_ is a str subclass, so this catches it too
        return str(value)
    return float(value)


@dataclass(frozen=True)
class ModelInfo:
    """What a caller can learn about a loaded version before scoring with it."""

    version: str
    n_features: int | None
    supports_proba: bool
    # Class labels in predict_proba column order, so a caller can see which
    # class each probability column will be before scoring. None when the
    # model is not a classifier or does not record its classes (the dummy).
    # A label stays a string when the classifier was trained on string
    # targets; numeric labels come back as floats.
    classes: list[Label] | None


class ModelReloadError(RuntimeError):
    """A known version's artifact could not be re-read from its path.

    The file was loadable once (the version has a recorded path), but reading
    it now fails: a retraining job writing it mid-request, or an artifact
    pickled by an incompatible sklearn build. Raised instead of letting the
    joblib error escape as an opaque 500.
    """


class ProbabilityNotSupported(RuntimeError):
    """A probability request hit a model that only exposes ``predict``.

    Regressors, and the built-in dummy, have no ``predict_proba``. The request
    is well formed, so this is a client error about the chosen version rather
    than a server fault, and the route turns it into a 422.
    """


class Predictor(Protocol):
    """Any object that exposes a sklearn-style predict method."""

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class ModelRegistry:
    """In-memory model store with versioning.

    Both /predict and /reload hand their registry calls to a worker thread
    (asyncio.to_thread), so a reload can mutate the store while a prediction
    reads it. A lock serializes the mutations and the reads that walk the
    version dicts, so a concurrent writer can't be seen mid-update.
    It does not reach across processes: each uvicorn worker holds its own
    copy, so a /reload on one worker leaves the others on the old model.
    """

    def __init__(self) -> None:
        self._models: dict[str, Predictor] = {}
        self._default_version: str | None = None
        self._paths: dict[str, Path] = {}
        # Guards the dicts and the default-version pointer. Held only around
        # the in-memory updates, never across the joblib.load disk read.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def load(self, version: str, path: str | Path) -> None:
        import joblib

        model = joblib.load(path)
        with self._lock:
            self._models[version] = model
            self._paths[version] = Path(path)
            if self._default_version is None or self._default_version == FALLBACK_VERSION:
                # A model loaded from disk outranks the fallback, so requests
                # that do not pin a version stop being answered by the dummy.
                self._default_version = version
        logger.info("Loaded model v%s from %s", version, path)

    def load_default(self) -> None:
        """Load a built-in dummy model for demo / health-check purposes."""
        from app.models.dummy import DummyModel

        dummy = DummyModel()
        with self._lock:
            self._models[FALLBACK_VERSION] = dummy
            self._default_version = FALLBACK_VERSION
        logger.info("Loaded built-in dummy model")

    def load_if_present(self, version: str, path: str | Path) -> bool:
        """Load a model from ``path`` if the file exists.

        Used at startup for the trained artifact: it may not exist yet on a
        fresh clone (the training script has not been run), and the app
        should still come up with the dummy model in that case.

        Returns False both when the file is missing and when it is there but
        unreadable, so a bad artifact degrades the service instead of killing
        it.
        """
        p = Path(path)
        if not p.is_file():
            logger.info("No model artifact at %s, skipping v%s", p, version)
            return False
        try:
            self.load(version, p)
        except Exception:
            # A truncated file, or one pickled by an incompatible sklearn
            # build, would otherwise raise out of the lifespan and put the
            # process in a crash loop. Stay up on the fallback; is_ready
            # keeps reporting not-ready so nothing routes traffic here.
            logger.exception("Could not load model v%s from %s", version, p)
            return False
        return True

    def reload(self, version: str) -> bool:
        """Re-read a previously loaded model from its original path.

        Powers ``POST /reload``: swap in a freshly trained artifact without
        restarting the process. Returns False if ``version`` was never
        loaded from a file (e.g. the built-in dummy model).
        """
        with self._lock:
            path = self._paths.get(version)
        if path is None:
            return False
        try:
            self.load(version, path)
        except Exception as exc:
            # load() reads the file before taking the lock, so a failed read
            # leaves the previously loaded model in place and still serving.
            # Startup already degrades this way (load_if_present); do the same
            # here so a half-written or incompatible artifact doesn't turn a
            # reload into a 500 and drop the service's error signal.
            logger.exception("Could not reload model v%s from %s", version, path)
            raise ModelReloadError(str(path)) from exc
        return True

    # ------------------------------------------------------------------
    def _model_for(self, version: str | None) -> Predictor:
        # Resolve the version and grab the model under the lock so a concurrent
        # reload/unload can't swap or drop it between the membership check and
        # the lookup. The caller runs the sklearn call off the lock: it's the
        # slow part and only needs the reference, not the registry.
        with self._lock:
            v = version or self._default_version
            if v is None or v not in self._models:
                raise KeyError(f"Model version '{v}' not found")
            return self._models[v]

    def _proba_fn(self, version: str | None) -> tuple[Predictor, Callable[..., Any]]:
        model = self._model_for(version)
        proba_fn = getattr(model, "predict_proba", None)
        if proba_fn is None:
            raise ProbabilityNotSupported(
                f"Model version '{version or self.default_version}' does not expose class probabilities"
            )
        return model, proba_fn

    @staticmethod
    def _class_labels(model: Predictor) -> list[Label] | None:
        """Class labels in predict_proba column order, or None if unavailable.

        A probability row on its own only fixes the column order, not which
        class each column is, so a caller ranking on the positive class has to
        know the model's class order out of band. sklearn classifiers carry it
        on ``classes_``; a scorer that does not is served the probabilities
        without labels rather than having the request fail.
        """
        classes = getattr(model, "classes_", None)
        if classes is None:
            return None
        return [_as_label(c) for c in classes]

    def predict(self, features: list[float], version: str | None = None) -> Label:
        model = self._model_for(version)
        X = np.array(features).reshape(1, -1)
        return _as_label(model.predict(X)[0])

    def predict_batch(self, instances: list[list[float]], version: str | None = None) -> list[Label]:
        """Score several feature vectors with one model call.

        Stacks the rows into a 2-D array and runs a single vectorized
        model.predict over the whole batch rather than one call per row.
        """
        model = self._model_for(version)
        X = np.array(instances, dtype=float)
        return [_as_label(p) for p in model.predict(X)]

    def predict_with_proba(
        self, features: list[float], version: str | None = None
    ) -> tuple[Label, list[float], list[Label] | None]:
        """Return the predicted label, the per-class probability vector, and
        the class labels that vector is ordered by.

        For a classifier that exposes predict_proba (e.g. the trained logistic
        regression), hands back the label, the full probability row, and the
        class labels so a caller can tell which probability belongs to which
        class and threshold or rank on the one it cares about, instead of only
        seeing the argmax class.
        """
        model, proba_fn = self._proba_fn(version)
        X = np.array(features).reshape(1, -1)
        label = _as_label(model.predict(X)[0])
        return label, [float(p) for p in proba_fn(X)[0]], self._class_labels(model)

    def predict_batch_with_proba(
        self, instances: list[list[float]], version: str | None = None
    ) -> tuple[list[Label], list[list[float]], list[Label] | None]:
        """Batch form of predict_with_proba: one label and one probability row
        per instance, plus the shared class labels, from a single vectorized
        pair of model calls."""
        model, proba_fn = self._proba_fn(version)
        X = np.array(instances, dtype=float)
        labels = [_as_label(p) for p in model.predict(X)]
        probs = [[float(p) for p in row] for row in proba_fn(X)]
        return labels, probs, self._class_labels(model)

    def describe(self, version: str | None = None) -> ModelInfo:
        """Report a loaded version's expected feature count and proba support.

        /predict rejects a wrong-width vector or a return_proba against a
        regressor only once sklearn or the registry has seen it, as a 422. This
        lets a caller read those facts off the version up front instead, so it
        can shape its request to match. Alongside the feature width and whether
        return_proba is available, it reports the class labels in the order
        return_proba will emit them, so a caller choosing a class to threshold
        on learns the column order here rather than from a scored request.
        n_features is None for a model that does not record its input width
        (the dummy accepts any length); classes is None for a model without
        predict_proba or without recorded labels. Raises KeyError for an
        unknown version, the signal /predict maps to a 404.
        """
        with self._lock:
            v = version or self._default_version
            if v is None or v not in self._models:
                raise KeyError(f"Model version '{v}' not found")
            model = self._models[v]
            resolved = v
        n_features = getattr(model, "n_features_in_", None)
        supports_proba = callable(getattr(model, "predict_proba", None))
        return ModelInfo(
            version=resolved,
            n_features=int(n_features) if n_features is not None else None,
            supports_proba=supports_proba,
            classes=self._class_labels(model) if supports_proba else None,
        )

    @property
    def is_ready(self) -> bool:
        """True once a model other than the built-in fallback is loaded.

        The fallback is loaded at startup and never unloaded, so counting it
        here would make the readiness probe answer 200 unconditionally, which
        defeats the point of having one.
        """
        with self._lock:
            return any(version != FALLBACK_VERSION for version in self._models)

    @property
    def default_version(self) -> str:
        with self._lock:
            return self._default_version or "none"

    @property
    def versions(self) -> list[str]:
        with self._lock:
            return sorted(self._models)

    def unload_all(self) -> None:
        with self._lock:
            self._models.clear()
            self._paths.clear()
            self._default_version = None
