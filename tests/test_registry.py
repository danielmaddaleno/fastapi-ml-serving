"""Tests for ModelRegistry, including a real trained model round-trip.

test_load_real_model trains the same LogisticRegression pipeline the app
serves in production (via scripts/train_toy_model.py's train()), persists it
with joblib, and loads it back through the registry. It does not depend on
artifacts/model.joblib already existing on disk, so it passes on a fresh
clone before anyone has run the training script.
"""

import threading
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from app.models.dummy import DummyModel
from app.models.registry import ModelRegistry, ModelReloadError, ProbabilityNotSupported
from scripts.train_toy_model import train


class _ProbaWithoutClasses:
    """A scorer that exposes predict_proba but carries no classes_ attribute."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.tile([0.4, 0.6], (len(X), 1))


@pytest.fixture(scope="module")
def trained_model_path(tmp_path_factory) -> Path:
    out_dir = tmp_path_factory.mktemp("artifacts")
    return out_dir / "model.joblib"


def test_load_real_model(trained_model_path):
    train(trained_model_path, random_state=0)
    assert trained_model_path.is_file()

    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    assert registry.is_ready
    assert "production" in registry.versions
    # The breast cancer dataset has 30 features; predict() must accept a
    # real feature vector of that shape and return a class label (0 or 1).
    features = [0.0] * 30
    prediction = registry.predict(features, version="production")
    assert prediction in (0.0, 1.0)


def test_predict_with_proba_without_class_labels_returns_none():
    registry = ModelRegistry()
    registry._models["custom"] = _ProbaWithoutClasses()
    registry._default_version = "custom"

    label, probs, classes = registry.predict_with_proba([1.0, 2.0])

    # The scorer gives probabilities but no labels, so classes is None rather
    # than a guessed range; the probability row is still returned.
    assert probs == [0.4, 0.6]
    assert classes is None


def test_dummy_alone_is_not_ready():
    registry = ModelRegistry()
    registry.load_default()

    # The dummy is a fallback that is always in memory. If it counted as
    # ready, /ready would answer 200 for a process with no real model.
    assert registry.is_ready is False


def test_load_if_present_missing_file(tmp_path):
    registry = ModelRegistry()
    missing = tmp_path / "does-not-exist.joblib"

    loaded = registry.load_if_present("production", missing)

    assert loaded is False
    assert not registry.is_ready


def test_load_if_present_corrupt_file(tmp_path):
    registry = ModelRegistry()
    registry.load_default()
    corrupt = tmp_path / "model.joblib"
    corrupt.write_bytes(b"this is not a joblib artifact")

    loaded = registry.load_if_present("production", corrupt)

    # An unreadable artifact must not raise out of startup. The dummy keeps
    # answering and is_ready stays False so nothing routes traffic here.
    assert loaded is False
    assert registry.default_version == "dummy"
    assert registry.is_ready is False
    assert registry.predict([1.0, 3.0]) == 2.0


def test_load_if_present_existing_file(trained_model_path):
    registry = ModelRegistry()

    loaded = registry.load_if_present("production", trained_model_path)

    assert loaded is True
    assert registry.default_version == "production"


def test_loaded_artifact_takes_over_as_default(trained_model_path):
    registry = ModelRegistry()
    registry.load_default()

    registry.load_if_present("production", trained_model_path)

    assert registry.default_version == "production"
    # A request that pins no version has to reach the trained pipeline, which
    # answers with a 0/1 label, not the dummy's mean of the input vector (in
    # the hundreds for this row, since the raw features include areas).
    features = load_breast_cancer().data[0].tolist()
    assert registry.predict(features) in (0.0, 1.0)
    assert registry.predict(features, version="dummy") > 1.0


def test_reload_rereads_from_original_path(trained_model_path):
    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    reloaded = registry.reload("production")

    assert reloaded is True


def test_reload_corrupt_artifact_keeps_previous_model(tmp_path):
    path = tmp_path / "model.joblib"
    train(path, random_state=0)
    registry = ModelRegistry()
    registry.load("production", path)
    features = load_breast_cancer().data[0].tolist()
    before = registry.predict(features)

    # Simulate a retrain writing the file (truncated) or dropping an
    # incompatible pickle: the path still resolves, but joblib.load fails.
    path.write_bytes(b"not a joblib artifact anymore")

    with pytest.raises(ModelReloadError):
        registry.reload("production")

    # load() reads before mutating, so the in-memory model is untouched and
    # keeps answering with the same result as before the failed reload.
    assert registry.predict(features) == before
    assert registry.default_version == "production"


def test_reload_unknown_version_returns_false():
    registry = ModelRegistry()
    registry.load_default()

    # "dummy" was built in memory, so there's no path to re-read it from.
    assert registry.reload("dummy") is False


def test_unload_all_clears_paths_too(trained_model_path):
    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    registry.unload_all()

    assert not registry.is_ready
    assert registry.reload("production") is False


def test_predict_unknown_version_raises_keyerror():
    registry = ModelRegistry()
    registry.load_default()

    # The /predict route relies on this KeyError to answer 404 for a pinned
    # version that was never loaded; a different exception type would leak
    # through as a 500 instead.
    with pytest.raises(KeyError):
        registry.predict([1.0, 2.0], version="nonexistent")


def test_predict_with_no_models_raises_keyerror():
    registry = ModelRegistry()

    # Before any model is loaded there is no default version to fall back on,
    # so an unqualified predict must fail loudly rather than dereference None.
    with pytest.raises(KeyError):
        registry.predict([1.0, 2.0])


def test_reads_survive_a_concurrent_writer(tmp_path):
    # /predict and /reload both run their registry calls in worker threads, so
    # a reload mutates the store while predictions read it. is_ready and
    # versions walk the model dict, and without a lock a writer changing its
    # size mid-walk raises "dictionary changed size during iteration". Load a
    # handful of versions, then hammer the reads from several threads while one
    # writer clears and refills the store; the only error a reader may see is
    # the KeyError predict already documents for an empty store.
    versions = []
    for i in range(8):
        path = tmp_path / f"m{i}.joblib"
        joblib.dump(DummyModel(), path)
        versions.append((f"v{i}", path))

    registry = ModelRegistry()
    for version, path in versions:
        registry.load(version, path)

    errors: list[BaseException] = []
    stop = threading.Event()

    def writer():
        try:
            while not stop.is_set():
                registry.unload_all()
                for version, path in versions:
                    registry.load(version, path)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def reader():
        try:
            for _ in range(20000):
                registry.versions
                registry.is_ready
                try:
                    registry.predict([1.0, 2.0, 3.0])
                except KeyError:
                    pass
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    w = threading.Thread(target=writer)
    readers = [threading.Thread(target=reader) for _ in range(4)]
    w.start()
    for r in readers:
        r.start()
    for r in readers:
        r.join()
    stop.set()
    w.join()

    assert errors == [], f"concurrent access raised: {errors!r}"


def test_predict_with_proba_label_matches_argmax(trained_model_path):
    train(trained_model_path, random_state=0)
    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    label, proba, classes = registry.predict_with_proba([0.0] * 30, version="production")

    # Two classes in the breast cancer target: a two-entry probability row that
    # sums to one, and a classes list naming the class behind each entry.
    assert len(proba) == 2
    assert sum(proba) == pytest.approx(1.0)
    assert classes == [0.0, 1.0]
    # The label reads off the class labels, not the bare column index, so it
    # still points at the right class if the model's class order is not 0, 1, ...
    assert label == classes[proba.index(max(proba))]


def test_describe_trained_model_reports_width_and_proba(trained_model_path):
    train(trained_model_path, random_state=0)
    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    info = registry.describe("production")

    # The breast cancer pipeline is fit on 30 features and exposes
    # predict_proba, so a caller can size its vector and know return_proba
    # works without first sending a request and reading it off a 422.
    assert info.version == "production"
    assert info.n_features == 30
    assert info.supports_proba is True


def test_describe_dummy_reports_no_fixed_width_and_no_proba():
    registry = ModelRegistry()
    registry.load_default()

    info = registry.describe("dummy")

    # The dummy accepts any feature-vector length and has no predict_proba, so
    # both facts come back as "unbounded / unsupported" rather than invented.
    assert info.n_features is None
    assert info.supports_proba is False
    # No probabilities to report, so no column order to describe either.
    assert info.classes is None


def test_describe_reports_classes_in_proba_column_order(trained_model_path):
    train(trained_model_path, random_state=0)
    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    info = registry.describe("production")
    label, proba, classes = registry.predict_with_proba([0.0] * 30, version="production")

    # describe names the classes in the same order predict_with_proba's row is
    # laid out, so a caller can pick the column to threshold on from the
    # description alone instead of scoring a throwaway request to see it.
    assert info.classes == [0.0, 1.0]
    assert info.classes == classes
    assert len(info.classes) == len(proba)


def test_describe_proba_without_class_labels_reports_none():
    # A scorer with predict_proba but no classes_: proba is supported, but the
    # column order can't be named, so classes is None rather than an invented
    # range. Mirrors predict_with_proba's own handling of the same model.
    registry = ModelRegistry()
    registry._models["custom"] = _ProbaWithoutClasses()
    registry._default_version = "custom"

    info = registry.describe("custom")

    assert info.supports_proba is True
    assert info.classes is None


def test_describe_defaults_to_the_default_version(trained_model_path):
    registry = ModelRegistry()
    registry.load("production", trained_model_path)

    assert registry.describe().version == "production"


def test_describe_unknown_version_raises_keyerror():
    registry = ModelRegistry()
    registry.load_default()

    # Same signal predict uses, so the route can map it to a 404.
    with pytest.raises(KeyError):
        registry.describe("nonexistent")


def test_predict_with_proba_on_dummy_is_unsupported():
    registry = ModelRegistry()
    registry.load_default()

    # The dummy returns a mean, not class scores, so there is no predict_proba
    # to call; the registry says so rather than inventing a probability.
    with pytest.raises(ProbabilityNotSupported):
        registry.predict_with_proba([1.0, 2.0])


def test_string_class_labels_survive_the_registry(tmp_path):
    # A classifier fit on string targets predicts strings and records string
    # classes_. The registry used to float()-cast every label, so loading one
    # was fine but scoring or describing it raised ValueError. The label and
    # the class names now come back unchanged.
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    data = load_breast_cancer()
    y = np.where(data.target == 1, "benign", "malignant")
    model = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]).fit(data.data, y)
    path = tmp_path / "string_model.joblib"
    joblib.dump(model, path)

    registry = ModelRegistry()
    registry.load("prod", path)

    row = data.data[0].tolist()
    assert registry.predict(row, version="prod") in ("benign", "malignant")

    # sklearn sorts string classes, so the column order is fixed and nameable.
    info = registry.describe("prod")
    assert info.classes == ["benign", "malignant"]

    label, proba, classes = registry.predict_with_proba(row, version="prod")
    assert label in ("benign", "malignant")
    assert classes == ["benign", "malignant"]
    assert len(proba) == 2
    assert sum(proba) == pytest.approx(1.0)
    # The label still maps to its probability column by name, not index.
    assert label == classes[proba.index(max(proba))]

    labels, rows, batch_classes = registry.predict_batch_with_proba([row, row], version="prod")
    assert labels == [label, label]
    assert batch_classes == ["benign", "malignant"]
