from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from tabpfn_extensions.monotone import (
    MonotoneTabPFNClassifier,
    MonotoneTabPFNRegressor,
)


def _data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X[:, 0] - X[:, 1] + np.sin(3 * X[:, 2]) + rng.normal(scale=1.0, size=n)
    return X, y


def _sweep(X: np.ndarray, k: int, n_values: int = 25) -> np.ndarray:
    """[n_values * n, d]: each row of X at n_values values of feature k."""
    values = np.linspace(X[:, k].min() - 1, X[:, k].max() + 1, n_values)
    Xs = np.repeat(X[None], n_values, 0)
    Xs[:, :, k] = values[:, None]
    return Xs.reshape(-1, X.shape[1])


def _steps(pred: np.ndarray, n_values: int = 25) -> np.ndarray:
    return np.diff(pred.reshape(n_values, -1), axis=0)


def test_regressor_is_monotone() -> None:
    X, y = _data()
    base = KNeighborsRegressor(n_neighbors=3).fit(X, y)
    model = MonotoneTabPFNRegressor([1, -1, 0], KNeighborsRegressor(n_neighbors=3))
    model.fit(X, y)
    for k, sign in [(0, 1), (1, -1)]:
        Xs = _sweep(X[:20], k)
        assert (sign * _steps(base.predict(Xs)) < 0).any()
        assert (sign * _steps(model.predict(Xs)) >= 0).all()
    assert np.isfinite(model.predict(X)).all()


def test_classifier_is_monotone() -> None:
    X, y = _data()
    labels = np.where(y > 0, "yes", "no")
    model = MonotoneTabPFNClassifier([1, 0, 0], KNeighborsClassifier(n_neighbors=5))
    model.fit(X, labels)
    Xs = _sweep(X[:20], 0)
    proba = model.predict_proba(Xs)
    np.testing.assert_allclose(proba.sum(1), 1)
    assert (_steps(proba[:, 1]) >= 0).all()
    assert set(model.predict(X)) <= {"no", "yes"}
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


def test_validation() -> None:
    X, y = _data(n=50)
    knn = KNeighborsRegressor()
    with pytest.raises(ValueError, match="one entry"):
        MonotoneTabPFNRegressor([1, 0], knn).fit(X, y)
    with pytest.raises(ValueError, match="one entry"):
        MonotoneTabPFNRegressor([2, 0, 0], knn).fit(X, y)
    with pytest.raises(ValueError, match="no feature"):
        MonotoneTabPFNRegressor([0, 0, 0], knn).fit(X, y)
    X_const = X.copy()
    X_const[:, 0] = 1.0
    with pytest.raises(ValueError, match="two values"):
        MonotoneTabPFNRegressor([1, 0, 0], knn).fit(X_const, y)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        MonotoneTabPFNRegressor([1, 0, 0], knn).fit(X_nan, y)
    with pytest.raises(ValueError, match="binary"):
        MonotoneTabPFNClassifier([1, 0, 0], KNeighborsClassifier()).fit(
            X, np.arange(len(X)) % 3
        )
    with pytest.raises(NotFittedError):
        MonotoneTabPFNRegressor([1, 0, 0], knn).predict(X)


def test_clone_keeps_params_and_leaves_estimator_unfitted() -> None:
    X, y = _data(n=50)
    knn = KNeighborsRegressor()
    model = MonotoneTabPFNRegressor([1, 0, 0], knn, n_grid=8).fit(X, y)
    assert not hasattr(knn, "n_features_in_")
    params = clone(model).get_params()
    assert params["monotonic_cst"] == [1, 0, 0]
    assert params["n_grid"] == 8


def test_tabpfn_regressor_quantiles(tabpfn_regressor) -> None:
    X, y = _data(n=80)
    model = MonotoneTabPFNRegressor([1, 0, 0], tabpfn_regressor, n_grid=6)
    model.fit(X, y)
    Xs = _sweep(X[:4], 0, n_values=8)
    mean = model.predict(Xs)
    median = model.predict(Xs, output_type="median")
    q = model.predict(Xs, output_type="quantiles", quantiles=[0.1, 0.9])
    assert (_steps(mean, 8) >= 0).all()
    assert (_steps(median, 8) >= -1e-6).all()
    assert len(q) == 2
    for qi in q:
        assert (_steps(qi, 8) >= -1e-6).all()
    assert (q[1] >= q[0]).all()


def test_tabpfn_classifier(tabpfn_classifier) -> None:
    X, y = _data(n=80)
    model = MonotoneTabPFNClassifier([0, -1, 0], tabpfn_classifier, n_grid=6)
    model.fit(X, (y > 0).astype(int))
    p = model.predict_proba(_sweep(X[:4], 1, n_values=8))[:, 1]
    assert (_steps(p, 8) <= 0).all()
