"""Make TabPFN regression monotone in one feature, without retraining.

The target increases in feature 0, but noise lets plain TabPFN's prediction go down
along it in places. The example compares test RMSE and the share of decreasing steps
along feature 0 for plain TabPFN and MonotoneTabPFNRegressor, then prints monotone
quantiles. Results depend on the sample and model version.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import numpy as np
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

from tabpfn_extensions import MonotoneTabPFNRegressor, TabPFNRegressor


def decreasing_steps(
    predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, k: int
) -> float:
    """Share of steps along feature k, over the rows of X, where predict decreases."""
    values = np.quantile(X[:, k], np.linspace(0, 1, 10))
    Xs = np.repeat(X[None], len(values), 0)
    Xs[:, :, k] = values[:, None]
    curves = predict(Xs.reshape(-1, X.shape[1])).reshape(len(values), len(X))
    return float((np.diff(curves, axis=0) < 0).mean())


def main() -> None:
    fast = os.environ.get("FAST_TEST_MODE") == "1"
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200 if fast else 600, 4))
    y = 0.5 * X[:, 0] + np.sin(2 * X[:, 1]) + X[:, 2] * X[:, 3]
    y = y + rng.normal(scale=0.5, size=len(y))
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    n_estimators = 1 if fast else 8

    plain = TabPFNRegressor(n_estimators=n_estimators, random_state=0)
    mono = MonotoneTabPFNRegressor(
        [1, 0, 0, 0],
        TabPFNRegressor(n_estimators=n_estimators, random_state=0),
        n_grid=8 if fast else 16,
    )
    for name, model in [("TabPFN", plain), ("MonotoneTabPFN", mono)]:
        model.fit(X_train, y_train)
        rmse = root_mean_squared_error(y_test, model.predict(X_test))
        bad = decreasing_steps(model.predict, X_test[:20], k=0)
        print(f"{name:15s} test RMSE {rmse:.3f}   decreasing steps in x0: {bad:.1%}")

    q = mono.predict(X_test[:3], output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
    print("Quantiles 0.1 / 0.5 / 0.9 of three test rows:")
    print(np.stack(q, 1).round(2))


if __name__ == "__main__":
    main()
