from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from tabpfn_extensions.monotone import (
    MonotoneTabPFNClassifier,
    MonotoneTabPFNRegressor,
)


def _data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = X[:, 0] - X[:, 1] + np.sin(3 * X[:, 2]) + rng.normal(scale=1.0, size=n)
    return X, y


def _string_data(n: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """_data with feature 2 replaced by a string level that shifts y."""
    X, y = _data(n, seed)
    levels = np.array(["low", "mid", "high"])[np.digitize(X[:, 2], [-0.5, 0.5])]
    X = X.astype(object)
    X[:, 2] = levels
    return X, y + 2 * (levels == "high")


def _onehot_knn(column: int) -> object:
    encode = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore"), [column]), remainder="passthrough"
    )
    return make_pipeline(encode, KNeighborsRegressor(n_neighbors=3))


def _sweep(X: np.ndarray, ks: list[int], n_values: int = 25) -> np.ndarray:
    """[n_values * n, d]: each row of X with features ks moved jointly, from below
    to above their training range.
    """
    t = np.linspace(-4, 4, n_values)
    Xs = np.repeat(X[None], n_values, 0)
    for k in ks:
        Xs[:, :, k] = t[:, None]
    return Xs.reshape(-1, X.shape[1])


def _steps(pred: np.ndarray, n_values: int = 25) -> np.ndarray:
    return np.diff(np.asarray(pred).reshape(n_values, -1), axis=0)


@pytest.mark.parametrize("reference", ["ridge", "gbm"])
def test_regressor_is_monotone(reference: str) -> None:
    X, y = _data()
    base = KNeighborsRegressor(n_neighbors=3).fit(X, y)
    model = MonotoneTabPFNRegressor(
        KNeighborsRegressor(n_neighbors=3),
        monotone_constraints=[1, -1, 0],
        reference=reference,
    ).fit(X, y)
    for k, sign in [(0, 1), (1, -1)]:
        Xs = _sweep(X[:20], [k])
        assert (sign * _steps(base.predict(Xs)) < 0).any()
        assert (sign * _steps(model.predict(Xs)) >= 0).all()
    joint = _sweep(X[:20], [0])
    joint[:, 1] = -joint[:, 0]  # both features move in their declared direction
    assert (_steps(model.predict(joint)) >= 0).all()


def test_classifier_is_monotone() -> None:
    X, y = _data()
    labels = np.where(y > 0, "yes", "no")
    model = MonotoneTabPFNClassifier(
        KNeighborsClassifier(n_neighbors=5), monotone_constraints=[1, 0, 0]
    )
    model.fit(X, labels)
    Xs = _sweep(X[:20], [0])
    proba = model.predict_proba(Xs)
    np.testing.assert_allclose(proba.sum(1), 1)
    assert (_steps(proba[:, 1]) >= 0).all()
    assert set(model.predict(X)) <= {"no", "yes"}
    np.testing.assert_array_equal(model.classes_, ["no", "yes"])


def test_dict_constraints_match_list() -> None:
    pd = pytest.importorskip("pandas")
    X, y = _data(n=80)
    knn = KNeighborsRegressor()
    as_list = (
        MonotoneTabPFNRegressor(knn, monotone_constraints=[1, -1, 0])
        .fit(X, y)
        .predict(X)
    )
    as_dict = (
        MonotoneTabPFNRegressor(knn, monotone_constraints={0: 1, 1: -1})
        .fit(X, y)
        .predict(X)
    )
    np.testing.assert_array_equal(as_list, as_dict)
    df = pd.DataFrame(X, columns=["a", "b", "c"])
    named = (
        MonotoneTabPFNRegressor(knn, monotone_constraints={"a": 1, "b": -1})
        .fit(df, y)
        .predict(df)
    )
    np.testing.assert_array_equal(as_list, named)
    with pytest.raises(ValueError, match="twice"):
        MonotoneTabPFNRegressor(knn, monotone_constraints={"a": 1, 0: 1}).fit(df, y)


def test_all_zero_constraints_give_the_base_model() -> None:
    X, y = _data(n=80)
    base = KNeighborsRegressor(n_neighbors=3).fit(X, y)
    model = MonotoneTabPFNRegressor(
        KNeighborsRegressor(n_neighbors=3), monotone_constraints=[0, 0, 0]
    )
    np.testing.assert_array_equal(model.fit(X, y).predict(X), base.predict(X))
    base_c = KNeighborsClassifier().fit(X, y > 0)
    model_c = MonotoneTabPFNClassifier(
        KNeighborsClassifier(), monotone_constraints=[0, 0, 0]
    )
    model_c.fit(X, y > 0)
    np.testing.assert_array_equal(model_c.predict_proba(X), base_c.predict_proba(X))


def test_missing_values_and_ties() -> None:
    rng = np.random.default_rng(1)
    X, y = _data(n=50)
    X[:, 0] = np.where(rng.random(50) < 0.7, 0.0, X[:, 0])  # mostly one value
    X[rng.random(50) < 0.1, 1] = np.nan
    X[rng.random(50) < 0.1, 2] = np.nan
    base = HistGradientBoostingRegressor(max_iter=20)  # accepts NaN in free features
    model = MonotoneTabPFNRegressor(base, monotone_constraints=[1, -1, 0], n_grid=8)
    model.fit(X, y)
    assert len(model.grids_[0]) == 8
    rows = np.nan_to_num(X[:10], nan=0.0)
    rows[:, 2] = np.nan
    assert (_steps(model.predict(_sweep(rows, [0]))) >= 0).all()
    pred = model.predict(X)
    assert np.isfinite(pred).all()


def test_column_vector_y() -> None:
    X, y = _data(n=80)
    knn = KNeighborsRegressor()
    with pytest.warns(UserWarning, match="column-vector"):
        col = MonotoneTabPFNRegressor(knn, monotone_constraints=[1, 0, 0]).fit(
            X, y[:, None]
        )
    flat = MonotoneTabPFNRegressor(knn, monotone_constraints=[1, 0, 0]).fit(X, y)
    np.testing.assert_array_equal(col.predict(X), flat.predict(X))
    with pytest.warns(UserWarning, match="column-vector"):
        MonotoneTabPFNClassifier(
            KNeighborsClassifier(), monotone_constraints=[1, 0, 0]
        ).fit(X, (y > 0)[:, None])


def test_extreme_values_and_nan_free_features() -> None:
    X, y = _data(n=80)
    base = HistGradientBoostingRegressor(max_iter=20)
    model = MonotoneTabPFNRegressor(base, monotone_constraints=[1, -1, 0]).fit(X, y)
    rows = np.array([[1e308, -1e308, 0.0], [-1e308, 1e308, 0.0]])
    pred = model.predict(rows)
    assert np.isfinite(pred).all()
    assert pred[0] >= pred[1]
    rows = np.array([[0.0, 0.0, np.nan], [1.0, 0.0, np.nan], [2.0, 0.0, np.nan]])
    assert (np.diff(model.predict(rows)) >= 0).all()
    _, _, R, _ = model._scores(model._validate(rows))
    assert len(R) == 1


@pytest.mark.parametrize("reference", ["ridge", "gbm"])
def test_string_free_feature(reference: str) -> None:
    X, y = _string_data()
    model = MonotoneTabPFNRegressor(
        _onehot_knn(2), monotone_constraints=[1, -1, 0], reference=reference
    ).fit(X, y)
    rows = X[:20].copy()
    rows[:3, 2] = "unseen"
    for k, sign in [(0, 1), (1, -1)]:
        assert (sign * _steps(model.predict(_sweep(rows, [k]))) >= 0).all()
    pred = model.predict(X)
    assert ((pred - y) ** 2).mean() < y.var()


def test_numeric_looking_strings_and_nan_stay_categories() -> None:
    X, y = _string_data()
    X[:, 2] = np.select([X[:, 2] == "low", X[:, 2] == "mid"], ["01", "02"], "03")
    model = MonotoneTabPFNRegressor(_onehot_knn(2), monotone_constraints=[1, 0, 0]).fit(
        X, y
    )
    rows = X[:4].copy()
    rows[:, 2] = ["unknown", "nan", np.nan, "01"]
    _, _, R, _ = model._scores(model._validate(rows))
    assert len(R) == 4


def test_gbm_reference_reads_string_categories() -> None:
    X, y = _string_data()
    X[:, 0] = X[:, 0] + 3.0 * (X[:, 2] == "high")
    U = X[:20, 1:]
    for reference, varies in [("gbm", True), ("ridge", False)]:
        model = MonotoneTabPFNRegressor(
            _onehot_knn(2), monotone_constraints=[1, 0, 0], reference=reference
        ).fit(X, y)
        r = model.reference_(U)[:, 0]
        high = U[:, 1] == "high"
        assert (r[high].mean() - r[~high].mean() > 1.0) == varies


def test_warns_when_strings_are_left_out_of_the_reference() -> None:
    X, y = _string_data()
    with pytest.warns(UserWarning, match="features 2 are left out.*reference='gbm'"):
        MonotoneTabPFNRegressor(_onehot_knn(2), monotone_constraints=[1, 0, 0]).fit(
            X, y
        )
    X, y = _string_data(n=300)
    X[:, 2] = [f"id{i}" for i in range(len(X))]
    with pytest.warns(UserWarning, match="more than 255"):
        MonotoneTabPFNRegressor(
            _onehot_knn(2), monotone_constraints=[1, 0, 0], reference="gbm"
        ).fit(X, y)


def test_dataframe_with_string_column() -> None:
    X, y = _string_data()
    df = pd.DataFrame(X, columns=["a", "b", "level"]).astype({"a": float, "b": float})
    model = MonotoneTabPFNRegressor(_onehot_knn(2), monotone_constraints={"a": 1}).fit(
        df, y
    )
    sweep = pd.DataFrame(_sweep(X[:20], [0]), columns=df.columns)
    assert (_steps(model.predict(sweep)) >= 0).all()


def test_validation() -> None:
    X, y = _data(n=50)
    knn = KNeighborsRegressor()
    with pytest.raises(ValueError, match="one entry"):
        MonotoneTabPFNRegressor(knn, monotone_constraints=[1, 0]).fit(X, y)
    with pytest.raises(ValueError, match="one entry"):
        MonotoneTabPFNRegressor(knn, monotone_constraints=[2, 0, 0]).fit(X, y)
    for bad, match in [
        ({0: 0}, "must be -1 or 1"),
        ({0: 2}, "must be -1 or 1"),
        ({3: 1}, "invalid feature"),
        ({"a": 1}, "unknown feature"),
    ]:
        with pytest.raises(ValueError, match=match):
            MonotoneTabPFNRegressor(knn, monotone_constraints=bad).fit(X, y)
    with pytest.raises(ValueError, match="reference"):
        MonotoneTabPFNRegressor(
            knn, monotone_constraints=[1, 0, 0], reference="median"
        ).fit(X, y)
    X_const = X.copy()
    X_const[:, 0] = 1.0
    with pytest.raises(ValueError, match="two values"):
        MonotoneTabPFNRegressor(knn, monotone_constraints=[1, 0, 0]).fit(X_const, y)
    X_str = X.astype(object)
    X_str[:, 0] = np.where(X[:, 0] > 0, "pos", "neg")
    with pytest.raises(ValueError, match="must be numeric"):
        MonotoneTabPFNRegressor(_onehot_knn(0), monotone_constraints=[1, 0, 0]).fit(
            X_str, y
        )
    with pytest.raises(ValueError, match="binary"):
        MonotoneTabPFNClassifier(
            KNeighborsClassifier(), monotone_constraints=[1, 0, 0]
        ).fit(X, np.arange(len(X)) % 3)
    with pytest.raises(NotFittedError):
        MonotoneTabPFNRegressor(knn, monotone_constraints=[1, 0, 0]).predict(X)


def test_clone_keeps_params_and_leaves_estimator_unfitted() -> None:
    X, y = _data(n=50)
    knn = KNeighborsRegressor()
    model = MonotoneTabPFNRegressor(knn, monotone_constraints=[1, 0, 0], n_grid=8).fit(
        X, y
    )
    assert not hasattr(knn, "n_features_in_")
    params = clone(model).get_params()
    assert params["monotone_constraints"] == [1, 0, 0]
    assert params["n_grid"] == 8


def test_tabpfn_regressor_quantiles(tabpfn_regressor) -> None:
    X, y = _data(n=80)
    model = MonotoneTabPFNRegressor(
        tabpfn_regressor, monotone_constraints=[1, 0, 0], n_grid=6
    )
    model.fit(X, y)
    Xs = _sweep(X[:4], [0], n_values=8)
    mean = model.predict(Xs)
    median = model.predict(Xs, output_type="median")
    q = model.predict(Xs, output_type="quantiles", quantiles=[0.1, 0.9])
    assert (_steps(mean, 8) >= 0).all()
    assert (_steps(median, 8) >= 0).all()
    assert len(q) == 2
    for qi in q:
        assert (_steps(qi, 8) >= 0).all()
    assert (q[1] >= q[0]).all()


def test_tabpfn_regressor_string_free_feature(tabpfn_regressor) -> None:
    X, y = _string_data(n=80)
    model = MonotoneTabPFNRegressor(
        tabpfn_regressor, monotone_constraints=[1, 0, 0], n_grid=6
    ).fit(X, y)
    assert (_steps(model.predict(_sweep(X[:4], [0], n_values=8)), 8) >= 0).all()


def test_tabpfn_classifier(tabpfn_classifier) -> None:
    X, y = _data(n=80)
    model = MonotoneTabPFNClassifier(
        tabpfn_classifier, monotone_constraints=[0, -1, 0], n_grid=6
    )
    model.fit(X, (y > 0).astype(int))
    p = model.predict_proba(_sweep(X[:4], [1], n_values=8))[:, 1]
    assert (_steps(p, 8) <= 0).all()
