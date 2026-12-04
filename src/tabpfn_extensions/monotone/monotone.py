"""A wrapper that makes a pretrained TabPFN monotone in chosen features.

The base model's weights are not changed; the wrapper only queries it.

Let u be a row's free features and m its constrained ones, with directions s_k.
The prediction is

    f(x) = a(u) + sum_k s_k [I_k(m_k; u) - I_k(r_k(u); u)]

- r(u) is a reference value of m that reads only u: a ridge regression of m on u,
  fit on the training rows (the median where u does not predict m_k). Non-numeric
  free features enter the ridge one-hot encoded.
- a(u) is the base model's score at the reference row (u, r(u)).
- I_k(.; u) is a nondecreasing cubic I-spline, fit by non-negative least squares to
  s_k times the base model's scores along a grid of m_k at the reference row.

Every quantity except m reads only u, so f is monotone in each m_k. This also holds
in floating point: the splines are evaluated as sums of clamped linear ramps with
non-negative weights. Scores are standardized predictions for regression and logits
of P(y = 1) for classification.
"""

from __future__ import annotations

import itertools
import numbers
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted, column_or_1d

from tabpfn_extensions.misc.sklearn_compat import validate_data
from tabpfn_extensions.utils import TabPFNClassifier, TabPFNRegressor

_RIDGE_LAMBDA = 1e-2
_REF_MIN_R2 = 0.1
_WEIGHT_FLOOR = 1e-4
_SPLINE_SUBDIV = 16
_EPS = 1e-6
_MAX_LEVELS = 255  # wider string free features stay out of the reference ridge

MonotoneConstraints = Mapping[int | str, Literal[-1, 1]] | Sequence[Literal[-1, 0, 1]]


def _constraint_vector(
    constraints: MonotoneConstraints, n_features: int, names: Any
) -> np.ndarray:
    """Directions [n_features] in {-1, 0, 1} from a list or a dict."""
    if not isinstance(constraints, Mapping):
        cst = np.asarray(constraints)
        if cst.shape != (n_features,) or not np.isin(cst, (-1, 0, 1)).all():
            raise ValueError(
                "A monotone_constraints list needs one entry of -1, 0 or 1 per feature."
            )
        return cst
    index = {} if names is None else {str(n): i for i, n in enumerate(names)}
    cst = np.zeros(n_features, dtype=int)
    for key, sign in constraints.items():
        if isinstance(key, str):
            if key not in index:
                raise ValueError(f"monotone_constraints names unknown feature {key!r}.")
            i = index[key]
        elif isinstance(key, int | np.integer) and 0 <= key < n_features:
            i = int(key)
        else:
            raise ValueError(f"monotone_constraints has invalid feature {key!r}.")
        if sign not in (-1, 1):
            raise ValueError(
                f"monotone_constraints[{key!r}] must be -1 or 1, got {sign!r}."
            )
        if cst[i]:
            raise ValueError(f"monotone_constraints names feature {i} twice.")
        cst[i] = sign
    return cst


def _is_numeric(a: np.ndarray) -> bool:
    """Whether every value of a is a number or missing; numeric-looking strings
    are not.
    """
    return a.dtype.kind in "biuf" or all(
        isinstance(v, numbers.Real | np.bool_) or pd.isna(v) for v in a.ravel()
    )


def _to_float(a: np.ndarray) -> np.ndarray:
    """A numeric array as float64, with None and pd.NA as NaN."""
    return np.where(pd.isna(a), np.nan, a).astype(np.float64)


def _row_keys(U: np.ndarray, numeric: list[bool]) -> np.ndarray:
    """[n, ...] float keys that are equal exactly where rows of U are equal."""
    cols: list[np.ndarray] = []
    for u, ok in zip(U.T, numeric, strict=True):
        if ok:
            # NaN != NaN, so key on (value, is-NaN) pairs.
            u = _to_float(u)
            cols += [np.nan_to_num(u, nan=0.0), np.isnan(u)]
        else:
            # Missing values and the string "nan" print alike, so key on both.
            cols += [
                np.unique(u.astype(str), return_inverse=True)[1].ravel(),
                pd.isna(u),
            ]
    return np.stack(cols, 1).astype(np.float64) if cols else np.zeros((len(U), 0))


def _ramps(t: np.ndarray, g: np.ndarray) -> np.ndarray:
    """[n, G + 1] nondecreasing basis of t [n] on grid g [G].

    G - 1 unit ramps between grid points and two linear edge terms, so a curve keeps
    its end slopes outside the grid.
    """
    span = g[-1] - g[0]
    # Clipping far outside the grid keeps the basis finite and nondecreasing.
    t = np.clip(t, g[0] - 1e6 * span, g[-1] + 1e6 * span)
    r = np.clip((t[:, None] - g[:-1]) / (g[1:] - g[:-1]), 0, 1)
    lo = np.minimum(t - g[0], 0) / span
    hi = np.maximum(t - g[-1], 0) / span
    return np.concatenate([r, lo[:, None], hi[:, None]], 1)


def _ispline_basis(x: np.ndarray, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Cubic I-splines with knots at quantiles of x, written as ramp weights.

    Returns a fine grid r [R] and P [J + 2, R + 1] >= 0: row j of P gives basis
    function j as weights on `_ramps(t, r)`; the last two rows are the edge slopes.
    """
    n_int = int(np.clip(n_points - 4, 1, 8))
    knots = np.unique(np.quantile(x, np.linspace(0, 1, n_int + 2)))
    r = np.unique(
        np.concatenate(
            [
                np.linspace(a, b, _SPLINE_SUBDIV + 1)
                for a, b in itertools.pairwise(knots)
            ]
        )
    )
    t = np.concatenate([[knots[0]] * 3, knots, [knots[-1]] * 3])
    B = BSpline.design_matrix(r, t, 3).toarray()
    ispl = np.cumsum(B[:, ::-1], 1)[:, ::-1][:, 1:]
    P = np.zeros((ispl.shape[1] + 2, len(r) + 1))
    P[:-2, : len(r) - 1] = np.clip(np.diff(ispl, axis=0), 0, None).T
    P[-2, -2] = P[-1, -1] = 1
    return r, P


def _ispline_coefs(
    curves: np.ndarray, g: np.ndarray, r: np.ndarray, P: np.ndarray
) -> np.ndarray:
    """[n, J + 2] >= 0: per row, the NNLS I-spline fit of curves [n, G] on grid g
    (free intercept), and the fit's end slopes as edge weights.
    """
    J = len(P) - 2
    D = _ramps(g, r) @ P[:J].T
    D = D - D.mean(0)
    y = curves - curves.mean(1, keepdims=True)
    coef = np.zeros((len(curves), J + 2))
    for i in range(len(curves)):
        coef[i, :J] = nnls(D, y[i])[0]
    w = coef[:, :J] @ P[:J, : len(r) - 1]
    span = r[-1] - r[0]
    coef[:, J] = w[:, 0] / (r[1] - r[0]) * span
    coef[:, J + 1] = w[:, -1] / (r[-1] - r[-2]) * span
    return coef


class _Ridge:
    """Ridge regression on standardized features; NaN features take their mean."""

    def fit(self, U: np.ndarray, m: np.ndarray) -> _Ridge:
        self.mu = np.nan_to_num(np.nanmean(U, 0))
        self.sd = np.maximum(np.where(np.isnan(U), self.mu, U).std(0), 1e-8)
        A = self._design(U)
        eye = np.eye(A.shape[1])
        eye[-1, -1] = 0  # no penalty on the intercept
        self.coef = np.linalg.solve(A.T @ A + _RIDGE_LAMBDA * len(A) * eye, A.T @ m)
        return self

    def predict(self, U: np.ndarray) -> np.ndarray:
        return self._design(U) @ self.coef

    def _design(self, U: np.ndarray) -> np.ndarray:
        U = np.where(np.isnan(U), self.mu, U)
        return np.concatenate([(U - self.mu) / self.sd, np.ones((len(U), 1))], 1)


class _Reference:
    """r(u): per constrained feature, a regression on u, or the median.

    A feature takes its median where a fit on one half of its training rows explains
    at most _REF_MIN_R2 of its variance on the other half. Non-numeric features with
    at most _MAX_LEVELS levels enter one-hot encoded; others are left out.
    """

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def fit(self, U: np.ndarray, M: np.ndarray) -> _Reference:
        self.median = np.nanmedian(M, 0)
        self.models = {}
        self.numeric = [_is_numeric(u) for u in U.T]
        self.levels = {}
        for i in np.flatnonzero(~np.array(self.numeric, dtype=bool)):
            u = U[:, i]
            levels = np.unique(u[~pd.isna(u)].astype(str))
            if len(levels) <= _MAX_LEVELS:
                self.levels[i] = {v: c for c, v in enumerate(levels)}
        self.left_out = [
            i for i, ok in enumerate(self.numeric) if not ok and i not in self.levels
        ]
        if not any(self.numeric) and not self.levels:
            return self
        U = self._design(U)
        for k in range(M.shape[1]):
            ok = ~np.isnan(M[:, k])
            Uk, mk = U[ok], M[ok, k]
            half = np.random.default_rng(self.seed).permutation(len(mk)) < len(mk) // 2
            pred = _Ridge().fit(Uk[half], mk[half]).predict(Uk[~half])
            held = mk[~half]
            r2 = 1 - ((held - pred) ** 2).mean() / max(held.var(), 1e-12)
            if r2 > _REF_MIN_R2:
                self.models[k] = _Ridge().fit(Uk, mk)
        return self

    def __call__(self, U: np.ndarray) -> np.ndarray:
        out = np.tile(self.median, (len(U), 1))
        for k, model in self.models.items():
            out[:, k] = model.predict(self._design(U))
        return out

    def _design(self, U: np.ndarray) -> np.ndarray:
        """Numeric free features as floats, then each category column one-hot
        (all zero if missing or unseen).
        """
        cols = [_to_float(U[:, np.array(self.numeric, dtype=bool)])]
        for i, index in self.levels.items():
            codes = np.array(
                [-1 if pd.isna(v) else index.get(str(v), -1) for v in U[:, i]]
            )
            cols.append((codes[:, None] == np.arange(len(index))).astype(float))
        return np.concatenate(cols, 1)


def _as_array(X: np.ndarray) -> np.ndarray:
    """X as float64 if all numeric, else as objects, so reference values fit."""
    return X.astype(np.float64 if X.dtype.kind in "biuf" else object)


class _MonotoneBase(BaseEstimator):
    def __init__(
        self,
        estimator: Any = None,
        *,
        monotone_constraints: MonotoneConstraints,
        n_grid: int = 16,
        random_state: int = 0,
    ) -> None:
        self.monotone_constraints = monotone_constraints
        self.estimator = estimator
        self.n_grid = n_grid
        self.random_state = random_state

    def _fit(self, X: Any, y: np.ndarray, default: type) -> None:
        self.__dict__.pop("is_fitted_", None)
        X = _as_array(validate_data(self, X, dtype=None, ensure_all_finite="allow-nan"))
        cst = _constraint_vector(
            self.monotone_constraints,
            X.shape[1],
            getattr(self, "feature_names_in_", None),
        )
        if self.n_grid < 2:
            raise ValueError("n_grid must be at least 2.")
        self.mono_, self.free_ = np.flatnonzero(cst), np.flatnonzero(cst == 0)
        self.sign_ = cst[self.mono_].astype(np.float64)
        M = self._constrained(X)
        values = [np.unique(m[~np.isnan(m)]) for m in M.T]
        if any(len(v) < 2 for v in values):
            raise ValueError("Constrained features must take at least two values.")
        # Grid and knots at quantiles of the distinct values, so a value that most
        # rows share does not collapse them.
        levels = np.linspace(0, 1, self.n_grid)
        self.grids_ = [
            np.unique(np.quantile(v, levels, method="nearest")) for v in values
        ]
        self.bases_ = [
            _ispline_basis(v, len(g)) for v, g in zip(values, self.grids_, strict=True)
        ]
        self.reference_ = _Reference(self.random_state).fit(X[:, self.free_], M)
        if self.reference_.left_out:
            names = getattr(self, "feature_names_in_", None)
            cols = self.free_[self.reference_.left_out]
            listed = ", ".join(str(names[j] if names is not None else j) for j in cols)
            warnings.warn(
                f"Non-numeric features {listed} have more than {_MAX_LEVELS} distinct "
                f"values and are left out of the reference model (the base model "
                f"still uses them).",
                UserWarning,
                stacklevel=3,
            )
        estimator = self.estimator if self.estimator is not None else default()
        self.estimator_ = clone(estimator).fit(X, y)

    def _validate(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "is_fitted_")
        return _as_array(
            validate_data(
                self, X, reset=False, dtype=None, ensure_all_finite="allow-nan"
            )
        )

    def _constrained(self, X: np.ndarray) -> np.ndarray:
        M = X[:, self.mono_]
        if not _is_numeric(M):
            raise ValueError("Constrained features must be numeric.")
        return _to_float(M)

    def _scores(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Constrained scores, scores at the reference rows, those rows and the map
        from X's rows to them.
        """
        # Rows that share their free features get bitwise identical a(u) and curves,
        # so the constraint holds exactly between them.
        key = _row_keys(X[:, self.free_], self.reference_.numeric)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        R = X[first].copy()
        mref = self.reference_(R[:, self.free_])
        R[:, self.mono_] = mref
        # A missing constrained value has no order; it takes the reference value.
        M = self._constrained(X)
        M = np.where(np.isnan(M), mref[inv], M)
        batch = [R]
        for k, g in zip(self.mono_, self.grids_, strict=True):
            for v in g:
                Rv = R.copy()
                Rv[:, k] = v
                batch.append(Rv)
        s = self._base_scores(np.concatenate(batch)).reshape(-1, len(R))

        a_ref = s[0][inv]
        f, j = a_ref.copy(), 1
        for k, (g, (r, P)) in enumerate(zip(self.grids_, self.bases_, strict=True)):
            curves = self.sign_[k] * s[j : j + len(g)].T
            j += len(g)
            w = np.maximum(_ispline_coefs(curves, g, r, P), _WEIGHT_FLOOR) @ P
            moved = _ramps(M[:, k], r) - _ramps(mref[inv, k], r)
            f += self.sign_[k] * (w[inv] * moved).sum(1)
        return f, a_ref, R, inv

    def _base_scores(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class MonotoneTabPFNRegressor(RegressorMixin, _MonotoneBase):
    """TabPFN regression, monotone in the constrained features.

    Args:
        estimator: Cloneable regressor with TabPFN's output_type and
            quantiles prediction arguments. Defaults to TabPFN (package or client).
        monotone_constraints: Dict from feature (column index, or column name
            for a DataFrame) to 1 (increasing) or -1 (decreasing); other features
            are free. A list with one entry of 1, -1 or 0 per feature also works.
            No constrained feature gives the base model unchanged.
        n_grid: Points per constrained feature at which the base model's curve is
            sampled.
        random_state: Seed of the reference models.

    Constrained features must be numeric. Free features can be of any type the
    base model accepts, such as strings. A missing value in a constrained feature takes the
    reference value. Each predicted row queries the base model at up to
    1 + n_grid * K rows, K the number of constrained features; rows that share
    their free features are queried once.
    """

    def fit(self, X: Any, y: Any) -> MonotoneTabPFNRegressor:
        """Fit the reference models and a clone of the base model.

        Args:
            X: Training features, an array or a DataFrame. Constrained features
                must be numeric and take at least two distinct values.
            y: Numeric targets, one per row.

        Returns:
            The fitted wrapper.

        Raises:
            ValueError: If monotone_constraints is invalid, n_grid is below 2, or
                a constrained feature is not numeric or has fewer than two
                distinct values.
        """
        y = column_or_1d(y, dtype=np.float64, warn=True)
        self.y_mean_, self.y_scale_ = float(y.mean()), float(y.std()) + 1e-12
        self._fit(X, y, TabPFNRegressor)
        self.is_fitted_ = True
        return self

    def predict(
        self,
        X: Any,
        *,
        output_type: Literal["mean", "median", "quantiles"] = "mean",
        quantiles: list[float] | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Mean, median or quantiles, each monotone.

        The median and quantiles are the base model's at the reference row, shifted
        by the monotone correction of the mean.
        """
        if output_type not in ("mean", "median", "quantiles"):
            raise ValueError("output_type must be 'mean', 'median', or 'quantiles'.")
        X = self._validate(X)
        kwargs = {} if output_type == "median" else {"quantiles": quantiles}
        if not len(self.mono_):
            if output_type == "mean":
                return self.estimator_.predict(X)
            return self.estimator_.predict(X, output_type=output_type, **kwargs)
        f, a_ref, R, inv = self._scores(X)
        if output_type == "mean":
            return f * self.y_scale_ + self.y_mean_
        shift = (f - a_ref) * self.y_scale_
        ref = self.estimator_.predict(R, output_type=output_type, **kwargs)
        if output_type == "median":
            return np.asarray(ref)[inv] + shift
        return [np.asarray(q)[inv] + shift for q in ref]

    def _base_scores(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(self.estimator_.predict(X)) - self.y_mean_) / self.y_scale_


class MonotoneTabPFNClassifier(ClassifierMixin, _MonotoneBase):
    """Binary TabPFN classification, with the probability of the second class in
    sorted order monotone in the constrained features.

    Args:
        estimator: Cloneable binary classifier with predict_proba. Defaults to TabPFN (package or client).
        monotone_constraints: Dict from feature (column index, or column name
            for a DataFrame) to 1 (increasing) or -1 (decreasing); other features
            are free. A list with one entry of 1, -1 or 0 per feature also works.
            No constrained feature gives the base model unchanged.
        n_grid: Points per constrained feature at which the base model's curve is
            sampled.
        random_state: Seed of the reference models.

    Constrained features must be numeric. Free features can be of any type the
    base model accepts, such as strings. A missing value in a constrained feature takes the
    reference value. Each predicted row queries the base model at up to
    1 + n_grid * K rows, K the number of constrained features; rows that share
    their free features are queried once.
    """

    def fit(self, X: Any, y: Any) -> MonotoneTabPFNClassifier:
        """Fit the reference models and a clone of the base model.

        Args:
            X: Training features, an array or a DataFrame. Constrained features
                must be numeric and take at least two distinct values.
            y: Labels of exactly two classes.

        Returns:
            The fitted wrapper.

        Raises:
            ValueError: If y does not have exactly two classes, monotone_constraints
                is invalid, n_grid is below 2, or a constrained feature is not
                numeric or has fewer than two distinct values.
        """
        y = column_or_1d(y, warn=True)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Only binary classification is supported.")
        self._fit(X, y, TabPFNClassifier)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Probabilities of the first and second class in sorted order, per row."""
        X = self._validate(X)
        if not len(self.mono_):
            return self.estimator_.predict_proba(X)
        f, _, _, _ = self._scores(X)
        p = 1 / (1 + np.exp(-f))
        return np.stack([1 - p, p], 1)

    def predict(self, X: Any) -> np.ndarray:
        """Predicted label per row.

        The second class in sorted order where its monotone probability is above
        0.5, else the first class. With no constrained feature, the base model's
        labels.
        """
        X = self._validate(X)
        if not len(self.mono_):
            return self.estimator_.predict(X)
        f, _, _, _ = self._scores(X)
        return self.classes_[(f > 0).astype(int)]

    def _base_scores(self, X: np.ndarray) -> np.ndarray:
        proba = self.estimator_.predict_proba(X)
        col = np.flatnonzero(self.estimator_.classes_ == self.classes_[1]).item()
        p = np.clip(proba[:, col], _EPS, 1 - _EPS)
        return np.log(p) - np.log1p(-p)
