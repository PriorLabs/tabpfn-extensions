"""Monotone constraints on a fitted TabPFN, without retraining.

Let u be a row's free features and m its constrained ones, with directions s_k.
The prediction is

    f(x) = a(u) + sum_k s_k [I_k(m_k; u) - I_k(r_k(u); u)]

- r(u) is a reference value of m that reads only u: a ridge regression of m on u,
  fit on the training rows (the median where u does not predict m_k).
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
from typing import Any, Literal

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted

from tabpfn_extensions.misc.sklearn_compat import validate_data
from tabpfn_extensions.utils import TabPFNClassifier, TabPFNRegressor

_RIDGE_LAMBDA = 1e-2
_RIDGE_MIN_R2 = 0.1
_WEIGHT_FLOOR = 1e-4
_SPLINE_SUBDIV = 16
_EPS = 1e-6


def _ramps(t: np.ndarray, g: np.ndarray) -> np.ndarray:
    """[n, G + 1] nondecreasing basis of t [n] on grid g [G].

    G - 1 unit ramps between grid points and two linear edge terms, so a curve keeps
    its end slopes outside the grid.
    """
    span = g[-1] - g[0]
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


class _RidgeReference:
    """r(u): per constrained feature, a ridge regression on u, or the median.

    A feature falls back to its median where a fit on one half of the training rows
    explains at most _RIDGE_MIN_R2 of its variance on the other half.
    """

    def fit(self, U: np.ndarray, M: np.ndarray, seed: int) -> _RidgeReference:
        self.median = np.median(M, 0)
        self.coef = None
        if U.shape[1] == 0:
            return self
        self.mu = np.nan_to_num(np.nanmean(U, 0))
        self.sd = np.maximum(np.where(np.isfinite(U), U, self.mu).std(0), 1e-8)
        A = self._design(U)
        half = np.random.default_rng(seed).permutation(len(A)) < len(A) // 2
        pred = A[~half] @ self._solve(A[half], M[half])
        held = M[~half]
        r2 = 1 - ((held - pred) ** 2).mean(0) / np.maximum(held.var(0), 1e-12)
        self.use = r2 > _RIDGE_MIN_R2
        self.coef = self._solve(A, M)
        return self

    def __call__(self, U: np.ndarray) -> np.ndarray:
        out = np.tile(self.median, (len(U), 1))
        if self.coef is not None:
            out[:, self.use] = (self._design(U) @ self.coef)[:, self.use]
        return out

    def _design(self, U: np.ndarray) -> np.ndarray:
        U = np.where(np.isfinite(U), U, self.mu)
        return np.concatenate([(U - self.mu) / self.sd, np.ones((len(U), 1))], 1)

    @staticmethod
    def _solve(A: np.ndarray, Y: np.ndarray) -> np.ndarray:
        eye = np.eye(A.shape[1])
        eye[-1, -1] = 0  # no penalty on the intercept
        return np.linalg.solve(A.T @ A + _RIDGE_LAMBDA * len(A) * eye, A.T @ Y)


class _MonotoneBase(BaseEstimator):
    def __init__(
        self,
        monotonic_cst: Any,
        estimator: Any = None,
        *,
        n_grid: int = 16,
        random_state: int = 0,
    ) -> None:
        self.monotonic_cst = monotonic_cst
        self.estimator = estimator
        self.n_grid = n_grid
        self.random_state = random_state

    def _fit(self, X: Any, y: np.ndarray, default: type) -> None:
        self.__dict__.pop("is_fitted_", None)
        X = validate_data(self, X, dtype=np.float64, ensure_all_finite="allow-nan")
        cst = np.asarray(self.monotonic_cst)
        if cst.shape != (X.shape[1],) or not np.isin(cst, (-1, 0, 1)).all():
            raise ValueError("monotonic_cst needs one entry of -1, 0 or 1 per feature.")
        if not cst.any():
            raise ValueError("monotonic_cst constrains no feature.")
        if self.n_grid < 2:
            raise ValueError("n_grid must be at least 2.")
        self.mono_, self.free_ = np.flatnonzero(cst), np.flatnonzero(cst == 0)
        self.sign_ = cst[self.mono_].astype(np.float64)
        M = X[:, self.mono_]
        if not np.isfinite(M).all():
            raise ValueError("Constrained features must not contain NaN or inf.")
        if (M.min(0) == M.max(0)).any():
            raise ValueError("Constrained features must take at least two values.")
        levels = np.linspace(0, 1, self.n_grid)
        self.grids_ = [
            np.unique(np.quantile(M[:, k], levels)) for k in range(M.shape[1])
        ]
        self.bases_ = [
            _ispline_basis(M[:, k], len(g)) for k, g in enumerate(self.grids_)
        ]
        self.reference_ = _RidgeReference().fit(X[:, self.free_], M, self.random_state)
        estimator = self.estimator if self.estimator is not None else default()
        self.estimator_ = clone(estimator).fit(X, y)

    def _scores(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Constrained scores, scores at the reference rows, those rows and the map
        from X's rows to them.
        """
        check_is_fitted(self, "is_fitted_")
        X = validate_data(
            self, X, reset=False, dtype=np.float64, ensure_all_finite="allow-nan"
        )
        M = X[:, self.mono_]
        if not np.isfinite(M).all():
            raise ValueError("Constrained features must not contain NaN or inf.")
        # Rows that share their free features get bitwise identical a(u) and curves,
        # so the constraint holds exactly between them.
        _, first, inv = np.unique(
            X[:, self.free_], axis=0, return_index=True, return_inverse=True
        )
        inv = inv.ravel()
        R = X[first].copy()
        mref = self.reference_(R[:, self.free_])
        R[:, self.mono_] = mref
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
        monotonic_cst: One entry per feature: 1 increasing, -1 decreasing, 0 free.
        estimator: Cloneable regressor with TabPFN's output_type and quantiles
            prediction arguments. Defaults to TabPFN (package or client).
        n_grid: Points per constrained feature at which the base model's curve is
            sampled.
        random_state: Seed of the reference's held-out split.

    Features must be numeric; constrained ones must be finite. Each predicted row
    queries the base model at up to 1 + n_grid * K rows, K the number of constrained
    features; rows that share their free features are queried once.
    """

    def fit(self, X: Any, y: Any) -> MonotoneTabPFNRegressor:
        y = np.asarray(y, dtype=np.float64)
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
        f, a_ref, R, inv = self._scores(X)
        if output_type == "mean":
            return f * self.y_scale_ + self.y_mean_
        shift = (f - a_ref) * self.y_scale_
        if output_type == "median":
            return (
                np.asarray(self.estimator_.predict(R, output_type="median"))[inv]
                + shift
            )
        q_ref = self.estimator_.predict(R, output_type="quantiles", quantiles=quantiles)
        return [np.asarray(q)[inv] + shift for q in q_ref]

    def _base_scores(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(self.estimator_.predict(X)) - self.y_mean_) / self.y_scale_


class MonotoneTabPFNClassifier(ClassifierMixin, _MonotoneBase):
    """Binary TabPFN classification, P(classes_[1]) monotone in the constrained
    features.

    Args:
        monotonic_cst: One entry per feature: 1 increasing, -1 decreasing, 0 free.
        estimator: Cloneable binary classifier with predict_proba. Defaults to
            TabPFN (package or client).
        n_grid: Points per constrained feature at which the base model's curve is
            sampled.
        random_state: Seed of the reference's held-out split.

    Features must be numeric; constrained ones must be finite. Each predicted row
    queries the base model at up to 1 + n_grid * K rows, K the number of constrained
    features; rows that share their free features are queried once.
    """

    def fit(self, X: Any, y: Any) -> MonotoneTabPFNClassifier:
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Only binary classification is supported.")
        self._fit(X, y, TabPFNClassifier)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """[P(classes_[0]), P(classes_[1])] per row."""
        f, _, _, _ = self._scores(X)
        p = 1 / (1 + np.exp(-f))
        return np.stack([1 - p, p], 1)

    def predict(self, X: Any) -> np.ndarray:
        f, _, _, _ = self._scores(X)
        return self.classes_[(f > 0).astype(int)]

    def _base_scores(self, X: np.ndarray) -> np.ndarray:
        proba = self.estimator_.predict_proba(X)
        col = np.flatnonzero(self.estimator_.classes_ == self.classes_[1]).item()
        p = np.clip(proba[:, col], _EPS, 1 - _EPS)
        return np.log(p) - np.log1p(-p)
