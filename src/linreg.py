"""Linear regression from scratch: closed-form OLS, gradient descent, and statistical inference.

Only NumPy and SciPy (for the t-distribution) are used. The results match scikit-learn and textbook formulas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats


def _design(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(len(X)), X])


@dataclass
class OLS:
    """Ordinary least squares via the normal equation, with standard errors and intervals."""

    coef_: np.ndarray | None = None  # [intercept, slope_1, ...]

    def fit(self, X, y) -> "OLS":
        A, y = _design(X), np.asarray(y, dtype=float)
        # lstsq solves the normal equation (A^T A) b = A^T y in a numerically stable way
        self.coef_, *_ = np.linalg.lstsq(A, y, rcond=None)
        self._A, self._y = A, y
        resid = y - A @ self.coef_
        self.n_, self.p_ = A.shape
        self.dof_ = self.n_ - self.p_
        self.sigma2_ = resid @ resid / self.dof_  # unbiased residual variance
        self.cov_ = self.sigma2_ * np.linalg.inv(A.T @ A)
        return self

    @property
    def intercept_(self) -> float:
        return float(self.coef_[0])

    @property
    def slope_(self) -> np.ndarray:
        return self.coef_[1:]

    def predict(self, X) -> np.ndarray:
        return _design(X) @ self.coef_

    def r2(self, X=None, y=None) -> float:
        X = self._A[:, 1:] if X is None else X
        y = self._y if y is None else np.asarray(y, dtype=float)
        resid = y - self.predict(X)
        return 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))

    def summary(self, alpha: float = 0.05) -> dict:
        se = np.sqrt(np.diag(self.cov_))
        t = self.coef_ / se
        p = 2 * stats.t.sf(np.abs(t), self.dof_)
        q = stats.t.ppf(1 - alpha / 2, self.dof_)
        return {"coef": self.coef_, "std_err": se, "t": t, "p_value": p,
                "ci_low": self.coef_ - q * se, "ci_high": self.coef_ + q * se}

    def intervals(self, X, alpha: float = 0.05) -> dict:
        """Confidence interval for the mean response and prediction interval for a new observation."""
        A = _design(X)
        mean = A @ self.coef_
        var_mean = np.einsum("ij,jk,ik->i", A, self.cov_, A)
        q = stats.t.ppf(1 - alpha / 2, self.dof_)
        se_mean, se_pred = np.sqrt(var_mean), np.sqrt(var_mean + self.sigma2_)
        return {"mean": mean,
                "ci_low": mean - q * se_mean, "ci_high": mean + q * se_mean,
                "pi_low": mean - q * se_pred, "pi_high": mean + q * se_pred}


@dataclass
class GradientDescentRegressor:
    """Batch gradient descent on the mean squared error.

    By default X is standardised, which makes the cost surface round so one learning rate suits every direction.
    Set `standardize_x=False` to see why that matters. The learned weights are mapped back to the original units.
    """

    learning_rate: float = 0.1
    n_iter: int = 1000
    tol: float = 1e-10
    standardize_x: bool = True
    init: tuple | None = None  # starting (intercept, *weights) in internal units; zeros by default
    history_: list = field(default_factory=list, repr=False)

    def fit(self, X, y) -> "GradientDescentRegressor":
        X = np.asarray(X, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        y = np.asarray(y, dtype=float)
        if self.standardize_x:
            self.mu_, self.sd_ = X.mean(0), X.std(0)
        else:
            self.mu_, self.sd_ = np.zeros(X.shape[1]), np.ones(X.shape[1])
        self.y_mu_, self.y_sd_ = y.mean(), y.std()
        Z, t = (X - self.mu_) / self.sd_, (y - self.y_mu_) / self.y_sd_
        if self.init is None:
            w, b = np.zeros(Z.shape[1]), 0.0
        else:
            b, w = float(self.init[0]), np.asarray(self.init[1:], dtype=float)
        self.history_ = []
        for _ in range(self.n_iter):
            err = Z @ w + b - t
            cost = (err @ err) / (2 * len(t))
            self.history_.append((cost, b, *w))
            grad_w, grad_b = Z.T @ err / len(t), err.mean()
            w, b = w - self.learning_rate * grad_w, b - self.learning_rate * grad_b
            if not np.isfinite(cost):
                break  # diverged: learning rate too large
            if len(self.history_) > 1 and abs(self.history_[-2][0] - cost) < self.tol:
                break
        self.n_iter_ = len(self.history_)
        # back to original units: y = y_mu + y_sd * (b + w·(x - mu)/sd)
        self.slope_ = self.y_sd_ * w / self.sd_
        self.intercept_ = float(self.y_mu_ + self.y_sd_ * b - self.slope_ @ self.mu_)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        X = X[:, None] if X.ndim == 1 else X
        return self.intercept_ + X @ self.slope_


def loocv_rmse(X, y) -> float:
    """Leave-one-out CV error, computed in closed form from the hat matrix (no refitting)."""
    A, y = _design(X), np.asarray(y, dtype=float)
    H = A @ np.linalg.pinv(A.T @ A) @ A.T
    resid = y - H @ y
    return float(np.sqrt(np.mean((resid / (1 - np.diag(H))) ** 2)))
