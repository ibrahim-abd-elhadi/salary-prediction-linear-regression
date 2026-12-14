import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from linreg import OLS, GradientDescentRegressor, loocv_rmse  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "salary_data.csv"


@pytest.fixture(scope="module")
def xy():
    df = pd.read_csv(DATA)
    return df["YearsExperience"].to_numpy(), df["Salary"].to_numpy()


def test_ols_matches_sklearn(xy):
    X, y = xy
    ours = OLS().fit(X, y)
    sk = LinearRegression().fit(X[:, None], y)
    assert ours.intercept_ == pytest.approx(sk.intercept_)
    assert ours.slope_[0] == pytest.approx(sk.coef_[0])
    assert ours.r2() == pytest.approx(sk.score(X[:, None], y))


def test_gradient_descent_converges_to_ols(xy):
    X, y = xy
    gd = GradientDescentRegressor(learning_rate=0.1, n_iter=5000).fit(X, y)
    ols = OLS().fit(X, y)
    assert gd.intercept_ == pytest.approx(ols.intercept_, rel=1e-4)
    assert gd.slope_[0] == pytest.approx(ols.slope_[0], rel=1e-4)
    costs = [h[0] for h in gd.history_]
    assert all(a >= b - 1e-12 for a, b in zip(costs, costs[1:])), "cost must not increase"


def test_multivariate_recovery():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    y = 2 + X @ np.array([1.5, -3.0, 0.5]) + rng.normal(scale=0.1, size=500)
    np.testing.assert_allclose(OLS().fit(X, y).coef_, [2, 1.5, -3.0, 0.5], atol=0.03)
    gd = GradientDescentRegressor(n_iter=5000).fit(X, y)
    np.testing.assert_allclose(gd.slope_, [1.5, -3.0, 0.5], atol=0.03)


def test_loocv_closed_form_matches_refitting(xy):
    X, y = xy
    scores = cross_val_score(LinearRegression(), X[:, None], y, cv=LeaveOneOut(),
                             scoring="neg_mean_squared_error")
    assert loocv_rmse(X, y) == pytest.approx(np.sqrt(-scores.mean()))


def test_prediction_interval_coverage():
    """About 95% of new observations should fall inside the 95% prediction interval."""
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(400):
        x = rng.uniform(0, 10, 30)
        y = 5 + 2 * x + rng.normal(scale=2, size=30)
        m = OLS().fit(x, y)
        x_new = rng.uniform(0, 10, 1)
        iv = m.intervals(x_new)
        y_new = 5 + 2 * x_new[0] + rng.normal(scale=2)
        hits += iv["pi_low"][0] <= y_new <= iv["pi_high"][0]
    assert 0.92 <= hits / 400 <= 0.98


def test_confidence_interval_narrower_than_prediction_interval(xy):
    X, y = xy
    iv = OLS().fit(X, y).intervals(np.array([5.0]))
    assert iv["pi_low"] < iv["ci_low"] < iv["mean"] < iv["ci_high"] < iv["pi_high"]
