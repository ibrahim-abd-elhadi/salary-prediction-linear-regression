# 📈 Salary vs. Experience: Linear Regression from First Principles

[![CI](https://github.com/ibrahim-abd-elhadi/salary-prediction-linear-regression/actions/workflows/ci.yml/badge.svg)](https://github.com/ibrahim-abd-elhadi/salary-prediction-linear-regression/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![NumPy](https://img.shields.io/badge/built%20with-NumPy-013243)
![License](https://img.shields.io/badge/license-MIT-green)

Simple linear regression, done thoroughly. Closed-form OLS, gradient descent, standard errors, confidence and prediction intervals, residual diagnostics and leave-one-out cross-validation are all **implemented from scratch in NumPy** and **verified against scikit-learn** in the test suite.

| Result | Value |
|---|---|
| Salary gain per year of experience | **$9,450** (95% CI $8,674 to $10,226), p ≈ 1e-20 |
| Starting salary (0 years) | $25,792 |
| R² | 0.957 |
| Out-of-sample error (LOOCV RMSE) | **$5,925**, vs $27,883 for predicting the average |
| Prediction for 5 years of experience | $73,042, 95% prediction interval $60,987 to $85,097 |

<p align="center"><img src="reports/figures/fit_with_intervals.png" width="80%" alt="OLS fit with confidence and prediction intervals"></p>

## Why standardise features? A visual answer

<p align="center"><img src="reports/figures/gradient_descent.png" width="100%" alt="Gradient descent on raw vs standardised features"></p>

With raw years of experience, the intercept and slope are strongly coupled, so the cost surface is a long, narrow valley (condition number ≈ 174). Gradient descent must take tiny steps and zig-zags along the valley floor. After standardising, the bowl is round (condition number 1), and gradient descent converges in a few dozen steps, or in a single step at lr = 1. The notebook also shows the stability limit: lr = 1.9 still converges, while lr = 2.05 diverges, exactly as the 2 / λ_max rule predicts.

## What's implemented ([src/linreg.py](src/linreg.py))

| Component | Detail |
|---|---|
| `OLS` | normal equation (via `lstsq`), unbiased σ², covariance matrix, t-statistics, p-values and coefficient CIs |
| `OLS.intervals` | confidence interval for the mean response and **prediction interval** for a new individual |
| `GradientDescentRegressor` | batch GD with optional standardisation, cost history, divergence detection, and weights mapped back to original units |
| `loocv_rmse` | leave-one-out CV in **closed form** from the hat matrix: `e_i / (1 - h_ii)`, so no refitting is needed |

**Tests** ([tests/test_linreg.py](tests/test_linreg.py)) check that:
- OLS coefficients and R² match `sklearn.linear_model.LinearRegression`
- gradient descent converges to the OLS solution, and its cost never increases
- 3-feature synthetic data is recovered
- closed-form LOOCV equals scikit-learn's `LeaveOneOut` refitting
- **95% prediction intervals cover 92-98% of new points** in a 400-trial simulation

## Model checking

<p align="center"><img src="reports/figures/residual_diagnostics.png" width="100%" alt="Residual diagnostics"></p>

The residuals show no curvature or funnel shape. Shapiro-Wilk does not reject normality (p = 0.20), and Durbin-Watson is 1.65, so the interval formulas are justified.

## Quick start

```bash
git clone https://github.com/ibrahim-abd-elhadi/salary-prediction-linear-regression.git
cd salary-prediction-linear-regression
pip install -r requirements.txt
pytest -q
jupyter notebook notebooks/salary_regression.ipynb
```

```python
from linreg import OLS
model = OLS().fit(years, salary)
model.summary()                 # coefficients, std errors, t, p-values, CIs
model.intervals([5.0])          # mean, confidence and prediction intervals
```

## Limitations

30 observations and a single predictor. Role, location and education almost certainly matter as well, so the slope measures association, not causation. Predictions beyond 10.5 years are extrapolation.

## Author

**Ibrahim Abd-Elhady** · [GitHub](https://github.com/ibrahim-abd-elhadi) · [LinkedIn](https://www.linkedin.com/in/ibrahim-abd-elhady)
