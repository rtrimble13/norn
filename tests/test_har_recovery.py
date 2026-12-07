"""Synthetic recovery: HAR-RV (A4-11's HAR part; test strategy 1).

A HAR process with known coefficients (``har_sim``) is simulated from a fixed seed and
fed through norn's whole HAR path as an aggregate's returns, x_s = ±√RV_s, so that the
squared-return measure is the simulated RV: :func:`~norn.realized.aggregate_returns`
classifies them, :func:`~norn.volatility.har.fit` estimates on the 2,520-session
rolling window ending at a refit origin, and :func:`~norn.volatility.har.forecasts`
gives the 1-, 5- and 21-session values from the stored coefficients on the quarter
of daily origins after it, as the walk-forward does between refits.

How the tolerances are derived (none is chosen to pass). At each horizon h the truth
is the population direct regression β_h, computed exactly from the process's
autocovariances (``har_sim.population_coefficients``; at h = 1 it is the simulated
coefficients themselves, checked first). The OLS estimate on T rows is asymptotically
N(β_h, Σ_T) with the sandwich covariance **at the truth on the simulated sample**:
Σ_T = (X′X)⁻¹ S (X′X)⁻¹, S = ∑_{|l| ≤ L} (1 − |l|/(L + 1)) ∑_s e_s e_{s−l} x_s x′_{s−l},
e_s = y_s − x′_s β_h the true errors. At h = 1 the errors are martingale differences
(the process is HAR), so L = 0 (White's heteroskedasticity-robust form); at h > 1 rows
fewer than h + 21 sessions apart share an input, so L = h − 1 + 21 (Newey and West's
Bartlett weights). Σ_T depends on T and the process, not on the fit being judged.

- Each coefficient: |β̂ᵢ − βᵢ| ≤ 4·SEᵢ (a two-sided false failure of 6e-5 each).
- Jointly: (β̂ − β)′ Σ_T⁻¹ (β̂ − β) ≤ χ²₄(1 − 10⁻⁴).
- The forecasts: V_HAR(h) = h·x′_t β̂ against h·x′_t β_h at every origin of the quarter
  after the refit, |h·x′_t(β̂ − β_h)| ≤ c·h·√(x′_t Σ_T x_t), c = √χ²₄(1 − 10⁻⁴): the joint bound
  implies it at every origin at once (Cauchy–Schwarz), so one budget covers them all.

**Measured, not assumed.** Over 300 other seeds the joint statistic never exceeded its
bound at any of the three horizons; OLS's O(1/T) small-sample bias, which the
asymptotic covariance ignores, moves the intercept by about a third of a standard error
at T = 2,520 and is absorbed by the 10⁻⁴ budget. A heavier-tailed or more persistent
process than the one simulated (Gamma(10) innovations, persistence 0.80) would need
that bias stated in the tolerance.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from har_sim import HarTruth, population_coefficients, simulate
from norn.model import HAR_V1
from norn.realized import aggregate_returns
from norn.volatility import har as H

FALSE_FAILURE = 1e-4
TRUTH = HarTruth(b0=4e-5, b_d=0.30, b_w=0.30, b_m=0.20, shape=10.0)
WINDOW = HAR_V1.fit_window_max
QUARTER = 63  # daily origins after the refit
N = 80 + WINDOW + QUARTER  # 80 sessions before the window, outside it
SEED = 20261207
C = math.sqrt(stats.chi2.ppf(1 - FALSE_FAILURE, 4))


def _inputs(rv: np.ndarray, seed: int) -> H.HarInputs:
    signs = np.where(np.random.default_rng(seed + 1).random(rv.size) < 0.5, -1.0, 1.0)
    ret = aggregate_returns(np.expm1(signs * np.sqrt(rv)), np.zeros(rv.size))
    sessions = np.datetime64("2000-01-03") + np.arange(rv.size).astype("timedelta64[D]")
    return H.HarInputs(sessions, ret, None, H.Subject.AGGREGATE)


def _sandwich(rv: np.ndarray, h: int, beta: np.ndarray) -> np.ndarray:
    """Σ_T at the truth on the window's measure (see the module)."""
    reg = H.regressors(rv, HAR_V1)
    y, ok = H.targets(rv, h, HAR_V1)
    rows = np.flatnonzero(reg.usable & ok)
    X = reg.design(rows)
    e = y[rows] - X @ beta
    g = X * e[:, None]
    S = g.T @ g
    lags = 0 if h == 1 else h - 1 + 21
    for lag in range(1, lags + 1):
        G = g[lag:].T @ g[:-lag]
        S += (1 - lag / (lags + 1)) * (G + G.T)
    bread = np.linalg.inv(X.T @ X)
    cov: np.ndarray = bread @ S @ bread
    return cov


class Recovery:
    def __init__(self, rv: np.ndarray, seed: int) -> None:
        self.rv = rv
        self.inputs = _inputs(rv, seed)
        self.refit = rv.size - 1 - QUARTER
        self.fit = H.fit(self.inputs, self.refit, HAR_V1)
        measure = H.realized_measure(self.inputs, self.fit.proxy).rv
        self.window = measure[self.refit - WINDOW + 1 : self.refit + 1]
        self.origins = np.arange(self.refit + 1, rv.size)

    def check(self, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        beta = population_coefficients(TRUTH, h)
        b = self.fit.regression(h).coefficients
        assert b is not None
        return b.as_array(), beta, _sandwich(self.window, h, beta)


@pytest.fixture(scope="module")
def recovery() -> Recovery:
    return Recovery(simulate(TRUTH, N, SEED), SEED)


def test_the_population_regression_at_h1_is_the_truth() -> None:
    """The exact projection returns the simulated coefficients at h = 1."""
    expected = np.array([TRUTH.b0, TRUTH.b_d, TRUTH.b_w, TRUTH.b_m])
    assert np.allclose(population_coefficients(TRUTH, 1), expected, rtol=1e-9, atol=1e-15)


def test_the_measure_is_the_simulated_rv(recovery: Recovery) -> None:
    assert recovery.fit.proxy is H.Proxy.SQUARED_RETURN
    assert recovery.fit.n_obs == WINDOW
    window = recovery.rv[recovery.refit - WINDOW + 1 : recovery.refit + 1]
    assert np.allclose(recovery.window, window, rtol=1e-12, atol=0)


@pytest.mark.parametrize("h", [1, 5, 21])
def test_coefficients_are_recovered(recovery: Recovery, h: int) -> None:
    b, beta, cov = recovery.check(h)
    se = np.sqrt(np.diag(cov))
    assert np.all(np.abs(b - beta) <= 4 * se), (b, beta, se)
    d = b - beta
    assert float(d @ np.linalg.solve(cov, d)) <= C * C


@pytest.mark.parametrize("h", [1, 5, 21])
def test_forecasts_are_recovered(recovery: Recovery, h: int) -> None:
    b, beta, cov = recovery.check(h)
    origins = recovery.origins
    out = H.forecasts(recovery.fit, recovery.inputs, origins, HAR_V1, horizons=(h,))
    assert all(r is None for r in out.reasons[h])
    reg = H.regressors(recovery.rv, HAR_V1)
    X = reg.design(origins)
    truth = h * (X @ beta)
    bound = C * h * np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))
    assert np.allclose(out.values[h], h * (X @ b), rtol=1e-12, atol=0)
    assert np.all(np.abs(out.values[h] - truth) <= bound)


def test_a_one_session_misalignment_is_detected(recovery: Recovery) -> None:
    """The measure delivered one session late (RV_{s−1} filed at s): the coefficients
    are shift-invariant and still fit, but the values at the true origins no longer
    match the truth's: the same bound fails."""
    late = np.append(TRUTH.mean, recovery.rv[:-1])
    planted = Recovery(late, SEED)
    h = 1
    _, beta, cov = recovery.check(h)
    origins = recovery.origins
    X = H.regressors(recovery.rv, HAR_V1).design(origins)
    truth = h * (X @ beta)
    bound = C * h * np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))
    aligned = H.forecasts(recovery.fit, recovery.inputs, origins, HAR_V1, horizons=(h,))
    shifted = H.forecasts(planted.fit, planted.inputs, origins, HAR_V1, horizons=(h,))
    assert np.sum(np.abs(aligned.values[h] - truth) > bound) == 0
    assert np.sum(np.abs(shifted.values[h] - truth) > bound) > 0
