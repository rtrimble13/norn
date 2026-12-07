"""Synthetic recovery: GARCH-t and GJR-skew-t (A4-11's GARCH part; test strategy 1).

Series are simulated from fixed seeds with known parameters, fitted through norn, and
the parameters, κ, the one-session variance path and the horizons 1–252 are checked
against the truth.

How the tolerances are derived (none is chosen to pass). For a sample of T returns
the maximum-likelihood estimate is asymptotically N(θ, Σ_T) with Σ_T = I(θ)⁻¹/T, the
inverse information. Σ_T is computed **at the true parameters on the simulated
sample** (arch's numerical Hessian of the log-likelihood, ``compute_param_cov`` with
``robust=False``), so it depends on T and the process, not on the fit being judged.

- Each parameter: |θ̂ᵢ − θᵢ| ≤ 4·SEᵢ, a two-sided per-parameter false-failure
  probability of 6e-5.
- Jointly: (θ̂ − θ)ᵀ Σ_T⁻¹ (θ̂ − θ) ≤ χ²_k(1 − 1e-4), k the number of parameters.
- Any smooth function of the parameters, f (κ; σ²_t at every session; V_t(h) at
  h = 1 … 252): |f(θ̂) − f(θ)| ≤ c·√(∇fᵀ Σ_T ∇f) with c = √χ²_k(1 − 1e-4). By
  Cauchy–Schwarz, the joint bound above implies this for every f at once, to first
  order (delta method), so the many sessions and horizons checked share one error
  budget instead of each spending its own.

At T = 2,520 (the production window) and T = 504 (the minimum) the standard errors
scale as 1/√T, so the same rule is tight on the long series and loose on the short.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from arch.univariate import GARCH, ConstantMean, SkewStudent, StudentsT
from scipy import stats

from garch_sim import Truth, sessions, simulate
from norn.model import GARCH_V1
from norn.volatility import garch as g

SCALE = GARCH_V1.fit_scale
FALSE_FAILURE = 1e-4
BURN = 250  # sessions before the filter's backcast start has decayed below 1e-11
HORIZONS = (1, 5, 10, 21, 63, 126, 252)


def _vector(family: g.Family, p: g.GarchParams | Truth) -> np.ndarray:
    """arch's parameter order on y = SCALE·x."""
    mu, omega = p.mu * SCALE, p.omega * SCALE**2
    if family is g.Family.GARCH_T:
        return np.array([mu, omega, p.alpha, p.beta, p.nu])
    zeta = p.skew_lambda if isinstance(p, g.GarchParams) else p.zeta
    return np.array([mu, omega, p.alpha, p.gamma, p.beta, p.nu, zeta])


def _params(family: g.Family, v: np.ndarray) -> g.GarchParams:
    if family is g.Family.GARCH_T:
        mu, omega, alpha, beta, nu = v
        return g.GarchParams(family, mu / SCALE, omega / SCALE**2, alpha, 0.0, beta, nu, None, 0.5)
    mu, omega, alpha, gamma, beta, nu, zeta = v
    kappa = g.skewt_kappa(nu, zeta, GARCH_V1.kappa_tol)
    return g.GarchParams(family, mu / SCALE, omega / SCALE**2, alpha, gamma, beta, nu, zeta, kappa)


def _information_cov(family: g.Family, truth: Truth, x: np.ndarray) -> np.ndarray:
    """Σ_T at the true parameters on this sample (y = SCALE·x, arch's units)."""
    if family is g.Family.GARCH_T:
        model = ConstantMean(
            SCALE * x, volatility=GARCH(1, 0, 1), distribution=StudentsT(), rescale=False
        )
    else:
        model = ConstantMean(
            SCALE * x, volatility=GARCH(1, 1, 1), distribution=SkewStudent(), rescale=False
        )
    return np.asarray(model.compute_param_cov(_vector(family, truth), robust=False))


def _gradient(f, v: np.ndarray, cov: np.ndarray) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Central differences of f (scalar or array) at v, steps of 1e-3 standard errors."""
    steps = 1e-3 * np.sqrt(np.diag(cov))
    cols = []
    for i, step in enumerate(steps):
        up, dn = v.copy(), v.copy()
        up[i] += step
        dn[i] -= step
        cols.append((np.asarray(f(up)) - np.asarray(f(dn))) / (2 * step))
    return np.stack(cols, axis=-1)


def _bound(grad: np.ndarray, cov: np.ndarray, c: float) -> np.ndarray:
    return c * np.sqrt(np.einsum("...i,ij,...j->...", grad, cov, grad))


class Recovery:
    def __init__(
        self, family: g.Family, truth: Truth, n: int, seed: int, returns: np.ndarray | None = None
    ) -> None:
        self.family, self.truth = family, truth
        kappa = 0.5 if truth.zeta is None else g.skewt_kappa(truth.nu, truth.zeta, 1e-10)
        self.x, self.v, self.v_next = simulate(truth, n, seed, kappa)
        fitted_on = self.x if returns is None else returns(self.x)
        self.fitted_on = fitted_on
        result = g.fit(family, fitted_on, sessions(n), GARCH_V1)
        assert isinstance(result, g.AcceptedFit), result
        self.fit = result
        self.theta = _vector(family, truth)
        self.theta_hat = _vector(family, result.params)
        self.cov = _information_cov(family, truth, self.x)
        k = self.theta.size
        self.c = math.sqrt(stats.chi2.ppf(1 - FALSE_FAILURE, k))

    def path(self, v: np.ndarray) -> np.ndarray:
        """norn's filtered σ²_1 … σ²_T and σ²_{T+1} at parameters v."""
        x = self.fitted_on
        p = _params(self.family, v)
        f = g.filter_variance(p, x, g.arch_backcast(x[~np.isnan(x)], GARCH_V1))
        return np.append(f.variance, f.next_variance)

    def horizons(self, v: np.ndarray) -> np.ndarray:
        p = _params(self.family, v)
        state = self.path(v)[-1]
        return np.array(
            [g.fitted_horizon_variance(state, p.persistence, p.omega, h) for h in HORIZONS]
        )

    def path_exceedances(self) -> int:
        """Sessions after BURN where |σ̂²_t − σ²_t| exceeds c·SE_t (σ²_{T+1} included)."""
        truth_path = np.append(self.v, self.v_next)
        err = self.path(self.theta_hat) - truth_path
        bound = _bound(_gradient(self.path, self.theta, self.cov), self.cov, self.c)
        return int(np.sum(np.abs(err[BURN:]) > bound[BURN:]))


CASES = [
    pytest.param(
        (g.Family.GARCH_T, Truth(3e-4, 4e-6, 0.08, 0.0, 0.90, 6.0, None), 2520, 11),
        id="garch_t-2520",
    ),
    pytest.param(
        (g.Family.GARCH_T, Truth(3e-4, 4e-6, 0.08, 0.0, 0.90, 6.0, None), 504, 12), id="garch_t-504"
    ),
    pytest.param(
        (g.Family.GJR_SKEWT, Truth(3e-4, 2e-6, 0.03, 0.10, 0.90, 7.0, -0.2), 2520, 13),
        id="gjr_skewt-2520",
    ),
]


@pytest.fixture(scope="module", params=CASES)
def recovery(request: pytest.FixtureRequest) -> Recovery:
    return Recovery(*request.param)


def test_parameters_are_recovered(recovery: Recovery) -> None:
    se = np.sqrt(np.diag(recovery.cov))
    delta = recovery.theta_hat - recovery.theta
    assert np.all(np.abs(delta) <= 4.0 * se), delta / se
    distance = float(delta @ np.linalg.solve(recovery.cov, delta))
    assert distance <= recovery.c**2


def test_kappa_is_recovered(recovery: Recovery) -> None:
    """κ̂ from (ν̂, ζ̂) against the true κ, which test_garch_distributions holds to a
    simulation of 10⁷ draws; tolerance by the delta method."""
    if recovery.family is g.Family.GARCH_T:
        assert recovery.fit.params.kappa == 0.5
        return

    def kappa(v: np.ndarray) -> float:
        return _params(recovery.family, v).kappa

    grad = _gradient(kappa, recovery.theta, recovery.cov)
    bound = float(_bound(grad, recovery.cov, recovery.c))
    assert abs(kappa(recovery.theta_hat) - kappa(recovery.theta)) <= bound
    assert recovery.fit.params.kappa == kappa(recovery.theta_hat)


def test_the_filter_at_the_truth_is_the_true_variance_path(recovery: Recovery) -> None:
    """At θ itself norn's filter reproduces the simulated σ²_t once the backcast start
    has decayed: the timing convention (σ²_t from returns through t − 1) is right."""
    ours = recovery.path(recovery.theta)
    truth_path = np.append(recovery.v, recovery.v_next)
    np.testing.assert_allclose(ours[BURN:], truth_path[BURN:], rtol=1e-9)


def test_the_variance_path_and_state_are_recovered(recovery: Recovery) -> None:
    assert recovery.path_exceedances() == 0
    assert recovery.fit.state == recovery.path(recovery.theta_hat)[-1]


def test_horizons_1_to_252_are_recovered(recovery: Recovery) -> None:
    """V_t(h) from the fitted state and exact persistence against the true V_t(h): the
    model's own term structure (no cap or blend, which test_garch_term_structure checks)."""
    truth_p = _params(recovery.family, recovery.theta)
    truth_h = np.array(
        [
            g.fitted_horizon_variance(recovery.v_next, truth_p.persistence, truth_p.omega, h)
            for h in HORIZONS
        ]
    )
    bound = _bound(
        _gradient(recovery.horizons, recovery.theta, recovery.cov), recovery.cov, recovery.c
    )
    err = recovery.horizons(recovery.theta_hat) - truth_h
    assert np.all(np.abs(err) <= bound), err / bound


def test_a_one_session_misalignment_is_detected() -> None:
    """Returns delivered one session late (x_{t−1} filed at t) fit well enough, but
    the filtered variance path no longer matches the truth: the recovery check fails."""
    truth = Truth(3e-4, 4e-6, 0.08, 0.0, 0.90, 6.0, None)

    def late(x: np.ndarray) -> np.ndarray:
        return np.append(np.nan, x[:-1])

    aligned = Recovery(g.Family.GARCH_T, truth, 2520, 11)
    planted = Recovery(g.Family.GARCH_T, truth, 2520, 11, returns=late)
    assert aligned.path_exceedances() == 0
    assert planted.path_exceedances() > 0
