"""norn's fixed-parameter filter (methodology §6.3–§6.4; ADR 0002 decision 6, layer 1).

The filter is the stored truth: every state and horizon starts from it. Held to
``arch``'s own recursion at matched initialisation (``fix()``) to 1e-10 relative, the
layer-1 tolerance, and its initial state to ``arch``'s and arima-garch's rules.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from arch.univariate import GARCH, ConstantMean, SkewStudent, StudentsT

from garch_sim import Truth, simulate
from norn.model import GARCH_V1
from norn.volatility import garch as g

GARCH_T = g.GarchParams(g.Family.GARCH_T, 3e-4, 4e-6, 0.08, 0.0, 0.90, 6.0, None, 0.5)
GJR = g.GarchParams(g.Family.GJR_SKEWT, 2e-4, 2e-6, 0.03, 0.10, 0.90, 7.0, -0.2, 0.0)


def _series(params: g.GarchParams, n: int, seed: int) -> np.ndarray:
    truth = Truth(
        params.mu,
        params.omega,
        params.alpha,
        params.gamma,
        params.beta,
        params.nu,
        params.skew_lambda,
    )
    kappa = 0.5 if params.skew_lambda is None else 0.6
    return simulate(truth, n, seed, kappa)[0]


def _arch_fix(params: g.GarchParams, x: np.ndarray, scale: float) -> np.ndarray:
    """arch's conditional variances at fixed parameters, on y = scale·x, in decimal."""
    if params.family is g.Family.GARCH_T:
        model = ConstantMean(
            scale * x, volatility=GARCH(1, 0, 1), distribution=StudentsT(), rescale=False
        )
        values = [params.mu * scale, params.omega * scale**2, params.alpha, params.beta, params.nu]
    else:
        model = ConstantMean(
            scale * x, volatility=GARCH(1, 1, 1), distribution=SkewStudent(), rescale=False
        )
        values = [
            params.mu * scale,
            params.omega * scale**2,
            params.alpha,
            params.gamma,
            params.beta,
            params.nu,
            params.skew_lambda,
        ]
    res = model.fix(values)
    return np.asarray(res.conditional_volatility) ** 2 / scale**2


@pytest.mark.parametrize("params", [GARCH_T, GJR], ids=["garch_t", "gjr_skewt"])
@pytest.mark.parametrize("scale", [1.0, 100.0], ids=["decimal", "scaled"])
def test_filter_equals_arch_fix_at_its_backcast(params: g.GarchParams, scale: float) -> None:
    """A4-7, first box; A4-13 layer 1 (arch half): 1e-10 relative on every variance."""
    x = _series(params, 2520, seed=101)
    ours = g.filter_variance(params, x, g.arch_backcast(x, GARCH_V1)).variance
    theirs = _arch_fix(params, x, scale)
    assert np.max(np.abs(ours / theirs - 1.0)) <= 1e-10


def test_backcast_is_archs() -> None:
    """The backcast is arch's: weights 0.94^j over 75 residuals about the sample mean."""
    x = _series(GARCH_T, 300, seed=7)
    b = g.arch_backcast(x, GARCH_V1)
    expected = GARCH(1, 0, 1).backcast(x - x.mean())
    assert math.isclose(b.variance, expected, rel_tol=1e-14)
    assert (b.squared_residual, b.negative_squared_residual) == (b.variance, 0.5 * b.variance)
    short = x[:40]  # fewer residuals than tau: tau = T
    assert math.isclose(
        g.arch_backcast(short, GARCH_V1).variance,
        GARCH(1, 0, 1).backcast(short - short.mean()),
        rel_tol=1e-14,
    )


def test_the_daily_step_continues_the_filter() -> None:
    """Advancing the stored state one session a day is the same recursion."""
    x = _series(GJR, 600, seed=3)
    init = g.arch_backcast(x[:500], GARCH_V1)
    whole = g.filter_variance(GJR, x, init)
    state = g.filter_variance(GJR, x[:500], init).next_variance
    for i in range(500, 600):
        assert state == whole.variance[i]
        state = g.advance(GJR, state, float(x[i]))
    assert state == whole.next_variance


def test_a_session_without_a_return_advances_by_its_expectation() -> None:
    """§6.4: σ²_{s+1} = ω + φσ²_s on a gap; the gap is respected, not concatenated."""
    params = g.GarchParams(g.Family.GJR_SKEWT, 1e-4, 2e-6, 0.03, 0.10, 0.90, 7.0, -0.2, 0.6)
    x = _series(params, 50, seed=5)
    gapped = x.copy()
    gapped[[10, 11, 30]] = np.nan
    path = g.filter_variance(params, gapped, g.InitialState("stated", 1e-4, 1e-4, 5e-5))
    v = path.variance
    phi = 0.03 + 0.90 + 0.10 * 0.6
    for i in (10, 11, 30):
        assert v[i + 1] == params.omega + phi * v[i]
    # the step after a valid return is the GJR update, with the sign of x − μ
    eps = x[12] - params.mu
    expected = params.omega + (0.03 + 0.10 * (eps < 0)) * eps * eps + 0.90 * v[12]
    assert math.isclose(v[13], expected, rel_tol=1e-15)


def test_an_infinite_return_is_refused_not_filtered() -> None:
    with pytest.raises(Exception, match="infinite"):
        g.advance(GARCH_T, 1e-4, math.inf)


def test_arima_garch_initialisation() -> None:
    """arima-garch v1.4.0: h0 = ω/(1 − α − β), ε²₋₁ = 0, so σ²₁ = ω + β·h0 (A4-13)."""
    x = _series(GARCH_T, 100, seed=9)
    init = g.arima_garch_initial(GARCH_T, x)
    vl = GARCH_T.omega / (1.0 - GARCH_T.alpha - GARCH_T.beta)
    assert (init.variance, init.squared_residual) == (vl, 0.0)
    first = g.filter_variance(GARCH_T, x, init).variance[0]
    assert first == GARCH_T.omega + GARCH_T.beta * vl
    # at the stationarity margin, the sample variance with n − 1, as ag does
    edge = g.GarchParams(g.Family.GARCH_T, 0.0, 1e-6, 0.1, 0.0, 0.9, 6.0, None, 0.5)
    assert g.arima_garch_initial(edge, x).variance == float(np.var(x, ddof=1))
    with pytest.raises(ValueError, match="no GJR"):
        g.arima_garch_initial(GJR, x)
