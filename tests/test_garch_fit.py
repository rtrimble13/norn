"""The fits through arch and norn's acceptance checks (A4-6; methodology §6.3, §6.7,
§6.9; ADR 0002 decisions 1, 5; ADR 0005 decision 7).

Each reason code is produced by the condition it names, by configuration where the
optimizer allows it and by a planted arch result where it does not; an unknown failure
raises. Fits are byte-identical across runs and processes, and the scaling the
optimizer sees is converted back exactly.
"""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from arch.univariate import GARCH, ConstantMean, SkewStudent, StudentsT
from arch.univariate.base import ARCHModelFixedResult, ARCHModelResult

from garch_sim import Truth, sessions, simulate
from norn.errors import FallbackReason, OutputInvariantError, UnknownFitFailure
from norn.model import GARCH_V1, GarchConfig
from norn.volatility import garch as g

HERE = Path(__file__).parent
T_TRUTH = Truth(3e-4, 4e-6, 0.08, 0.0, 0.90, 6.0, None)
GJR_TRUTH = Truth(3e-4, 2e-6, 0.03, 0.10, 0.90, 7.0, -0.2)


def _x(truth: Truth, n: int, seed: int) -> np.ndarray:
    kappa = 0.5 if truth.zeta is None else g.skewt_kappa(truth.nu, truth.zeta, 1e-10)
    return simulate(truth, n, seed, kappa)[0]


@pytest.fixture(scope="module")
def series() -> dict[g.Family, np.ndarray]:
    return {g.Family.GARCH_T: _x(T_TRUTH, 1000, 51), g.Family.GJR_SKEWT: _x(GJR_TRUTH, 1000, 52)}


def _fit(family: g.Family, x: np.ndarray, config: GarchConfig = GARCH_V1) -> g.FitResult:
    return g.fit(family, x, sessions(x.size), config)


@pytest.mark.parametrize("family", list(g.Family))
def test_an_accepted_fit_records_what_is_stored(family: g.Family, series: dict) -> None:
    x = series[family]
    result = _fit(family, x)
    assert isinstance(result, g.AcceptedFit)
    p = result.params
    assert result.n_obs == 1000
    assert result.training_start == sessions(1000)[0].item()
    assert result.training_end == sessions(1000)[-1].item()
    assert all(
        isinstance(v, float)
        for v in (
            p.mu,
            p.omega,
            p.alpha,
            p.gamma,
            p.beta,
            p.nu,
            p.kappa,
            result.loglik,
            result.state,
        )
    )
    named = result.contract_params()
    assert list(named) == [
        "mu",
        "omega",
        "alpha",
        "gamma",
        "beta",
        "nu",
        "skew_lambda",
        "kappa",
        "unconditional_var",
        "z_q95",
        "z_q99",
        "z_es95",
        "z_es99",
    ]
    if family is g.Family.GARCH_T:
        assert (named["gamma"], named["skew_lambda"], named["kappa"]) == (0.0, None, 0.5)
    else:
        assert p.skew_lambda is not None
        assert p.kappa == g.skewt_kappa(p.nu, p.skew_lambda, GARCH_V1.kappa_tol)
    # the state is norn's filter from arch's backcast over the window
    assert result.state == g.filter_variance(p, x, g.arch_backcast(x, GARCH_V1)).next_variance


@pytest.mark.parametrize("family", list(g.Family))
def test_scaling_is_converted_back_exactly(family: g.Family, series: dict) -> None:
    """§6.3: the optimizer sees y = 100·x; at the stored decimal parameters arch's own
    likelihood and variances on x itself are the stored log-likelihood and norn's filter."""
    x = series[family]
    result = _fit(family, x)
    assert isinstance(result, g.AcceptedFit)
    p = result.params
    if family is g.Family.GARCH_T:
        model = ConstantMean(x, volatility=GARCH(1, 0, 1), distribution=StudentsT(), rescale=False)
        values = [p.mu, p.omega, p.alpha, p.beta, p.nu]
    else:
        model = ConstantMean(
            x, volatility=GARCH(1, 1, 1), distribution=SkewStudent(), rescale=False
        )
        values = [p.mu, p.omega, p.alpha, p.gamma, p.beta, p.nu, p.skew_lambda]
    fixed = model.fix(values)
    assert math.isclose(fixed.loglikelihood, result.loglik, rel_tol=1e-10)
    ours = g.filter_variance(p, x, result.initial).variance
    np.testing.assert_allclose(ours, np.asarray(fixed.conditional_volatility) ** 2, rtol=1e-10)


def test_the_window_is_the_most_recent_2520_sessions_and_respects_gaps() -> None:
    """§6.9: at most 2,520 sessions; training_start is the first valid return in the
    window; the fit concatenates across gaps, the state respects them (§6.3–§6.4)."""
    x = _x(T_TRUTH, 3000, 53)
    s = sessions(3000)
    x[400:420] = np.nan  # before the window (it starts at 480): irrelevant
    x[-2520:-2510] = np.nan  # the window's first ten sessions have no return
    x[-6:-3] = np.nan  # a gap inside it, recent enough to move the state
    result = g.fit(g.Family.GARCH_T, x, s, GARCH_V1)
    assert isinstance(result, g.AcceptedFit)
    assert result.n_obs == 2520 - 10 - 3
    assert result.training_start == s[-2510].item()
    assert result.training_end == s[-1].item()
    window = x[-2510:]
    path = g.filter_variance(
        result.params, window, g.arch_backcast(window[~np.isnan(window)], GARCH_V1)
    )
    assert result.state == path.next_variance
    # the same fit through only the window's valid returns: the parameters agree
    concatenated = g.fit(
        g.Family.GARCH_T, window[~np.isnan(window)], sessions(result.n_obs), GARCH_V1
    )
    assert isinstance(concatenated, g.AcceptedFit)
    assert concatenated.params == result.params
    assert concatenated.state != result.state  # the gap moved the state


def test_history_of_504_is_enough_and_503_is_not() -> None:
    x = _x(T_TRUTH, 600, 54)
    assert isinstance(_fit(g.Family.GARCH_T, x[-504:]), g.AcceptedFit)
    short = x.copy()
    short[: 600 - 503] = np.nan
    result = _fit(g.Family.GARCH_T, short)
    assert isinstance(result, g.RejectedFit)
    assert result.reason is FallbackReason.SHORT_HISTORY
    assert (result.n_obs, result.params, result.loglik) == (503, None, None)


@pytest.mark.parametrize(
    ("family", "change", "reason"),
    [
        (g.Family.GARCH_T, {"fit_maxiter": 2}, FallbackReason.NOT_CONVERGED),
        (g.Family.GARCH_T, {"nu_min_accept": 50.0}, FallbackReason.BOUND),
        (g.Family.GARCH_T, {"omega_min": 1.0}, FallbackReason.BOUND),
        (g.Family.GJR_SKEWT, {"zeta_max_accept": 0.01}, FallbackReason.BOUND),
    ],
)
def test_a_configured_check_names_its_reason(
    family: g.Family, change: dict, reason: FallbackReason, series: dict
) -> None:
    result = _fit(family, series[family], dataclasses.replace(GARCH_V1, **change))
    assert isinstance(result, g.RejectedFit)
    assert result.reason is reason
    assert result.params is not None and result.loglik is not None


def test_persistence_is_judged_with_kappa_not_one_half(
    series: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.7: φ = α + β + γκ ≥ 1 is nonstationary even where arch's α + ½γ + β < 1 held."""
    monkeypatch.setattr(g, "skewt_kappa", lambda nu, zeta, tol: 0.5 + 1.0 / 0.1)
    result = _fit(g.Family.GJR_SKEWT, series[g.Family.GJR_SKEWT])
    assert isinstance(result, g.RejectedFit)
    assert result.reason is FallbackReason.NONSTATIONARY
    assert result.params is not None
    assert result.params.alpha + result.params.beta + 0.5 * result.params.gamma < 1.0


@pytest.mark.parametrize(
    "cov",
    [
        lambda k: np.full((k, k), np.nan),  # non-finite
        lambda k: -np.eye(k),  # not positive definite
        None,  # not computable
    ],
    ids=["non_finite", "not_pd", "not_computable"],
)
def test_a_bad_parameter_covariance_is_hessian(
    cov: object, series: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def planted(self: ARCHModelResult) -> pd.DataFrame:
        if cov is None:
            raise np.linalg.LinAlgError("Singular matrix")
        k = len(self.params)
        return pd.DataFrame(cov(k))  # type: ignore[operator]

    monkeypatch.setattr(ARCHModelResult, "param_cov", property(planted))
    result = _fit(g.Family.GARCH_T, series[g.Family.GARCH_T])
    assert isinstance(result, g.RejectedFit)
    assert result.reason is FallbackReason.HESSIAN


def test_an_unknown_failure_raises_rather_than_falls_back(
    series: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: object, *args: object, **kwargs: object) -> None:
        raise RuntimeError("something no reason code names")

    monkeypatch.setattr(ConstantMean, "fit", boom)
    with pytest.raises(UnknownFitFailure, match="no reason code names"):
        _fit(g.Family.GARCH_T, series[g.Family.GARCH_T])


def test_arch_variances_norn_cannot_reproduce_are_an_error(
    series: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If arch's fitted variances were not the model's (its bounds clipped them), the
    fit is not of what norn filters: refused (exit 4), never stored."""
    original = ARCHModelFixedResult.conditional_volatility.func  # type: ignore[attr-defined]
    monkeypatch.setattr(
        ARCHModelFixedResult,
        "conditional_volatility",
        property(lambda self: original(self) * (1 + 1e-7)),
    )
    with pytest.raises(OutputInvariantError, match="arch's fitted variances"):
        _fit(g.Family.GARCH_T, series[g.Family.GARCH_T])


def _fingerprint(result: g.FitResult) -> str:
    assert isinstance(result, g.AcceptedFit)
    floats = [
        *dataclasses.astuple(result.params)[1:],
        *result.tails.quantiles,
        *result.tails.shortfalls,
        result.loglik,
        result.state,
        result.initial.variance,
    ]
    return " ".join("None" if v is None else float(v).hex() for v in floats)


FINGERPRINT_CASES = ((g.Family.GARCH_T, T_TRUTH, 61), (g.Family.GJR_SKEWT, GJR_TRUTH, 62))
FINGERPRINT_SCRIPT = """
import sys
sys.path.insert(0, {tests!r})
import test_garch_fit as t
for family, truth, seed in t.FINGERPRINT_CASES:
    print(t._fingerprint(t._fit(family, t._x(truth, 800, seed))))
"""


def test_fits_are_byte_identical_across_runs_and_processes() -> None:
    """A4-6: the same window gives the same bits, here and in a fresh interpreter."""
    here = []
    for family, truth, seed in FINGERPRINT_CASES:
        first = _fingerprint(_fit(family, _x(truth, 800, seed)))
        assert first == _fingerprint(_fit(family, _x(truth, 800, seed)))
        here.append(first)
    out = subprocess.run(
        [sys.executable, "-c", FINGERPRINT_SCRIPT.format(tests=str(HERE))],
        check=True,
        capture_output=True,
        text=True,
        cwd=HERE,
    )
    assert out.stdout.split("\n")[:2] == here


def test_garch_config_refuses_a_backcast_arch_does_not_use() -> None:
    with pytest.raises(ValueError, match="backcast must be arch's"):
        dataclasses.replace(GARCH_V1, backcast_tau=50)


# ---------------------------------------------------------------------------------------
# A4-18 (norn#69): fits that do not turn on the optimizer's arithmetic (methodology §6.3,
# §6.7). scripts/fit_stability.py measures the same on the golden fixture's fits.
# ---------------------------------------------------------------------------------------

#: Nearly Normal innovations: the likelihood is flat in ν, as it is for many large caps.
FLAT_NU_TRUTH = Truth(3e-4, 4e-6, 0.06, 0.0, 0.92, 200.0, None)
#: arch 9.0.0 with SciPy's defaults (ftol 1e-6, a gradient step of √eps), as before A4-18.
SCIPY_DEFAULTS = dataclasses.replace(
    GARCH_V1, fit_ftol=1e-6, fit_refine_ftol=1e-6, fit_grad_step=2.0**-26
)


def test_a_likelihood_flat_in_nu_is_fitted_to_its_maximum() -> None:
    """With SciPy's √eps gradient step the gradient in ν is rounding noise, and SLSQP
    stops short of the maximum (here at ν ≈ 84, 0.03 below it); norn's settings reach it,
    and a rounding-level change to the returns moves σ_{t+1|t} by far less than 1e-4."""
    x = _x(FLAT_NU_TRUTH, 1500, 7)
    before = _fit(g.Family.GARCH_T, x, SCIPY_DEFAULTS)
    after = _fit(g.Family.GARCH_T, x)
    assert isinstance(before, g.AcceptedFit) and isinstance(after, g.AcceptedFit)
    assert after.loglik > before.loglik + 0.02
    rng = np.random.default_rng(7)
    moved = _fit(g.Family.GARCH_T, x * (1.0 + 2.0**-50 * rng.uniform(-1.0, 1.0, x.size)))
    assert isinstance(moved, g.AcceptedFit)
    assert abs(math.sqrt(moved.state / after.state) - 1.0) < 1e-4


def _params(**change: float) -> g.GarchParams:
    base = g.GarchParams(
        family=g.Family.GJR_SKEWT,
        mu=0.0,
        omega=2e-6,
        alpha=0.05,
        gamma=0.05,
        beta=0.9,
        nu=8.0,
        skew_lambda=-0.1,
        kappa=0.5,
    )
    return dataclasses.replace(base, **change)


@pytest.mark.parametrize(
    "change",
    [{"alpha": -1e-9}, {"beta": -1e-9}, {"gamma": -0.05 - 1e-9}, {"gamma": -0.05 - 1e-17}],
)
def test_arch_constraints_are_held_to_constraint_tol_and_projected(change: dict) -> None:
    """§6.7: SLSQP returns a boundary solution a rounding error either side of it; within
    `constraint_tol` it is on the boundary, and the filter sees it there."""
    p = _params(**change)
    assert g._bound_violation(p, GARCH_V1) is None
    q = g._project(p)
    assert q.alpha >= 0.0 and q.beta >= 0.0 and q.alpha + q.gamma >= 0.0
    assert max(abs(q.alpha - p.alpha), abs(q.beta - p.beta), abs(q.gamma - p.gamma)) <= 1e-9
    assert g._project(_params()) == _params()


@pytest.mark.parametrize("change", [{"alpha": -2e-6}, {"beta": -2e-6}, {"gamma": -0.05 - 2e-6}])
def test_arch_constraints_beyond_constraint_tol_are_bound(change: dict) -> None:
    detail = g._bound_violation(_params(**change), GARCH_V1)
    assert detail is not None and "by more than constraint_tol" in detail


@pytest.mark.parametrize(
    "change",
    [
        {"alpha": 0.0, "gamma": 0.0},  # GARCH-t's α̂ = 0
        {"alpha": 5e-5, "gamma": -5e-5},  # GJR: neither shock moves the variance
        {"alpha": 0.0, "gamma": 9e-5},
    ],
)
def test_no_arch_response_is_bound(change: dict) -> None:
    """§6.7: with max(α̂, α̂ + γ̂) below `alpha_min_accept` the variance is the backcast's
    deterministic decay, β is not identified, and the fit's outcome is the optimizer's."""
    detail = g._bound_violation(_params(**change), GARCH_V1)
    assert detail is not None and detail.startswith("no ARCH response")
    assert g._bound_violation(_params(alpha=0.0, gamma=1e-4), GARCH_V1) is None


@pytest.mark.parametrize("margin, accepted", [(0.5, False), (2.0, True)])
def test_persistence_within_constraint_tol_of_one_is_nonstationary(
    margin: float, accepted: bool, series: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§6.7: arch's α + ½γ + β ≤ 1 is held to about 1e-7, so φ within `constraint_tol` of
    1 is on that boundary: nonstationary, whichever side of 1 the rounding put it."""
    x = series[g.Family.GJR_SKEWT]
    fitted = _fit(g.Family.GJR_SKEWT, x)
    assert isinstance(fitted, g.AcceptedFit)
    p = fitted.params
    target = 1.0 - margin * GARCH_V1.constraint_tol
    kappa = (target - p.alpha - p.beta) / p.gamma
    monkeypatch.setattr(g, "skewt_kappa", lambda nu, zeta, tol: kappa)
    result = _fit(g.Family.GJR_SKEWT, x)
    assert isinstance(result, g.AcceptedFit) is accepted
    if not accepted:
        assert isinstance(result, g.RejectedFit)
        assert result.reason is FallbackReason.NONSTATIONARY


def test_the_refining_fit_starts_where_arch_accepts_a_start(series: dict) -> None:
    """A solution a rounding error outside arch's constraints is put back on them before
    the refining fit starts from it: arch would otherwise start from its own values."""
    y = GARCH_V1.fit_scale * series[g.Family.GJR_SKEWT]
    model = g._arch_model(g.Family.GJR_SKEWT, y)
    result = g._arch_fit(model, None, GARCH_V1.fit_ftol, GARCH_V1)
    raw = np.asarray(result.params, dtype=np.float64).copy()
    # mu, omega, alpha, gamma, beta, eta, lambda: alpha + gamma and the sum just outside
    raw[2], raw[3] = 0.04, -0.04 - 1e-15
    raw[4] = 1.0 - raw[2] - 0.5 * raw[3] + 1e-15

    class Outside:
        params = raw
        model = result.model
        resid = result.resid
        std_resid = result.std_resid

    start = g._feasible_start(Outside())
    assert start[2] + start[3] >= 0.0 and start[2] + 0.5 * start[3] + start[4] <= 1.0
    g._arch_fit(model, start, GARCH_V1.fit_refine_ftol, GARCH_V1)  # arch accepts it
    with pytest.raises(UnknownFitFailure, match="refused the restart"):
        g._arch_fit(model, raw, GARCH_V1.fit_refine_ftol, GARCH_V1)
