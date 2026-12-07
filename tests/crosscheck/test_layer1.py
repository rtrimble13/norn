"""Layer 1 of the cross-check: fixed parameters, matched initialisation (ADR 0002
decision 6; test strategy, test 2; A4-13).

On every committed series, for each parameter vector, under Normal and Student t
errors, norn's filter and `ag`'s filter-only path agree on every session's variance
and on every horizon 1–252 from the last session, to 1e-10 relative:

- from arima-garch's initialisation (h₀ = ω/(1 − α − β), ε²₀ = 0), `ag` starting fresh
  from a model file with no state, and norn from :func:`arima_garch_initial`;
- from arch's backcast, stated to `ag` (``--initial-variance b --initial-sq-residual
  b``), and norn from :func:`arch_backcast` over the fit's returns.

A session without a valid return (a gap) advances norn's state by its expectation,
σ²_{s+1} = ω + φσ²_s (methodology §6.4). `ag` has no gaps; its own forecast is the
same expectation, so each gap is checked against `ag forecast` from the model `ag
filter` left before it, and `ag filter` resumes after it from the gap's last
variance stated as h₀ = ε²₀ (then h₁ = ω + (α + β)·h₀, the expectation step).

At arch's backcast the log-likelihood of the fit's returns, which is what the
distribution changes, agrees between `ag filter` and `arch`'s ``fix()`` to 1e-10
relative: the two tools' likelihoods differ only in their initialisation, which is
what layer 2 relies on. And norn's filter from arch's backcast equals ``fix()``'s
variances on every committed series (the arch half of layer 1, which needs no `ag`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from arch.univariate import GARCH, ConstantMean, Normal, StudentsT
from xc import (
    AG_MIN_VARIANCE,
    FLOOR_MARGIN,
    Ag,
    Series,
    ag_filter,
    ag_forecast,
    load,
    max_relative_difference,
    series_names,
    write_model,
)

from norn.model import GARCH_V1
from norn.volatility import garch as g

RTOL = 1e-10  # ADR 0002 decision 6
HORIZONS = GARCH_V1.max_derived_horizon  # 1 … 252 (methodology §2.1)

#: GARCH(1,1) parameter vectors in decimal units (§2): typical, persistence 0.995 at
#: the cap (§6.6), and low persistence with a large intercept and a negative mean.
PARAMS = {
    "typical": (2e-4, 3e-6, 0.07, 0.91),
    "persistent": (0.0, 4e-7, 0.04, 0.955),
    "low_persistence": (-1e-4, 3e-5, 0.15, 0.60),
}
DISTRIBUTIONS = {"normal": None, "t": 5.5}
INITS = ("arima_garch", "arch_backcast")


def _params(name: str) -> g.GarchParams:
    mu, omega, alpha, beta = PARAMS[name]
    return g.GarchParams(g.Family.GARCH_T, mu, omega, alpha, 0.0, beta, 30.0, None, 0.5)


def _runs(x: np.ndarray) -> list[tuple[bool, int, int]]:
    """(valid, start, stop) for each maximal run of valid returns or of gaps."""
    valid = ~np.isnan(x)
    out: list[tuple[bool, int, int]] = []
    start = 0
    for i in range(1, x.size + 1):
        if i == x.size or valid[i] != valid[start]:
            out.append((bool(valid[start]), start, i))
            start = i
    return out


def _initial(init: str, p: g.GarchParams, s: Series) -> g.InitialState:
    if init == "arima_garch":
        return g.arima_garch_initial(p, s.valid)
    return g.arch_backcast(s.valid, GARCH_V1)


def _ag_path(
    ag: Ag, work: Path, p: g.GarchParams, s: Series, nu: float | None, init: g.InitialState
) -> tuple[np.ndarray, np.ndarray]:
    """`ag`'s variance for every session, and its σ²_{t+k|t}, k = 1 … 252, from the last."""
    runs = _runs(s.returns)
    if not (runs[0][0] and runs[-1][0]):
        raise AssertionError(f"{s.name} must start and end with a valid return")
    model = write_model(work / "params.json", p.mu, p.omega, p.alpha, p.beta)
    variance = np.empty(s.returns.size)
    stated: float | None = None if init.rule == "arima_garch" else init.variance
    for k, (valid, start, stop) in enumerate(runs):
        tag = f"run{k}"
        if valid:
            out = ag_filter(ag, work, tag, model, s.returns[start:stop], nu, stated)
            variance[start:stop] = out.variance
            model = out.model
        else:
            gap = ag_forecast(ag, work, tag, model, stop - start)
            variance[start:stop] = gap
            stated = float(gap[-1])
    return variance, ag_forecast(ag, work, "end", model, HORIZONS)


@pytest.mark.parametrize("init", INITS)
@pytest.mark.parametrize("dist", list(DISTRIBUTIONS))
@pytest.mark.parametrize("pname", list(PARAMS))
@pytest.mark.parametrize("name", series_names())
def test_filter_and_horizons_equal_ags(
    ag: Ag, tmp_path: Path, name: str, pname: str, dist: str, init: str
) -> None:
    s = load(name)
    p = _params(pname)
    start = _initial(init, p, s)
    ours = g.filter_variance(p, s.returns, start)
    theirs, steps = _ag_path(ag, tmp_path, p, s, DISTRIBUTIONS[dist], start)

    # the floor ag has and norn has not decides nothing here
    floor = FLOOR_MARGIN * AG_MIN_VARIANCE
    assert min(float(theirs.min()), float(steps.min()), float(ours.variance.min())) > floor

    worst = max_relative_difference(ours.variance, theirs)
    assert worst <= RTOL, f"{name}/{pname}/{init}: filtered variance differs by {worst:.3e}"

    # horizons 1 … 252: norn's fitted term structure (§6.5) against ag's recursion
    phi, omega = p.persistence, p.omega
    cumulative = np.array(
        [g.fitted_horizon_variance(ours.next_variance, phi, omega, h) for h in range(1, 253)]
    )
    ag_cumulative = np.array([math.fsum(steps[:h]) for h in range(1, 253)])
    per_session = np.diff(cumulative, prepend=0.0)
    assert steps[0] == pytest.approx(ours.next_variance, rel=RTOL, abs=0.0)
    worst_h = max_relative_difference(cumulative, ag_cumulative)
    assert worst_h <= RTOL, f"{name}/{pname}/{init}: V_t(h) differs by {worst_h:.3e}"
    worst_k = max_relative_difference(per_session, steps)
    assert worst_k <= RTOL, f"{name}/{pname}/{init}: σ²_t+k|t differs by {worst_k:.3e}"


def _arch_fix(p: g.GarchParams, x: np.ndarray, nu: float | None, scale: float) -> object:
    dist = Normal() if nu is None else StudentsT()
    model = ConstantMean(scale * x, volatility=GARCH(1, 0, 1), distribution=dist, rescale=False)
    values = [p.mu * scale, p.omega * scale**2, p.alpha, p.beta]
    return model.fix(values if nu is None else [*values, nu])


@pytest.mark.parametrize("dist", list(DISTRIBUTIONS))
@pytest.mark.parametrize("pname", list(PARAMS))
@pytest.mark.parametrize("name", series_names())
def test_loglikelihood_at_archs_backcast_equals_archs(
    ag: Ag, tmp_path: Path, name: str, pname: str, dist: str
) -> None:
    """The fit's returns at arch's backcast: `ag filter`'s log-likelihood is arch's."""
    s = load(name)
    p = _params(pname)
    nu = DISTRIBUTIONS[dist]
    b = g.arch_backcast(s.valid, GARCH_V1)
    model = write_model(tmp_path / "params.json", p.mu, p.omega, p.alpha, p.beta)
    out = ag_filter(ag, tmp_path, "ll", model, s.valid, nu, b.variance)
    res = _arch_fix(p, s.valid, nu, 1.0)
    arch_ll = float(res.loglikelihood)  # type: ignore[attr-defined]
    arch_var = np.asarray(res.conditional_volatility) ** 2  # type: ignore[attr-defined]
    assert max_relative_difference(out.variance, arch_var) <= RTOL
    assert math.isclose(out.log_likelihood, arch_ll, rel_tol=RTOL, abs_tol=0.0), (
        f"{name}/{pname}/{dist}: ag {out.log_likelihood!r}, arch {arch_ll!r}"
    )
    assert math.isclose(math.fsum(out.loglik), out.log_likelihood, rel_tol=1e-12)


@pytest.mark.parametrize("scale", [1.0, GARCH_V1.fit_scale], ids=["decimal", "fit_scale"])
@pytest.mark.parametrize("pname", list(PARAMS))
@pytest.mark.parametrize("name", series_names())
def test_filter_at_archs_backcast_equals_arch_fix(name: str, pname: str, scale: float) -> None:
    """Layer 1, arch's half, on the committed series (no `ag` needed); the unit test
    ``tests/test_garch_filter.py`` holds the same for GJR on simulated series."""
    s = load(name)
    p = _params(pname)
    ours = g.filter_variance(p, s.valid, g.arch_backcast(s.valid, GARCH_V1)).variance
    res = _arch_fix(p, s.valid, None, scale)
    theirs = np.asarray(res.conditional_volatility) ** 2 / scale**2  # type: ignore[attr-defined]
    assert max_relative_difference(ours, theirs) <= RTOL
