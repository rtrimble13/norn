"""κ and the standardized VaR and ES constants (methodology §6.5, §6.11; ADR 0002
decision 4; fafnir ADR 0038 §3).

Closed forms where they exist (κ = ½ for a symmetric law; the t's quantile and ES),
``arch``'s independent closed forms for the skew-t (``partial_moment``, ``ppf``), and
seeded simulation, whose tolerance is its own standard error: 4·sd/√N, a two-sided
false-failure probability of 6e-5 per check had the seed been free.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from arch.univariate import SkewStudent
from scipy import integrate, stats

from norn.errors import UnknownFitFailure
from norn.model import GARCH_V1
from norn.volatility import garch as g

TOL = GARCH_V1.kappa_tol
LEVELS = GARCH_V1.var_levels
SKEWED = [(2.11, -0.5), (2.5, 0.3), (4.0, -0.3), (7.0, -0.12), (12.0, 0.6), (300.0, -0.9)]


@pytest.mark.parametrize("nu", [2.11, 2.5, 3.0, 4.0, 7.0, 30.0, 300.0])
def test_kappa_is_one_half_for_a_symmetric_t(nu: float) -> None:
    """κ = ½ at ζ = 0 to 1e-12, by the same quadrature the fits use (A4-7)."""
    assert abs(g.skewt_kappa(nu, 0.0, TOL) - 0.5) <= 1e-12


@pytest.mark.parametrize(("nu", "zeta"), SKEWED)
def test_kappa_against_archs_closed_form_partial_moment(nu: float, zeta: float) -> None:
    """arch's lower partial moment of order 2 at 0 is κ in closed form."""
    ref = SkewStudent().partial_moment(2, 0.0, [nu, zeta])
    assert abs(g.skewt_kappa(nu, zeta, TOL) - ref) <= TOL


@pytest.mark.parametrize(("nu", "zeta", "seed"), [(7.0, -0.2, 21), (10.0, 0.3, 22)])
def test_kappa_against_a_long_simulation(nu: float, zeta: float, seed: int) -> None:
    """κ against 10⁷ draws (§6.5), within 4 standard errors of the simulated mean.

    Draws come from arch's inverse distribution function, so the check ties norn's
    density (the quadrature) to an independent sampler. ν ≥ 5 keeps E[z⁴] finite, so
    the standard error exists.
    """
    rng = np.random.default_rng(seed)
    dist = SkewStudent()
    n, chunks = 10_000_000, 10
    total = total_sq = 0.0
    for _ in range(chunks):
        z = np.asarray(dist.ppf(rng.random(n // chunks), [nu, zeta]))
        w = np.where(z < 0.0, z * z, 0.0)
        total += float(w.sum())
        total_sq += float((w * w).sum())
    mean = total / n
    se = math.sqrt((total_sq / n - mean * mean) / n)
    kappa = g.skewt_kappa(nu, zeta, TOL)
    assert abs(kappa - mean) <= 4.0 * se
    # the test has power: arch's ½ is far outside it at these skews
    assert abs(0.5 - mean) > 10.0 * se


@pytest.mark.parametrize(("nu", "zeta"), SKEWED + [(6.0, 0.0)])
def test_skewt_density_is_a_standardized_law(nu: float, zeta: float) -> None:
    """The §6.5 density integrates to 1 with mean 0 and variance 1 (ν > 2)."""
    _, a, b = g._skewt_constants(nu, zeta)
    kink = -a / b

    def moment(k: int) -> float:
        def f(z: float) -> float:
            return z**k * g.skewt_density(z, nu, zeta)

        return (
            integrate.quad(f, -np.inf, kink, limit=200)[0]
            + integrate.quad(f, kink, np.inf, limit=200)[0]
        )

    assert abs(moment(0) - 1.0) < 1e-9
    assert abs(moment(1)) < 1e-9
    if nu > 3.0:  # the quadrature of z² f converges slowly when the tail is near 1/|z|³
        assert abs(moment(2) - 1.0) < 1e-8


@pytest.mark.parametrize(("nu", "zeta"), SKEWED)
@pytest.mark.parametrize("a", [0.001, 0.01, 0.05, 0.5, 0.95])
def test_skewt_quantile_inverts_the_density(nu: float, zeta: float, a: float) -> None:
    """q_a is the inverse distribution function: arch's ppf, and ∫f to q_a equals a."""
    q = g.skewt_quantile(a, nu, zeta)
    assert math.isclose(q, SkewStudent().ppf(a, [nu, zeta]), rel_tol=1e-12, abs_tol=1e-14)
    _, ca, cb = g._skewt_constants(nu, zeta)
    kink = -ca / cb

    def f(z: float) -> float:
        return g.skewt_density(z, nu, zeta)

    if q <= kink:
        mass = integrate.quad(f, -np.inf, q, epsabs=1e-13, limit=200)[0]
    else:
        mass = integrate.quad(f, -np.inf, kink, epsabs=1e-13, limit=200)[0]
        mass += integrate.quad(f, kink, q, epsabs=1e-13, limit=200)[0]
    assert abs(mass - a) < 1e-10


@pytest.mark.parametrize("nu", [2.5, 4.0, 6.0, 30.0])
def test_skewt_constants_reduce_to_the_t_form_at_zero_skew(nu: float) -> None:
    """§6.11: the skew-t's q_a and its quadrature e_a against the t's closed forms."""
    sk = g.skewt_tail_constants(nu, 0.0, LEVELS, TOL)
    t = g.t_tail_constants(nu, LEVELS)
    for a in LEVELS:
        assert math.isclose(sk.quantile(a), t.quantile(a), rel_tol=1e-12)
        assert abs(sk.shortfall(a) - t.shortfall(a)) <= TOL


@pytest.mark.parametrize(("nu", "zeta"), SKEWED)
def test_skewt_shortfall_against_archs_partial_moment(nu: float, zeta: float) -> None:
    """e_a = −(1/a)·∫ z f(z) dz to q_a: arch's first partial moment is its closed form."""
    sk = g.skewt_tail_constants(nu, zeta, LEVELS, TOL)
    dist = SkewStudent()
    for a in LEVELS:
        ref = -dist.partial_moment(1, sk.quantile(a), [nu, zeta]) / a
        assert abs(sk.shortfall(a) - ref) <= TOL


def test_skewt_shortfall_against_a_simulation() -> None:
    """e_a against the mean of 10⁶ seeded draws below q_a, within 4 standard errors."""
    nu, zeta = 7.0, -0.2
    rng = np.random.default_rng(31)
    z = np.asarray(SkewStudent().ppf(rng.random(1_000_000), [nu, zeta]))
    sk = g.skewt_tail_constants(nu, zeta, LEVELS, TOL)
    for a in LEVELS:
        tail = -z[z <= sk.quantile(a)]
        assert abs(tail.size / z.size - a) <= 4.0 * math.sqrt(a * (1 - a) / z.size)
        assert abs(sk.shortfall(a) - tail.mean()) <= 4.0 * tail.std(ddof=1) / math.sqrt(tail.size)


def test_t_and_normal_constants_are_the_contracts_example_values() -> None:
    """fafnir's horizons example states the t (ν = 6) and Normal constants (§6.11)."""
    t = g.t_tail_constants(6.0, LEVELS).contract_columns()
    assert t == {
        "z_q95": -1.586600055166926,
        "z_q99": -2.565978006276703,
        "z_es95": 2.213308767237332,
        "z_es99": 3.2925450628162833,
    }
    n = g.normal_tail_constants(LEVELS).contract_columns()
    assert n == {
        "z_q95": -1.6448536269514729,
        "z_q99": -2.3263478740408408,
        "z_es95": 2.0627128075074253,
        "z_es99": 2.665214220345808,
    }


@pytest.mark.parametrize("nu", [3.0, 6.0, 20.0])
def test_t_shortfall_against_numerical_integration(nu: float) -> None:
    """The McNeil–Frey–Embrechts closed form against ∫ z g(z) dz of the unit t."""
    scale = math.sqrt((nu - 2.0) / nu)
    t = g.t_tail_constants(nu, LEVELS)
    for a in LEVELS:
        q = t.quantile(a)
        integral = integrate.quad(lambda z: z * stats.t.pdf(z / scale, nu) / scale, -np.inf, q)[0]
        assert abs(t.shortfall(a) + integral / a) < 1e-10


def test_every_accepted_skewt_reaches_its_tolerance() -> None:
    """Across the accepted domain (ν > 2.10, |ζ| < 0.99) the quadratures meet kappa_tol
    and never raise: a failure there would stop a run, not fall back."""
    for nu in (2.1001, 2.2, 3.0, 5.0, 10.0, 50.0, 299.0):
        for zeta in (-0.989, -0.6, -0.1, 0.0, 0.1, 0.6, 0.989):
            kappa = g.skewt_kappa(nu, zeta, TOL)
            assert 0.0 < kappa < 1.0
            sk = g.skewt_tail_constants(nu, zeta, LEVELS, TOL)
            assert all(math.isfinite(v) for v in (*sk.quantiles, *sk.shortfalls))


def test_a_quadrature_that_misses_its_tolerance_is_an_error() -> None:
    with pytest.raises(UnknownFitFailure, match="quadrature"):
        g._quad(lambda z: 1.0 / abs(z) ** 0.999, -1.0, 0.0, 1e-14, "planted")


def test_skewt_cdf_inverts_the_quantile() -> None:
    """The PIT of methodology §10 uses F, the closed form the quantile inverts."""
    from norn.volatility.garch import skewt_cdf, skewt_quantile, standardized_t_cdf

    for nu, zeta in ((5.0, -0.3), (8.0, 0.2), (30.0, 0.0)):
        ps = np.array([0.001, 0.05, 0.3, 0.5, 0.7, 0.95, 0.999])
        z = np.array([skewt_quantile(float(p), nu, zeta) for p in ps])
        np.testing.assert_allclose(skewt_cdf(z, nu, zeta), ps, rtol=1e-10)
    assert float(standardized_t_cdf(np.array([0.0]), 6.0)[0]) == 0.5
