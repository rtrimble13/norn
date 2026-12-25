"""GARCH-t and GJR-skew-t: fits through ``arch``, and everything after the fit in norn's
own code (ADR 0002 decisions 1, 2, 4, 5; ADR 0005; methodology §6.3–§6.7, §6.11).

``arch`` (pinned) estimates parameters and nothing else. The fixed-parameter filter,
the stored state, κ, the term structure, the cap and blend above 63 sessions, and the
VaR and ES constants are written here from the methodology; ``arch``'s forecast
functions are never called. Units are methodology §2: decimal excess log returns, and
variance per session of them.

The API is arrays in, frozen dataclasses out. It knows nothing of the data layer: a
caller hands it a security's excess log returns over its sessions, with NaN where a
session has no valid one-session return (§3.2–§3.4).

Initial state. The recursion's pre-sample values are an :class:`InitialState`:
:func:`arch_backcast` reproduces ``arch``'s (the state every stored value starts from)
and :func:`arima_garch_initial` reproduces arima-garch's, for layer 1 of the
cross-check (ADR 0002 decision 6, A4-13).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from enum import StrEnum
from typing import Any

import numpy as np
from arch.univariate import GARCH, ConstantMean, SkewStudent, StudentsT
from arch.utility.exceptions import StartingValueWarning
from numpy.typing import NDArray
from scipy import integrate, special, stats

from norn.errors import FallbackReason, InputError, OutputInvariantError, UnknownFitFailure
from norn.model import GarchConfig

FloatArray = NDArray[np.float64]

#: norn's filter must reproduce the conditional variances ``arch`` maximized its
#: likelihood on, to the layer-1 tolerance of ADR 0002 decision 6. A fit whose arch
#: variances differ (arch clips variances at loose bounds while it optimizes) is not a
#: fit of the model norn filters, and is an error rather than a stored number.
FILTER_AGREEMENT_RTOL = 1e-10

#: arima-garch's stationarity margin and variance floor (``GarchParameters::
#: unconditionalVariance`` and ``ag::util::MIN_VARIANCE``, v1.4.0), reproduced only by
#: :func:`arima_garch_initial`.
ARIMA_GARCH_STATIONARITY_MARGIN = 1e-10
ARIMA_GARCH_MIN_VARIANCE = 1e-10

#: The contract's limitation code for multi-session VaR and ES (fafnir's manifest
#: example; methodology §6.11, §14).
VAR_MULTI_SESSION_LIMITATION = "var_10d_approximation"


class Family(StrEnum):
    """The two GARCH-family series of methodology §6.1, named as the contract names them."""

    GARCH_T = "garch_t"  # GARCH(1,1), Student t, ν estimated
    GJR_SKEWT = "gjr_skewt"  # GJR(1,1), Hansen's skewed t, ν and ζ estimated


# ---------------------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GarchParams:
    """One fit's parameters in decimal units (methodology §2.2), float64.

    ``gamma`` is 0.0 for GARCH-t, whose model has no asymmetric term, and ``kappa`` is
    then exactly 0.5 (a symmetric law). ``skew_lambda`` is Hansen's ζ (arch's
    ``lambda``) and is ``None`` for GARCH-t: it is not a parameter of that model.
    """

    family: Family
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float
    skew_lambda: float | None
    kappa: float

    @property
    def persistence(self) -> float:
        """φ = α + β + γκ (methodology §6.5)."""
        return self.alpha + self.beta + self.gamma * self.kappa

    @property
    def long_run_variance(self) -> float:
        """V_L = ω / (1 − φ); refused when φ ≥ 1, where it does not exist."""
        phi = self.persistence
        if not phi < 1.0:
            raise ValueError(f"no long-run variance at persistence {phi!r} >= 1")
        return self.omega / (1.0 - phi)


# ---------------------------------------------------------------------------------------
# The filter and its initial state (methodology §6.3–§6.4)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class InitialState:
    """The pre-sample values the recursion starts from.

    The first session's variance is σ²₁ = ω + α·e2 + γ·e2_neg + β·h0, with ``variance``
    h0 the pre-sample conditional variance, ``squared_residual`` e2 the pre-sample ε²
    and ``negative_squared_residual`` e2_neg the pre-sample ε²·1{ε<0}.
    """

    rule: str
    variance: float
    squared_residual: float
    negative_squared_residual: float

    def __post_init__(self) -> None:
        values = (self.variance, self.squared_residual, self.negative_squared_residual)
        if not all(math.isfinite(v) and v >= 0.0 for v in values) or self.variance <= 0.0:
            raise ValueError(f"an initial state must be finite, h0 > 0, e2 >= 0: {values!r}")


def arch_backcast(returns: FloatArray, config: GarchConfig) -> InitialState:
    """``arch``'s backcast (methodology §6.3): ε²₀ = σ²₀ = b and GJR's ½b.

    b = ∑_{j<τ} w_j e_j², w_j ∝ decay^j normalized, τ = min(tau, T), in decimal units,
    over the fit's returns (the valid returns, concatenated) about their **sample
    mean**: arch 9.0.0 computes the backcast, in ``fit`` and in ``fix``, from the
    residuals at its mean model's starting value (``ConstantMean``'s least-squares
    mean), not at the fitted μ. Confirmed against the pin; a test holds norn's filter
    from this state equal to ``fix()``.
    """
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("the backcast needs a non-empty 1-D array of finite returns")
    eps = x - float(np.mean(x))
    tau = min(config.backcast_tau, eps.shape[0])
    w = config.backcast_decay ** np.arange(tau)
    w = w / sum(w)
    b = float(np.sum((np.absolute(eps[:tau]) ** 2.0) * w))
    return InitialState("arch_backcast", b, b, 0.5 * b)


def arima_garch_initial(params: GarchParams, residuals: FloatArray) -> InitialState:
    """arima-garch's initialisation (v1.4.0, ``GarchState::initialize``), for A4-13.

    h0 = ω / (1 − α − β) when 1 − α − β exceeds its margin 1e-10, else the sample
    variance of the residuals (n − 1 denominator, floored at 1e-10); ε²₋₁ = 0. It is
    the state ``ag filter`` starts from on a model file with no saved state. arima-garch
    has no GJR term, so a GJR parameter set is refused. Note that ``ag`` also floors
    every filtered variance at 1e-10, and norn's filter does not: at decimal daily
    variances (~1e-4) the floor does not bind.
    """
    if params.gamma != 0.0:
        raise ValueError("arima-garch has no GJR term: its initialisation is GARCH(1,1) only")
    denominator = 1.0 - params.alpha - params.beta
    if denominator > ARIMA_GARCH_STATIONARITY_MARGIN:
        h0 = params.omega / denominator
    else:
        eps = np.asarray(residuals, dtype=np.float64)
        if eps.size < 2:
            raise ValueError("arima-garch's sample-variance start needs two residuals")
        h0 = max(float(np.var(eps, ddof=1)), ARIMA_GARCH_MIN_VARIANCE)
    return InitialState("arima_garch", h0, 0.0, 0.0)


def advance(params: GarchParams, variance: float, x: float) -> float:
    """One session of the daily filter (methodology §6.4).

    ``variance`` is σ²_{s|s−1}, the state before session s; ``x`` is session s's excess
    log return, NaN when s has no valid one-session return. Returns σ²_{s+1|s}:
    ω + (α + γ·1{ε<0})ε² + βσ² with ε = x − μ, or ω + φσ² across a session without a
    return. The terms are added in arch's order.
    """
    if math.isnan(x):
        return params.omega + params.persistence * variance
    if math.isinf(x):
        raise InputError("a return passed to the GARCH filter is infinite", value=x)
    eps = x - params.mu
    e2 = eps * eps
    nxt = params.omega
    nxt += params.alpha * e2
    if params.gamma != 0.0:
        nxt += params.gamma * e2 * (1.0 if eps < 0.0 else 0.0)
    nxt += params.beta * variance
    return nxt


@dataclass(frozen=True)
class FilteredPath:
    """The filter over a run of sessions.

    ``variance[i]`` is σ²_{s_i|s_i−1}, the variance of session i's return given the
    close before it; ``next_variance`` is σ²_{n+1|n}, the state stored for the last
    session's origin (methodology §2.5, §6.4).
    """

    variance: FloatArray
    next_variance: float


def filter_variance(
    params: GarchParams, returns: FloatArray, initial: InitialState
) -> FilteredPath:
    """norn's recursion over ``returns`` (NaN where a session has no valid return)."""
    x = np.asarray(returns, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("the filter needs a non-empty 1-D array of returns")
    out = np.empty(x.shape[0], dtype=np.float64)
    v = params.omega
    v += params.alpha * initial.squared_residual
    if params.gamma != 0.0:
        v += params.gamma * initial.negative_squared_residual
    v += params.beta * initial.variance
    for i, xi in enumerate(x.tolist()):
        out[i] = v
        v = advance(params, v, xi)
    return FilteredPath(out, v)


# ---------------------------------------------------------------------------------------
# Hansen's skewed t: κ, the quantile and the expected shortfall (§6.5, §6.11)
# ---------------------------------------------------------------------------------------


def _skewt_constants(nu: float, zeta: float) -> tuple[float, float, float]:
    """c, A and b of Hansen's density as methodology §6.5 writes them."""
    if not (nu > 2.0 and -1.0 < zeta < 1.0):
        raise ValueError(f"Hansen's skew-t needs nu > 2 and |zeta| < 1: {nu!r}, {zeta!r}")
    c = math.exp(special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0)) / math.sqrt(
        math.pi * (nu - 2.0)
    )
    a = 4.0 * zeta * c * (nu - 2.0) / (nu - 1.0)
    b = math.sqrt(1.0 + 3.0 * zeta * zeta - a * a)
    return c, a, b


def skewt_density(z: float, nu: float, zeta: float) -> float:
    """f(z) of methodology §6.5: Hansen's skewed t, standardized to mean 0, variance 1."""
    c, a, b = _skewt_constants(nu, zeta)
    s = (1.0 - zeta) if z < -a / b else (1.0 + zeta)
    u = (b * z + a) / s
    return float(b * c * (1.0 + u * u / (nu - 2.0)) ** (-(nu + 1.0) / 2.0))


def skewt_quantile(p: float, nu: float, zeta: float) -> float:
    """The inverse distribution function of the density above, in closed form.

    Each side of −A/b is a scaled Student t: for z < −A/b, F(z) = (1 − ζ)·T_ν(y) with
    y = (bz + A)/(1 − ζ)·√(ν/(ν−2)), and above it F(z) = (1 − ζ)/2 + (1 + ζ)(T_ν(y′) −
    ½). Inverted piece by piece; tests hold it to the density's integral.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"a probability in (0, 1) is needed: {p!r}")
    _, a, b = _skewt_constants(nu, zeta)
    scale = math.sqrt((nu - 2.0) / nu)
    if p < (1.0 - zeta) / 2.0:
        y = (1.0 - zeta) * float(stats.t.ppf(p / (1.0 - zeta), nu))
    else:
        y = (1.0 + zeta) * float(stats.t.isf((1.0 - p) / (1.0 + zeta), nu))
    return (y * scale - a) / b


def standardized_quantiles(p: FloatArray, nu: FloatArray, zeta: FloatArray) -> FloatArray:
    """The quantiles at each of ``p`` (a column each) of many standardized laws (a row
    each): Hansen's skewed t of (``nu``, ``zeta``), Student's t at ζ = 0, and the Normal
    where ``nu`` is infinite. :func:`skewt_quantile`'s closed form, elementwise; the ES
    backtest's (§9.4)."""
    if np.any(~(nu > 2.0)) or np.any(np.abs(zeta) >= 1.0):
        raise ValueError("a standardized law needs nu > 2 and |zeta| < 1")
    if np.any(np.isinf(nu) & (zeta != 0.0)):
        raise ValueError("the Normal has no skew")
    if np.any(~((p > 0.0) & (p < 1.0))):
        raise ValueError("a probability in (0, 1) is needed")
    out = np.empty((nu.size, p.size))
    normal = np.isinf(nu)
    out[normal] = special.ndtri(p)
    n, z = nu[~normal][:, None], zeta[~normal][:, None]
    c = np.exp(special.gammaln((n + 1.0) / 2.0) - special.gammaln(n / 2.0)) / np.sqrt(
        math.pi * (n - 2.0)
    )
    a = 4.0 * z * c * (n - 2.0) / (n - 1.0)
    b = np.sqrt(1.0 + 3.0 * z * z - a * a)
    low = p < (1.0 - z) / 2.0
    y = np.where(
        low,
        (1.0 - z) * special.stdtrit(n, np.where(low, p / (1.0 - z), 0.5)),
        -(1.0 + z) * special.stdtrit(n, np.where(low, 0.5, (1.0 - p) / (1.0 + z))),
    )
    out[~normal] = (y * np.sqrt((n - 2.0) / n) - a) / b
    return out


def skewt_cdf(z: FloatArray, nu: float, zeta: float) -> FloatArray:
    """F(z) of the density above, elementwise: the closed form :func:`skewt_quantile`
    inverts. Used for the PIT of standardized residuals (methodology §10)."""
    _, a, b = _skewt_constants(nu, zeta)
    x = np.asarray(z, dtype=np.float64)
    root = math.sqrt(nu / (nu - 2.0))
    low = x < -a / b
    out = np.empty_like(x)
    out[low] = (1.0 - zeta) * stats.t.cdf((b * x[low] + a) / (1.0 - zeta) * root, nu)
    hi = ~low
    out[hi] = (1.0 - zeta) / 2.0 + (1.0 + zeta) * (
        stats.t.cdf((b * x[hi] + a) / (1.0 + zeta) * root, nu) - 0.5
    )
    result: FloatArray = out
    return result


def standardized_t_cdf(z: FloatArray, nu: float) -> FloatArray:
    """F(z) of the Student t standardized to unit variance: T_ν(z·√(ν/(ν − 2)))."""
    if not nu > 2.0:
        raise ValueError(f"the standardized t needs nu > 2: {nu!r}")
    out: FloatArray = stats.t.cdf(np.asarray(z, dtype=np.float64) * math.sqrt(nu / (nu - 2.0)), nu)
    return out


def _quad(fn: Any, lo: float, hi: float, tol: float, what: str) -> float:
    """Adaptive quadrature to an absolute tolerance, or an error: never a guess."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        try:
            value, abserr = integrate.quad(fn, lo, hi, epsabs=tol, epsrel=0.0, limit=200)
        except integrate.IntegrationWarning as exc:
            raise UnknownFitFailure(f"{what}: quadrature did not converge ({exc})") from exc
    if not (math.isfinite(value) and abserr <= tol):
        raise UnknownFitFailure(
            f"{what}: quadrature error {abserr!r} above the tolerance {tol!r}",
            value=value,
            abserr=abserr,
        )
    return float(value)


def skewt_kappa(nu: float, zeta: float, tol: float) -> float:
    """κ = E[z²·1{z<0}] of the fitted skew-t, by adaptive quadrature (§6.5).

    Over (−∞, −A/b) and (−A/b, 0) when the density's kink is below zero, else over
    (−∞, 0) on the left piece alone; each to ``tol`` absolute (``kappa_tol``).
    """
    _, a, b = _skewt_constants(nu, zeta)
    kink = -a / b

    def integrand(z: float) -> float:
        return z * z * skewt_density(z, nu, zeta)

    if kink < 0.0:
        return _quad(integrand, -math.inf, kink, tol / 2.0, "kappa") + _quad(
            integrand, kink, 0.0, tol / 2.0, "kappa"
        )
    return _quad(integrand, -math.inf, 0.0, tol, "kappa")


def skewt_expected_shortfall(a: float, nu: float, zeta: float, tol: float) -> float:
    """e_a = −(1/a)·∫ z f(z) dz over z ≤ q_a, by quadrature to ``tol`` (§6.11)."""
    q = skewt_quantile(a, nu, zeta)
    _, ca, cb = _skewt_constants(nu, zeta)
    kink = -ca / cb

    def integrand(z: float) -> float:
        return z * skewt_density(z, nu, zeta)

    # The absolute tolerance is on e_a, so the integral's is a·tol.
    if q <= kink:
        integral = _quad(integrand, -math.inf, q, a * tol, "expected shortfall")
    else:
        integral = _quad(integrand, -math.inf, kink, a * tol / 2.0, "expected shortfall")
        integral += _quad(integrand, kink, q, a * tol / 2.0, "expected shortfall")
    return -integral / a


# ---------------------------------------------------------------------------------------
# The standardized VaR and ES constants (§6.11; fafnir ADR 0038 §3)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TailConstants:
    """q_a, the a-quantile of the standardized innovation z, and e_a = −E[z | z ≤ q_a],
    for each tail probability a. Stored with each fit's parameters (fafnir ADR 0038
    §3) as ``z_q95``, ``z_q99``, ``z_es95``, ``z_es99``: q_a negative, e_a positive.
    """

    distribution: str  # "normal", "t" or "skewt"
    levels: tuple[float, ...]
    quantiles: tuple[float, ...]
    shortfalls: tuple[float, ...]

    def quantile(self, a: float) -> float:
        return self.quantiles[self.levels.index(a)]

    def shortfall(self, a: float) -> float:
        return self.shortfalls[self.levels.index(a)]

    def contract_columns(self) -> dict[str, float]:
        """The contract's names: ``z_q95`` is q at a = 0.05, ``z_es99`` e at a = 0.01."""
        names = {0.05: "95", 0.01: "99"}
        if set(self.levels) != set(names):
            raise ValueError(f"the contract stores a = 0.05 and 0.01 only: {self.levels!r}")
        out: dict[str, float] = {}
        for a in (0.05, 0.01):
            out[f"z_q{names[a]}"] = self.quantile(a)
        for a in (0.05, 0.01):
            out[f"z_es{names[a]}"] = self.shortfall(a)
        return out


def normal_tail_constants(levels: Sequence[float]) -> TailConstants:
    """q_a = Φ⁻¹(a), e_a = φ(Φ⁻¹(a))/a: EWMA's, and every fallback row's (§6.11)."""
    qs = tuple(float(stats.norm.ppf(a)) for a in levels)
    es = tuple(float(stats.norm.pdf(q)) / a for a, q in zip(levels, qs, strict=True))
    return TailConstants("normal", tuple(levels), qs, es)


def t_tail_constants(nu: float, levels: Sequence[float]) -> TailConstants:
    """Student t standardized to unit variance (McNeil, Frey and Embrechts 2015).

    With t_a = t_ν⁻¹(a) and density g_ν: q_a = √((ν−2)/ν)·t_a and
    e_a = √((ν−2)/ν)·[g_ν(t_a)/a]·(ν + t_a²)/(ν − 1).
    """
    if not nu > 2.0:
        raise ValueError(f"a unit-variance t needs nu > 2: {nu!r}")
    scale = math.sqrt((nu - 2.0) / nu)
    qs: list[float] = []
    es: list[float] = []
    for a in levels:
        ta = float(stats.t.ppf(a, nu))
        qs.append(scale * ta)
        es.append(scale * (float(stats.t.pdf(ta, nu)) / a) * (nu + ta * ta) / (nu - 1.0))
    return TailConstants("t", tuple(levels), tuple(qs), tuple(es))


def skewt_tail_constants(
    nu: float, zeta: float, levels: Sequence[float], tol: float
) -> TailConstants:
    """Hansen's skew-t: q_a from the inverse distribution function, e_a by quadrature."""
    qs = tuple(skewt_quantile(a, nu, zeta) for a in levels)
    es = tuple(skewt_expected_shortfall(a, nu, zeta, tol) for a in levels)
    return TailConstants("skewt", tuple(levels), qs, es)


# ---------------------------------------------------------------------------------------
# The fit (methodology §6.3, §6.7, §6.9; ADR 0005)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AcceptedFit:
    """A fit that passed every check of methodology §6.7, with what is stored for it.

    ``loglik`` is arch's log-likelihood in decimal units (LL₁₀₀ + T·ln 100, §6.3).
    ``state`` is σ²_{t+1|t} at ``training_end``: norn's filter from ``initial`` (arch's
    backcast) over the window's sessions, gaps advanced by their expectation (§6.4).
    """

    family: Family
    params: GarchParams
    tails: TailConstants
    loglik: float
    n_obs: int
    training_start: date
    training_end: date
    initial: InitialState
    state: float
    iterations: int

    def contract_params(self) -> dict[str, float | None]:
        """The named float64 parameters of the contract's ``security_param`` (fafnir ADR
        0038 §3), those this engine owns. ``long_run_var_shrunk`` (§6.10) is not one."""
        p = self.params
        named: dict[str, float | None] = {
            "mu": p.mu,
            "omega": p.omega,
            "alpha": p.alpha,
            "gamma": p.gamma,
            "beta": p.beta,
            "nu": p.nu,
            "skew_lambda": p.skew_lambda,
            "kappa": p.kappa,
            "unconditional_var": p.long_run_variance,
        }
        named.update(self.tails.contract_columns())
        return named


@dataclass(frozen=True)
class RejectedFit:
    """A fit that was not accepted, with its reason code (ADR 0005 decision 7).

    ``params`` and ``loglik`` are what the optimizer returned, for diagnostics, and are
    ``None`` when no fit was attempted (``short_history``). They are never served.
    """

    family: Family
    reason: FallbackReason
    detail: str
    n_obs: int
    training_start: date | None
    training_end: date
    params: GarchParams | None
    loglik: float | None
    converged: bool | None


FitResult = AcceptedFit | RejectedFit


def _window(
    returns: FloatArray, sessions: NDArray[np.datetime64], config: GarchConfig
) -> tuple[FloatArray, NDArray[np.datetime64]]:
    x = np.asarray(returns)
    s = np.asarray(sessions)
    if x.ndim != 1 or s.ndim != 1 or x.shape != s.shape or x.size == 0:
        raise InputError("returns and sessions must be non-empty 1-D arrays of one length")
    if x.dtype != np.float64:
        raise InputError(f"returns must be float64, not {x.dtype}")
    if s.dtype != np.dtype("datetime64[D]"):
        raise InputError(f"sessions must be datetime64[D], not {s.dtype}")
    if np.any(np.isinf(x)):
        raise InputError("a return is infinite: a missing return is NaN, never inf")
    if s.size > 1 and not np.all(s[1:] > s[:-1]):
        raise InputError("sessions must be strictly increasing")
    return x[-config.fit_window_max :], s[-config.fit_window_max :]


def _as_date(session: np.datetime64) -> date:
    value = session.astype("datetime64[D]").item()
    assert isinstance(value, date)
    return value


def _arch_model(family: Family, y: FloatArray) -> ConstantMean:
    if family is Family.GARCH_T:
        return ConstantMean(
            y, volatility=GARCH(p=1, o=0, q=1), distribution=StudentsT(), rescale=False
        )
    return ConstantMean(
        y, volatility=GARCH(p=1, o=1, q=1), distribution=SkewStudent(), rescale=False
    )


def _decimal_params(family: Family, raw: FloatArray, scale: float, kappa: float) -> GarchParams:
    """arch's parameters on y = scale·x converted to decimal units (§6.3): μ = μ_y/scale,
    ω = ω_y/scale², the rest scale-free."""
    values = [float(v) for v in raw]
    if family is Family.GARCH_T:
        mu, omega, alpha, beta, nu = values
        gamma, zeta = 0.0, None
    else:
        mu, omega, alpha, gamma, beta, nu, zeta = values
    return GarchParams(
        family=family,
        mu=mu / scale,
        omega=omega / (scale * scale),
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        nu=nu,
        skew_lambda=zeta,
        kappa=kappa,
    )


def _bound_violation(params: GarchParams, config: GarchConfig) -> str | None:
    """The configured bounds of §6.7, and arch's sign constraints (§6.3) beyond
    ``constraint_tol``: a value inside the tolerance is on the boundary (:func:`_project`)."""
    if params.nu <= config.nu_min_accept:
        return f"nu {params.nu!r} <= nu_min_accept {config.nu_min_accept!r}"
    if params.skew_lambda is not None and abs(params.skew_lambda) >= config.zeta_max_accept:
        return f"|zeta| {abs(params.skew_lambda)!r} >= zeta_max_accept {config.zeta_max_accept!r}"
    if params.omega <= config.omega_min:
        return f"omega {params.omega!r} <= omega_min {config.omega_min!r}"
    tol = -config.constraint_tol
    if params.alpha < tol or params.beta < tol or params.alpha + params.gamma < tol:
        return (
            f"outside arch's constraints alpha >= 0, beta >= 0, alpha + gamma >= 0 "
            f"by more than constraint_tol {config.constraint_tol!r}: "
            f"{params.alpha!r}, {params.beta!r}, {params.gamma!r}"
        )
    response = max(params.alpha, params.alpha + params.gamma)
    if response < config.alpha_min_accept:
        return (
            f"no ARCH response: max(alpha, alpha + gamma) {response!r} < alpha_min_accept "
            f"{config.alpha_min_accept!r}; beta is not identified"
        )
    return None


def _project(params: GarchParams) -> GarchParams:
    """``params`` with arch's sign constraints exact (§6.7, A4-18).

    SLSQP returns a solution on a constraint's boundary a rounding error either side of
    it; :func:`_bound_violation` has refused anything further out. On the boundary is
    where the fit is, so a value just outside is put on it: α and β at 0, and γ at −α
    where α + γ < 0. The filter then never sees a negative ARCH coefficient.
    """
    alpha = max(params.alpha, 0.0)
    beta = max(params.beta, 0.0)
    gamma = params.gamma if alpha + params.gamma >= 0.0 else -alpha
    if (alpha, beta, gamma) == (params.alpha, params.beta, params.gamma):
        return params
    return replace(params, alpha=alpha, beta=beta, gamma=gamma)


def _hessian_problem(result: Any) -> str | None:
    try:
        cov = np.asarray(result.param_cov, dtype=np.float64)
    except np.linalg.LinAlgError as exc:
        return f"not computable ({exc})"
    if not np.all(np.isfinite(cov)):
        return "non-finite"
    try:
        np.linalg.cholesky(0.5 * (cov + cov.T))
    except np.linalg.LinAlgError:
        return "not positive definite"
    return None


def _arch_fit(
    model: ConstantMean, start: FloatArray | None, ftol: float, config: GarchConfig
) -> Any:
    """One SLSQP fit by arch from ``start`` (arch's own starting values if None)."""
    with warnings.catch_warnings(record=True) as caught:
        # The convergence flag is read by the caller, never assumed (ADR 0002 decision 5).
        warnings.simplefilter("always")
        result = model.fit(
            update_freq=0,
            disp="off",
            show_warning=False,
            starting_values=start,
            cov_type=config.param_cov_type,
            options={
                "maxiter": config.fit_maxiter,
                "ftol": ftol,
                "eps": config.fit_grad_step,
            },
        )
    if start is not None and any(issubclass(w.category, StartingValueWarning) for w in caught):
        # arch would have started from its own values instead, silently: not a restart.
        raise UnknownFitFailure(f"arch refused the restart's starting values {start!r}")
    return result


def _feasible_start(result: Any) -> FloatArray:
    """The solution, as a start arch accepts: SLSQP returns a point on a boundary a
    rounding error either side of it, and arch refuses a start outside its constraints
    and bounds by any amount. Put back on them: the parameter bounds clipped, α, β and
    α + γ at least 0, and α + ½γ + β at most 1 (ADR 0002, A4-18 amendment)."""
    start = np.asarray(result.params, dtype=np.float64).copy()
    model = result.model
    bounds = [
        *model.bounds(),
        *model.volatility.bounds(result.resid),
        *model.distribution.bounds(result.std_resid),
    ]
    for i, (lo, hi) in enumerate(bounds):
        start[i] = min(max(start[i], lo), hi)
    vol = start[1:-1] if model.distribution.num_params == 1 else start[1:-2]
    # (omega, alpha, [gamma,] beta): arch's order
    if vol.size == 3:
        omega, alpha, beta = vol
        gamma = 0.0
    else:
        omega, alpha, gamma, beta = vol
    alpha = max(alpha, 0.0)
    beta = max(beta, 0.0)
    gamma = max(gamma, -alpha)
    excess = alpha + 0.5 * gamma + beta - 1.0
    if excess > 0.0:
        beta = max(beta - excess, 0.0)
    if vol.size == 3:
        start[1:4] = (omega, alpha, beta)
    else:
        start[1:5] = (omega, alpha, gamma, beta)
    return start


def fit(
    family: Family,
    returns: FloatArray,
    sessions: NDArray[np.datetime64],
    config: GarchConfig,
) -> FitResult:
    """Fit ``family`` at the origin ``sessions[-1]`` (methodology §6.3, §6.7, §6.9).

    ``returns`` holds a security's excess log returns (decimal, float64) on
    ``sessions`` (datetime64[D], strictly increasing), NaN where a session has no
    valid one-session return. The fit sees the most recent ``fit_window_max`` sessions
    and needs ``history_min_garch`` valid returns among them; it concatenates the valid
    returns across gaps (§6.3), and the state is filtered over the sessions, respecting
    them (§6.4). ``training_start`` is the first session with a valid return in the
    window; ``training_end`` is the window's last session, the refit origin.

    Checks, in this order; the first that fails names the reason: history
    (``short_history``); convergence (``not_converged``); finite likelihood and
    parameters (``non_finite``); bounds (``bound``): ν, ζ, ω, arch's sign constraints
    beyond ``constraint_tol`` (a fit within it is put on the boundary) and an ARCH
    response of at least ``alpha_min_accept``; κ finite (``non_finite``); stationarity
    under κ, φ < 1 − ``constraint_tol`` (``nonstationary``); arch's parameter covariance
    (``hessian``); the state finite (``non_finite``). Anything else raises.
    """
    x, s = _window(returns, sessions, config)
    valid = ~np.isnan(x)
    n_obs = int(valid.sum())
    training_end = _as_date(s[-1])
    if n_obs < config.history_min_garch:
        first = _as_date(s[np.argmax(valid)]) if n_obs else None
        return RejectedFit(
            family,
            FallbackReason.SHORT_HISTORY,
            f"{n_obs} valid returns in the window; {config.history_min_garch} needed",
            n_obs,
            first,
            training_end,
            None,
            None,
            None,
        )
    start = int(np.argmax(valid))
    x, s, valid = x[start:], s[start:], valid[start:]
    training_start = _as_date(s[0])
    xv = x[valid]

    def rejected(
        reason: FallbackReason,
        detail: str,
        params: GarchParams | None,
        loglik: float | None,
        converged: bool,
    ) -> RejectedFit:
        return RejectedFit(
            family,
            reason,
            detail,
            n_obs,
            training_start,
            training_end,
            params,
            loglik,
            converged,
        )

    scale = config.fit_scale
    model = _arch_model(family, scale * xv)
    try:
        result = _arch_fit(model, None, config.fit_ftol, config)
        if int(result.convergence_flag) == 0:
            # A4-18: refine from the solution at a tighter tolerance. At fit_ftol SLSQP can
            # stop on a flat ridge (ν large, φ near 1, a parameter at a bound) short of the
            # maximum; a tighter one alone can cycle on a constraint's boundary until the
            # iteration limit. The refined fit is kept if it converged no lower.
            refined = _arch_fit(model, _feasible_start(result), config.fit_refine_ftol, config)
            if int(refined.convergence_flag) == 0 and refined.loglikelihood >= result.loglikelihood:
                result = refined
    except Exception as exc:  # anything arch raises is a failure no code names
        raise UnknownFitFailure(f"arch raised fitting {family}: {exc!r}") from exc

    raw = np.asarray(result.params, dtype=np.float64)
    loglik = float(result.loglikelihood) + n_obs * math.log(scale)
    converged = int(result.convergence_flag) == 0
    provisional = _decimal_params(family, raw, scale, 0.5)

    if not converged:
        message = str(result.optimization_result.message)
        return rejected(
            FallbackReason.NOT_CONVERGED,
            f"optimizer status {int(result.convergence_flag)}: {message}",
            provisional,
            loglik,
            False,
        )
    if not (math.isfinite(loglik) and np.all(np.isfinite(raw))):
        return rejected(
            FallbackReason.NON_FINITE,
            "non-finite log-likelihood or parameter",
            provisional,
            loglik,
            True,
        )
    violation = _bound_violation(provisional, config)
    if violation is not None:
        return rejected(FallbackReason.BOUND, violation, provisional, loglik, True)

    if family is Family.GJR_SKEWT:
        assert provisional.skew_lambda is not None
        kappa = skewt_kappa(provisional.nu, provisional.skew_lambda, config.kappa_tol)
    else:
        kappa = 0.5  # a symmetric law; GARCH-t has gamma = 0
    fitted = _decimal_params(family, raw, scale, kappa)
    params = _project(fitted)
    if not math.isfinite(kappa):
        return rejected(FallbackReason.NON_FINITE, "non-finite kappa", params, loglik, True)
    phi = params.persistence
    if not phi < 1.0 - config.constraint_tol:
        return rejected(
            FallbackReason.NONSTATIONARY,
            f"persistence {phi!r} >= 1 - constraint_tol {config.constraint_tol!r}",
            params,
            loglik,
            True,
        )
    problem = _hessian_problem(result)
    if problem is not None:
        return rejected(
            FallbackReason.HESSIAN, f"parameter covariance {problem}", params, loglik, True
        )

    initial = arch_backcast(xv, config)
    _check_against_arch(fitted, xv, initial, result, scale)  # arch's own point, unprojected
    path = filter_variance(params, x, initial)
    if not (math.isfinite(path.next_variance) and path.next_variance > 0.0):
        return rejected(
            FallbackReason.NON_FINITE, f"state {path.next_variance!r}", params, loglik, True
        )

    if family is Family.GJR_SKEWT:
        assert params.skew_lambda is not None
        tails = skewt_tail_constants(
            params.nu, params.skew_lambda, config.var_levels, config.kappa_tol
        )
    else:
        tails = t_tail_constants(params.nu, config.var_levels)
    if not all(math.isfinite(v) for v in (*tails.quantiles, *tails.shortfalls)):
        raise UnknownFitFailure("non-finite VaR or ES constants from finite parameters")

    return AcceptedFit(
        family=family,
        params=params,
        tails=tails,
        loglik=loglik,
        n_obs=n_obs,
        training_start=training_start,
        training_end=training_end,
        initial=initial,
        state=path.next_variance,
        iterations=int(result.optimization_result.nit),
    )


def _check_against_arch(
    params: GarchParams, xv: FloatArray, initial: InitialState, result: Any, scale: float
) -> None:
    """norn's filter over the fit's (concatenated) returns must be arch's variances."""
    ours = filter_variance(params, xv, initial).variance
    theirs = np.asarray(result.conditional_volatility, dtype=np.float64) ** 2 / (scale * scale)
    worst = float(np.max(np.abs(ours / theirs - 1.0)))
    if not worst <= FILTER_AGREEMENT_RTOL:
        raise OutputInvariantError(
            "norn's filter does not reproduce arch's fitted variances: the fit is not of "
            "the model norn filters (arch's variance bounds bound?)",
            worst_relative_difference=worst,
        )


# ---------------------------------------------------------------------------------------
# The term structure, the cap and the blend (methodology §6.5, §6.6)
# ---------------------------------------------------------------------------------------


def _geometric_sum(r: float, n: int) -> float:
    """r + r² + … + rⁿ for 0 ≤ r ≤ 1, accurately near 1: r(1 − rⁿ)/(1 − r)."""
    if n <= 0:
        return 0.0
    if r == 1.0:
        return float(n)
    if r == 0.0:
        return 0.0
    return r * -math.expm1(n * math.log(r)) / (1.0 - r)


def _check_dynamics(variance_next: float, phi: float, omega: float) -> None:
    if not (math.isfinite(variance_next) and variance_next > 0.0):
        raise ValueError(f"the next-session variance must be positive: {variance_next!r}")
    if not (math.isfinite(phi) and 0.0 <= phi <= 1.0):
        raise ValueError(f"persistence must be in [0, 1]: {phi!r}")
    if phi == 1.0 and omega != 0.0:
        raise ValueError("persistence 1 is the EWMA state, with omega 0")
    if phi < 1.0 and not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f"omega must be positive: {omega!r}")


def session_variances(
    variance_next: float,
    phi: float,
    omega: float,
    max_horizon: int,
    long_run_var_shrunk: float,
    config: GarchConfig,
) -> FloatArray:
    """σ²_{t+k|t} for k = 1 … ``max_horizon``, capped and blended above
    ``blend_start_h`` (methodology §6.5–§6.6). Element k−1 is session t+k.

    ``phi`` and ``omega`` are a challenger's persistence α + β + γκ and intercept, or
    1 and 0 for a row carrying the EWMA state (§6.6, "Which rows"). Their sum is
    :func:`horizon_variance`, which is what is served; this per-session form is its
    check and the scoring path's.
    """
    one = np.array([variance_next]), np.array([phi]), np.array([omega])
    if max_horizon <= config.blend_start_h:
        return fitted_session_variances(*one, max_horizon).reshape(max_horizon)
    anchor = np.array([long_run_var_shrunk])
    return blended_session_variances(*one, max_horizon, anchor, config).reshape(max_horizon)


def blended_session_variances(
    variance_next: FloatArray,
    phi: FloatArray,
    omega: FloatArray,
    max_horizon: int,
    long_run_var_shrunk: FloatArray,
    config: GarchConfig,
) -> FloatArray:
    """:func:`session_variances` of many rows at once, a row each, for a ``max_horizon``
    above ``blend_start_h``: capped and blended toward each row's V̄ (§6.6)."""
    h0 = config.blend_start_h
    if max_horizon <= h0:
        raise ValueError(f"the blend starts above {h0} sessions, not at {max_horizon}")
    out = fitted_session_variances(variance_next, phi, omega, max_horizon)
    bar = long_run_var_shrunk
    bad = ~(np.isfinite(bar) & (bar > 0.0))
    if bad.any():
        i = int(np.argmax(bad))
        _capped(float(phi[i]), float(omega[i]), float(bar[i]), config)  # refuses it
    capped = phi > config.phi_cap
    phi_d = np.where(capped, config.phi_cap, phi)
    vl_d = np.where(capped, bar, omega / np.where(capped, 1.0, 1.0 - phi))
    k = np.arange(h0, max_horizon, dtype=np.float64)  # k − 1
    m = vl_d[:, None] + phi_d[:, None] ** k * (variance_next - vl_d)[:, None]
    w = 1.0 - config.blend_delta ** (k + 1.0 - h0)
    out[:, h0:] = (1.0 - w) * m + w * bar[:, None]
    return out


def fitted_session_variances(
    variance_next: FloatArray, phi: FloatArray, omega: FloatArray, max_horizon: int
) -> FloatArray:
    """The fitted σ²_{t+k|t}, k = 1 … ``max_horizon``, of many rows at once: a row each
    (§6.5, no cap or blend). A row carrying the EWMA state has φ 1 and ω 0."""
    bad = ~(np.isfinite(variance_next) & (variance_next > 0.0))
    bad |= ~(np.isfinite(phi) & (phi >= 0.0) & (phi <= 1.0))
    bad |= np.where(phi == 1.0, omega != 0.0, ~(np.isfinite(omega) & (omega > 0.0)))
    if bad.any():
        i = int(np.argmax(bad))
        _check_dynamics(float(variance_next[i]), float(phi[i]), float(omega[i]))
    mean_reverting = phi < 1.0
    vl = np.where(mean_reverting, omega / np.where(mean_reverting, 1.0 - phi, 1.0), 0.0)
    k = np.arange(max_horizon, dtype=np.float64)
    out: FloatArray = vl[:, None] + phi[:, None] ** k * (variance_next - vl)[:, None]
    return out


def _capped(
    phi: float, omega: float, long_run_var_shrunk: float, config: GarchConfig
) -> tuple[float, float, bool]:
    """φ_d, V_{L,d} and whether the cap binds (§6.6)."""
    if not (math.isfinite(long_run_var_shrunk) and long_run_var_shrunk > 0.0):
        raise ValueError(f"the shrunk long-run variance must be positive: {long_run_var_shrunk!r}")
    if phi > config.phi_cap:
        return config.phi_cap, long_run_var_shrunk, True
    return phi, omega / (1.0 - phi), False


def persistence_capped(phi: float, config: GarchConfig) -> bool:
    """The row flag ``persistence_capped``: φ above ``phi_cap`` (§6.6, §6.7)."""
    return phi > config.phi_cap


def fitted_horizon_variance(variance_next: float, phi: float, omega: float, h: int) -> float:
    """The fitted model's own V_t(h), with no cap or blend, at any h (§6.5).

    h·V_L + (σ²_{t+1|t} − V_L)(1 − φ^h)/(1 − φ), or h·σ²_{t+1|t} at φ = 1. It is what
    is served up to ``blend_start_h`` (:func:`horizon_variance`); beyond, it is the
    model's term structure for synthetic recovery and for layer 1 of the arima-garch
    cross-check (horizons 1–252 at fixed parameters, ADR 0002), never a served value.
    """
    _check_dynamics(variance_next, phi, omega)
    if h < 1:
        raise ValueError(f"a horizon is at least one session: {h!r}")
    if phi == 1.0:
        return h * variance_next
    vl = omega / (1.0 - phi)
    # (1 − φ^h)/(1 − φ) = 1 + φ + … + φ^(h−1)
    return h * vl + (variance_next - vl) * (1.0 + _geometric_sum(phi, h - 1))


def horizon_variance(
    variance_next: float,
    phi: float,
    omega: float,
    h: int,
    long_run_var_shrunk: float | None,
    config: GarchConfig,
) -> float:
    """V_t(h) = ∑_{k=1}^{h} σ²_{t+k|t}, in the closed forms of methodology §6.5–§6.6.

    Up to ``blend_start_h``: h·V_L + (σ²_{t+1|t} − V_L)(1 − φ^h)/(1 − φ), or h·σ²_{t+1|t}
    at φ = 1. Above it, with j = h − 63:
    V_t(63) + j·V̄ + (V_{L,d} − V̄)·δ(1 − δ^j)/(1 − δ)
            + (σ²_{t+1|t} − V_{L,d})·δφ_d^63(1 − (δφ_d)^j)/(1 − δφ_d).
    ``long_run_var_shrunk`` (V̄, §6.10) is needed only above ``blend_start_h``.
    """
    h0 = config.blend_start_h
    base = fitted_horizon_variance(variance_next, phi, omega, min(h, h0))
    if h <= h0:
        return base
    if long_run_var_shrunk is None:
        raise ValueError(f"a horizon above {h0} sessions needs the shrunk long-run variance")
    phi_d, vl_d, _ = _capped(phi, omega, long_run_var_shrunk, config)
    j = h - h0
    delta = config.blend_delta
    return (
        base
        + j * long_run_var_shrunk
        + (vl_d - long_run_var_shrunk) * _geometric_sum(delta, j)
        + (variance_next - vl_d) * phi_d ** (h0 - 1) * _geometric_sum(delta * phi_d, j)
    )


# ---------------------------------------------------------------------------------------
# VaR and ES (methodology §6.11)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class VarEs:
    """VaR and ES at tail probability ``level`` over ``horizon`` sessions: losses,
    positive, in log-return units, about the risk-free log return (zero excess).

    One session is the fitted distribution. Above one session it is an approximation,
    the one-session constants scaled by √V_t(h): ``approximation`` is True and
    ``limitation`` names it (``var_10d_approximation``, methodology §6.11, §14).
    """

    level: float
    horizon: int
    var: float
    es: float
    approximation: bool
    limitation: str | None


def var_es(
    tails: TailConstants,
    variance_next: float,
    phi: float,
    omega: float,
    rf_log_return: Mapping[int, float],
    config: GarchConfig,
) -> tuple[VarEs, ...]:
    """VaR_a(h) = −(F_t(h) + q_a·√V_t(h)) and ES_a(h) = e_a·√V_t(h) − F_t(h), for each
    configured level and horizon (§6.11). ``rf_log_return[h]`` is F_t(h), the
    risk-free log return over the horizon (§7.4); a missing one is refused.
    """
    out: list[VarEs] = []
    for h in config.var_horizons:
        if h > config.blend_start_h:
            raise ValueError(f"VaR and ES are defined to {config.blend_start_h} sessions")
        if h not in rf_log_return or not math.isfinite(rf_log_return[h]):
            raise ValueError(f"no risk-free log return for {h} sessions")
        f = rf_log_return[h]
        sd = math.sqrt(horizon_variance(variance_next, phi, omega, h, None, config))
        approx = h > 1
        for a in config.var_levels:
            out.append(
                VarEs(
                    level=a,
                    horizon=h,
                    var=-(f + tails.quantile(a) * sd),
                    es=tails.shortfall(a) * sd - f,
                    approximation=approx,
                    limitation=VAR_MULTI_SESSION_LIMITATION if approx else None,
                )
            )
    return tuple(out)
