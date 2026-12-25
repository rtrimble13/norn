"""Generic forecast evaluation statistics (ADR 0007, after fu ADR 0008; methodology §9).

Arrays in, statistics out. This module imports nothing else from norn, so it can be
lifted out as its own package when a second consumer exists; a test holds it to that.
It knows nothing of securities, series, origins or horizons: the model layer
(:mod:`norn.evaluation.model`) decides what is compared, over which origins, and with
how many lags.

=========================  ===========================================================
Losses                     :func:`qlike`, :func:`qlike_comparison`, :func:`mse`
                           (methodology §9.3)
Variance forecasts         :func:`mincer_zarnowitz`, levels or logs, HAC Wald test of
                           c₀ = 0, c₁ = 1 (§9.3)
Comparison                 :func:`diebold_mariano` on loss differences, Newey–West with
                           the Harvey–Leybourne–Newbold correction and t_{T−1} (§9.3)
VaR and ES                 :func:`kupiec`, :func:`christoffersen` (and from counts,
                           :func:`christoffersen_counts`), :func:`es_z2` and
                           :func:`es_z2_pvalue` (Acerbi–Székely Z2) (§9.4)
Returns                    :func:`oos_r2`, :func:`clark_west` (§9.5)
Model fit                  :func:`ljung_box`, :func:`arch_lm`, :func:`engle_ng`,
                           :func:`ks_uniform` (§10)
Standard errors            :func:`newey_west`, :func:`hac_covariance`,
                           :func:`newey_west_lag` (§9.3)
=========================  ===========================================================

**Lags have no default.** Every function that takes a HAC lag count takes it as a
required keyword, ``lags``: overlapping h-session targets make errors serially
correlated, and a forgotten lag would overstate significance silently (ADR 0007
decision 1). :func:`newey_west_lag` is the methodology's rule ℓ = max(ℓ_min,
⌊4(T/100)^{2/9}⌋), and its floor ℓ_min is required too.

**Conventions.** The Bartlett kernel, weights 1 − j/(ℓ + 1); autocovariances divided by
T, not T − j; no small-sample degrees-of-freedom correction in the HAC covariance of a
regression. ``0 · ln 0`` is taken as 0 in the likelihood ratios. VaR and ES are
positive numbers (losses), and a hit is a return below −VaR.

**Refusals.** Inputs that are not one-dimensional, finite and of equal length, a domain
violation (a non-positive variance where a logarithm is taken), a sample too short for
the lag count, and a degenerate statistic (a zero long-run variance, a singular design)
raise :class:`ValueError` with the reason. Nothing returns NaN or a placeholder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

FloatArray = NDArray[np.float64]

# --------------------------------------------------------------------------- inputs


def _vector(name: str, values: ArrayLike) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} holds a value that is not finite")
    return arr


def _vectors(**named: ArrayLike) -> list[FloatArray]:
    arrays = [_vector(name, values) for name, values in named.items()]
    sizes = {name: arr.size for name, arr in zip(named, arrays, strict=True)}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"inputs differ in length: {sizes}")
    return arrays


def _hits(values: ArrayLike) -> NDArray[np.int64]:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"hits must be a non-empty one-dimensional array, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        return arr.astype(np.int64)
    as_float = np.asarray(arr, dtype=np.float64)
    if not np.all((as_float == 0.0) | (as_float == 1.0)):
        raise ValueError("hits must be 0 or 1")
    return as_float.astype(np.int64)


def _tail(alpha: float) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    return float(alpha)


def _lags(lags: int, n: int) -> int:
    if isinstance(lags, bool) or not isinstance(lags, int | np.integer):
        raise ValueError(f"lags must be an integer, got {lags!r}")
    if lags < 0:
        raise ValueError(f"lags must be zero or more, got {lags}")
    if lags >= n:
        raise ValueError(f"{lags} lags need more than {lags} observations, got {n}")
    return int(lags)


def _xlogy(x: float, y: float) -> float:
    """x · ln y with 0 · ln 0 = 0."""
    if x == 0.0:
        return 0.0
    return x * math.log(y)


# --------------------------------------------------------------------------- losses


def qlike(realized: ArrayLike, forecast: ArrayLike) -> FloatArray:
    """QLIKE, L_Q = RV/σ̂² − ln(RV/σ̂²) − 1, per observation (Patton 2011; §9.3).

    Zero at a perfect forecast. Exists only where RV > 0: a zero realized variance is
    refused here, and comparisons use :func:`qlike_comparison`, which exists there.
    """
    rv, f = _vectors(realized=realized, forecast=forecast)
    if np.any(f <= 0.0):
        raise ValueError("forecast variance must be positive")
    if np.any(rv <= 0.0):
        raise ValueError("QLIKE needs a positive realized variance; use qlike_comparison")
    ratio = rv / f
    out: FloatArray = ratio - np.log(ratio) - 1.0
    return out


def qlike_comparison(realized: ArrayLike, forecast: ArrayLike) -> FloatArray:
    """L_Q′ = ln σ̂² + RV/σ̂², per observation (§9.3).

    Differs from :func:`qlike` by ln RV + 1, a term common to every model scored on the
    same target, so loss differences are the same; it exists at RV = 0.
    """
    rv, f = _vectors(realized=realized, forecast=forecast)
    if np.any(f <= 0.0):
        raise ValueError("forecast variance must be positive")
    if np.any(rv < 0.0):
        raise ValueError("realized variance must not be negative")
    out: FloatArray = np.log(f) + rv / f
    return out


def mse(realized: ArrayLike, forecast: ArrayLike) -> FloatArray:
    """Squared error (RV − σ̂²)², per observation (§9.3)."""
    rv, f = _vectors(realized=realized, forecast=forecast)
    out: FloatArray = (rv - f) ** 2
    return out


# --------------------------------------------------------------------------- HAC


def newey_west_lag(n: int, *, lag_floor: int) -> int:
    """ℓ = max(ℓ_min, ⌊4(T/100)^{2/9}⌋) (Newey and West 1994; §9.3).

    ``lag_floor`` is ℓ_min, the number of origin steps over which target windows
    overlap; the caller decides it and records it.
    """
    if n < 1:
        raise ValueError(f"the sample must hold at least one observation, got {n}")
    if lag_floor < 0:
        raise ValueError(f"lag_floor must be zero or more, got {lag_floor}")
    return max(int(lag_floor), math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def _bartlett(lags: int) -> FloatArray:
    j = np.arange(lags + 1, dtype=np.float64)
    weights: FloatArray = 1.0 - j / (lags + 1.0)
    return weights


def newey_west(values: ArrayLike, *, lags: int) -> float:
    """The Newey–West long-run variance of a series about its mean (§9.3).

    Ω̂ = γ̂₀ + 2 ∑_{j=1}^{ℓ} (1 − j/(ℓ + 1)) γ̂_j, γ̂_j = (1/T) ∑_{t>j} u_t u_{t−j},
    u = x − x̄. The variance of the mean is Ω̂/T. ``lags`` (ℓ) has no default.
    """
    x = _vector("values", values)
    lags = _lags(lags, x.size)
    u = x - x.mean()
    n = u.size
    w = _bartlett(lags)
    omega = float(u @ u) / n
    for j in range(1, lags + 1):
        omega += 2.0 * w[j] * float(u[j:] @ u[:-j]) / n
    return omega


def hansen_hodrick(values: ArrayLike, *, lags: int) -> float:
    """Hansen and Hodrick's (1980) long-run variance of a series about its mean (§9.6).

    Ω̂ = γ̂₀ + 2 ∑_{j=1}^{ℓ} γ̂_j: :func:`newey_west`'s without its weights, exact for a
    moving average of order ℓ, which the errors of windows overlapping by ℓ steps are.
    Unlike Newey and West's it can be negative; the caller then has no standard error.
    """
    x = _vector("values", values)
    lags = _lags(lags, x.size)
    u = x - x.mean()
    omega = float(u @ u)
    for j in range(1, lags + 1):
        omega += 2.0 * float(u[j:] @ u[:-j])
    return omega / u.size


def hac_covariance(design: ArrayLike, residuals: ArrayLike, *, lags: int) -> FloatArray:
    """The Newey–West covariance of OLS coefficients (§9.3).

    V = (X′X)⁻¹ S (X′X)⁻¹, S = Γ₀ + ∑_{j=1}^{ℓ} (1 − j/(ℓ + 1)) (Γ_j + Γ_j′),
    Γ_j = ∑_{t>j} (x_t e_t)(x_{t−j} e_{t−j})′. No degrees-of-freedom correction.
    """
    x = np.asarray(design, dtype=np.float64)
    e = _vector("residuals", residuals)
    if x.ndim != 2 or x.shape[0] != e.size:
        raise ValueError(f"design must be {e.size} rows by k columns, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("design holds a value that is not finite")
    lags = _lags(lags, e.size)
    xtx = x.T @ x
    if np.linalg.matrix_rank(xtx) < x.shape[1]:
        raise ValueError("the design is singular")
    xtx_inv = np.linalg.inv(xtx)
    g = x * e[:, None]
    w = _bartlett(lags)
    s = g.T @ g
    for j in range(1, lags + 1):
        gamma = g[j:].T @ g[:-j]
        s += w[j] * (gamma + gamma.T)
    out: FloatArray = xtx_inv @ s @ xtx_inv
    return out


# --------------------------------------------------------------------------- variance forecasts


@dataclass(frozen=True, slots=True)
class MincerZarnowitz:
    """RV = c₀ + c₁ σ̂² + e, with HAC errors and the joint test of (c₀, c₁) = (0, 1)."""

    form: str
    n: int
    lags: int
    intercept: float
    slope: float
    intercept_se: float
    slope_se: float
    r_squared: float
    wald: float
    p_value: float


def mincer_zarnowitz(
    realized: ArrayLike, forecast: ArrayLike, *, form: str, lags: int
) -> MincerZarnowitz:
    """The Mincer–Zarnowitz (1969) regression (§9.3), ``form`` ``levels`` or ``logs``.

    OLS of RV on [1, σ̂²] (or of ln RV on [1, ln σ̂²]); the Wald statistic of c₀ = 0,
    c₁ = 1 with the Newey–West covariance at ``lags``, against χ²(2).
    """
    rv, f = _vectors(realized=realized, forecast=forecast)
    if form == "logs":
        if np.any(rv <= 0.0) or np.any(f <= 0.0):
            raise ValueError("the regression in logs needs positive variances")
        y, z = np.log(rv), np.log(f)
    elif form == "levels":
        y, z = rv, f
    else:
        raise ValueError(f"form must be 'levels' or 'logs', got {form!r}")
    if y.size < 3:
        raise ValueError(f"the regression needs at least 3 observations, got {y.size}")
    design = np.column_stack([np.ones_like(z), z])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    cov = hac_covariance(design, resid, lags=lags)
    sst = float(((y - y.mean()) ** 2).sum())
    if sst == 0.0:
        raise ValueError("the realized values do not vary")
    r2 = 1.0 - float(resid @ resid) / sst
    diff = beta - np.array([0.0, 1.0])
    try:
        wald = float(diff @ np.linalg.solve(cov, diff))
    except np.linalg.LinAlgError as exc:
        raise ValueError("the HAC covariance is singular") from exc
    return MincerZarnowitz(
        form=form,
        n=int(y.size),
        lags=lags,
        intercept=float(beta[0]),
        slope=float(beta[1]),
        intercept_se=math.sqrt(cov[0, 0]),
        slope_se=math.sqrt(cov[1, 1]),
        r_squared=r2,
        wald=wald,
        p_value=float(stats.chi2.sf(wald, 2)),
    )


# --------------------------------------------------------------------------- comparison


@dataclass(frozen=True, slots=True)
class DieboldMariano:
    """The DM statistic on d = L(A) − L(B); negative when A's loss is lower."""

    n: int
    lags: int
    horizon: int
    mean: float
    long_run_variance: float
    statistic: float
    p_two_sided: float
    p_less: float


def diebold_mariano(differences: ArrayLike, *, lags: int, horizon: int) -> DieboldMariano:
    """The Diebold–Mariano (1995) test with the HLN (1997) correction (§9.3).

    ``differences`` is one loss difference per origin, d_t = L(A) − L(B) (for securities,
    the cross-sectional mean over those both models scored). DM = d̄/√(Ω̂/T), Ω̂ the
    Newey–West long-run variance at ``lags``; the HLN factor
    √((T + 1 − 2h + h(h − 1)/T)/T) with ``horizon`` h the number of origin steps a
    target spans; t_{T−1} critical values. ``p_less`` is the one-sided p-value of A's
    loss being lower.
    """
    d = _vector("differences", differences)
    n = d.size
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    if n < 2:
        raise ValueError(f"the test needs at least 2 origins, got {n}")
    omega = newey_west(d, lags=lags)
    if omega <= 0.0:
        raise ValueError("the loss differences have zero long-run variance")
    hln_sq = (n + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / n) / n
    if hln_sq <= 0.0:
        raise ValueError(f"{n} origins are too few for the HLN correction at horizon {horizon}")
    dm = float(d.mean()) / math.sqrt(omega / n) * math.sqrt(hln_sq)
    return DieboldMariano(
        n=n,
        lags=lags,
        horizon=horizon,
        mean=float(d.mean()),
        long_run_variance=omega,
        statistic=dm,
        p_two_sided=float(2.0 * stats.t.sf(abs(dm), n - 1)),
        p_less=float(stats.t.cdf(dm, n - 1)),
    )


# --------------------------------------------------------------------------- VaR and ES


@dataclass(frozen=True, slots=True)
class Kupiec:
    """Kupiec's (1995) proportion-of-failures test."""

    n: int
    hits: int
    alpha: float
    statistic: float
    p_value: float


def _lr_pof(n: int, hits: int, alpha: float) -> float:
    rate = hits / n
    restricted = _xlogy(n - hits, 1.0 - alpha) + _xlogy(hits, alpha)
    unrestricted = _xlogy(n - hits, 1.0 - rate) + _xlogy(hits, rate)
    return max(0.0, -2.0 * restricted + 2.0 * unrestricted)


def kupiec(hits: ArrayLike, *, alpha: float) -> Kupiec:
    """LR_POF = −2 ln[(1−a)^{T−N} a^N] + 2 ln[(1−N/T)^{T−N} (N/T)^N] ~ χ²(1) (§9.4)."""
    i = _hits(hits)
    a = _tail(alpha)
    n, k = int(i.size), int(i.sum())
    lr = _lr_pof(n, k, a)
    return Kupiec(n=n, hits=k, alpha=a, statistic=lr, p_value=float(stats.chi2.sf(lr, 1)))


@dataclass(frozen=True, slots=True)
class Christoffersen:
    """Christoffersen's (1998) independence and conditional-coverage tests."""

    n: int
    hits: int
    alpha: float
    n00: int
    n01: int
    n10: int
    n11: int
    independence: float
    independence_p: float
    conditional_coverage: float
    conditional_coverage_p: float


def christoffersen(hits: ArrayLike, *, alpha: float) -> Christoffersen:
    """LR_ind from the hit transition counts, χ²(1); LR_cc = LR_POF + LR_ind, χ²(2) (§9.4).

    n_ij counts days in state i followed by a day in state j over the T − 1 pairs;
    π₀₁ = n₀₁/(n₀₀ + n₀₁), π₁₁ = n₁₁/(n₁₀ + n₁₁), π = (n₀₁ + n₁₁)/(T − 1). LR_POF is
    Kupiec's on all T days, as in Christoffersen (1998).
    """
    i = _hits(hits)
    if i.size < 2:
        raise ValueError("the independence test needs at least 2 observations")
    prev, curr = i[:-1], i[1:]
    return christoffersen_counts(
        int(((prev == 0) & (curr == 0)).sum()),
        int(((prev == 0) & (curr == 1)).sum()),
        int(((prev == 1) & (curr == 0)).sum()),
        int(((prev == 1) & (curr == 1)).sum()),
        n=int(i.size),
        hits=int(i.sum()),
        alpha=alpha,
    )


def christoffersen_counts(
    n00: int, n01: int, n10: int, n11: int, *, n: int, hits: int, alpha: float
) -> Christoffersen:
    """:func:`christoffersen` from transition counts and the hit total.

    For several hit sequences pooled (one per security), the caller sums each
    sequence's transitions and hits: the counts of a first-order Markov chain common to
    them, with no transition across sequences.
    """
    a = _tail(alpha)
    counts = (n00, n01, n10, n11)
    if any(c < 0 for c in counts) or not 0 <= hits <= n:
        raise ValueError(f"counts must be non-negative and hits in [0, n]: {counts}, {hits}, {n}")
    pairs = sum(counts)
    if pairs < 1:
        raise ValueError("the independence test needs at least one transition")
    pi = (n01 + n11) / pairs
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    restricted = _xlogy(n00 + n10, 1.0 - pi) + _xlogy(n01 + n11, pi)
    unrestricted = (
        _xlogy(n00, 1.0 - pi01) + _xlogy(n01, pi01) + _xlogy(n10, 1.0 - pi11) + _xlogy(n11, pi11)
    )
    lr_ind = max(0.0, -2.0 * restricted + 2.0 * unrestricted)
    lr_cc = _lr_pof(n, hits, a) + lr_ind
    return Christoffersen(
        n=n,
        hits=hits,
        alpha=a,
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,
        independence=lr_ind,
        independence_p=float(stats.chi2.sf(lr_ind, 1)),
        conditional_coverage=lr_cc,
        conditional_coverage_p=float(stats.chi2.sf(lr_cc, 2)),
    )


def _z2(x: FloatArray, var: FloatArray, es: FloatArray, alpha: float) -> FloatArray:
    """Z2 along the last axis: ∑ X I/(T a ES) + 1."""
    hit = x < -var
    out: FloatArray = (np.where(hit, x, 0.0) / es).sum(axis=-1) / (x.shape[-1] * alpha) + 1.0
    return out


def es_z2(returns: ArrayLike, var: ArrayLike, es: ArrayLike, *, alpha: float) -> float:
    """The Acerbi–Székely (2014) Z2: ∑_t X_t I_t/(T a ES_t) + 1 (§9.4).

    Zero under the null; negative when ES understates the tail. ``var`` and ``es`` are
    positive losses at tail probability ``alpha``; I_t = 1{X_t < −VaR_t}.
    """
    x, v, e = _vectors(returns=returns, var=var, es=es)
    a = _tail(alpha)
    if np.any(v <= 0.0) or np.any(e <= 0.0):
        raise ValueError("VaR and ES must be positive losses")
    if np.any(e < v):
        raise ValueError("ES must be at least VaR")
    return float(_z2(x, v, e, a))


def es_z2_pvalue(
    observed: float, simulated: ArrayLike, var: ArrayLike, es: ArrayLike, *, alpha: float
) -> float:
    """The left-tail p-value of an observed Z2, P(Z2 ≤ observed) under the forecasts (§9.4).

    ``simulated`` is draws × T returns drawn under each origin's forecast distribution
    by the caller, with its seed recorded; the p-value is the share of the draws' Z2 at
    or below ``observed``.
    """
    v, e = _vectors(var=var, es=es)
    a = _tail(alpha)
    sims = np.asarray(simulated, dtype=np.float64)
    if sims.ndim != 2 or sims.shape[1] != v.size:
        raise ValueError(f"simulated must be draws by {v.size}, got shape {sims.shape}")
    if sims.shape[0] < 1 or not np.all(np.isfinite(sims)):
        raise ValueError("simulated must hold at least one finite draw")
    if not math.isfinite(observed):
        raise ValueError("observed must be finite")
    z = _z2(sims, v, e, a)
    return float((z <= observed).mean())


# --------------------------------------------------------------------------- returns


def oos_r2(realized: ArrayLike, forecast: ArrayLike, baseline: ArrayLike) -> float:
    """R²_OS = 1 − ∑(y − M̂)²/∑(y − M̂_base)² (Campbell and Thompson 2008; §9.5)."""
    y, m, b = _vectors(realized=realized, forecast=forecast, baseline=baseline)
    denom = float(((y - b) ** 2).sum())
    if denom == 0.0:
        raise ValueError("the baseline has zero squared error")
    return 1.0 - float(((y - m) ** 2).sum()) / denom


@dataclass(frozen=True, slots=True)
class ClarkWest:
    """The Clark–West (2007) adjusted-MSPE test of a model against a nested baseline."""

    n: int
    lags: int
    mean: float
    statistic: float
    p_value: float


def clark_west(
    realized: ArrayLike, forecast: ArrayLike, baseline: ArrayLike, *, lags: int
) -> ClarkWest:
    """f = (y − M̂_base)² − [(y − M̂)² − (M̂_base − M̂)²]; one-sided HAC t-test of mean f > 0.

    The statistic f̄/√(Ω̂/T) with Ω̂ the Newey–West long-run variance at ``lags``, against
    the standard normal, as Clark and West (2007) (§9.5).
    """
    y, m, b = _vectors(realized=realized, forecast=forecast, baseline=baseline)
    return clark_west_adjusted((y - b) ** 2 - ((y - m) ** 2 - (b - m) ** 2), lags=lags)


def clark_west_adjusted(adjusted: ArrayLike, *, lags: int) -> ClarkWest:
    """:func:`clark_west` from f itself, one value an origin: for a cross-section, the
    mean of its securities' f there."""
    f = _vector("adjusted", adjusted)
    if f.size < 2:
        raise ValueError(f"the test needs at least 2 origins, got {f.size}")
    omega = newey_west(f, lags=lags)
    if omega <= 0.0:
        raise ValueError("the adjusted differences have zero long-run variance")
    t = float(f.mean()) / math.sqrt(omega / f.size)
    return ClarkWest(
        n=int(f.size), lags=lags, mean=float(f.mean()), statistic=t, p_value=float(stats.norm.sf(t))
    )


# --------------------------------------------------------------------------- model fit


@dataclass(frozen=True, slots=True)
class LjungBox:
    """Q = T(T + 2) ∑_{j≤L} ρ̂_j²/(T − j) against χ²(L) (Ljung and Box 1978; §10)."""

    n: int
    lags: int
    statistic: float
    p_value: float


def ljung_box(values: ArrayLike, *, lags: int) -> LjungBox:
    """The Ljung–Box test of no autocorrelation up to ``lags`` (§10).

    ρ̂_j = ∑_{t>j} u_t u_{t−j} / ∑ u_t², u = x − x̄. No correction of the degrees of
    freedom for estimated parameters (stated in §10). ``lags`` has no default.
    """
    x = _vector("values", values)
    lags = _lags(lags, x.size)
    if lags < 1:
        raise ValueError("the Ljung-Box test needs at least one lag")
    u = x - x.mean()
    denom = float(u @ u)
    if denom == 0.0:
        raise ValueError("the series does not vary")
    n = u.size
    q = 0.0
    for j in range(1, lags + 1):
        rho = float(u[j:] @ u[:-j]) / denom
        q += rho * rho / (n - j)
    q *= n * (n + 2.0)
    return LjungBox(n=n, lags=lags, statistic=q, p_value=float(stats.chi2.sf(q, lags)))


@dataclass(frozen=True, slots=True)
class ArchLM:
    """Engle's (1982) ARCH-LM: T·R² of z² on its ``lags`` lags, against χ²(lags)."""

    n: int
    lags: int
    statistic: float
    p_value: float


def arch_lm(values: ArrayLike, *, lags: int) -> ArchLM:
    """The ARCH-LM test on ``values`` (standardized residuals z): OLS of z²_t on a
    constant and z²_{t−1} … z²_{t−L}; T is the regression's observations (§10)."""
    z = _vector("values", values)
    if lags < 1:
        raise ValueError("the ARCH-LM test needs at least one lag")
    if z.size <= 2 * lags + 1:
        raise ValueError(f"{lags} lags need more than {2 * lags + 1} observations, got {z.size}")
    sq = z * z
    y = sq[lags:]
    design = np.column_stack([np.ones(y.size)] + [sq[lags - j : -j] for j in range(1, lags + 1)])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    sst = float(((y - y.mean()) ** 2).sum())
    if sst == 0.0:
        raise ValueError("the squared residuals do not vary")
    r2 = 1.0 - float(resid @ resid) / sst
    lm = y.size * r2
    return ArchLM(n=int(y.size), lags=lags, statistic=lm, p_value=float(stats.chi2.sf(lm, lags)))


@dataclass(frozen=True, slots=True)
class EngleNg:
    """Engle and Ng's (1993) sign and size bias tests on standardized residuals."""

    n: int
    sign_t: float
    negative_size_t: float
    positive_size_t: float
    joint: float
    joint_p: float


def engle_ng(values: ArrayLike) -> EngleNg:
    """OLS of z²_t on a constant, S⁻ = 1{z_{t−1} < 0}, S⁻z_{t−1} and S⁺z_{t−1} (S⁺ = 1 − S⁻)
    (§10): the three t-statistics with OLS standard errors, and the joint test T·R²
    against χ²(3)."""
    z = _vector("values", values)
    if z.size < 8:
        raise ValueError(f"the sign-bias test needs at least 8 observations, got {z.size}")
    y = z[1:] ** 2
    prev = z[:-1]
    neg = (prev < 0.0).astype(np.float64)
    design = np.column_stack([np.ones(y.size), neg, neg * prev, (1.0 - neg) * prev])
    xtx = design.T @ design
    if np.linalg.matrix_rank(xtx) < 4:
        raise ValueError("the sign-bias design is singular")
    beta = np.linalg.solve(xtx, design.T @ y)
    resid = y - design @ beta
    dof = y.size - 4
    s2 = float(resid @ resid) / dof
    se = np.sqrt(np.diag(np.linalg.inv(xtx)) * s2)
    t = beta / se
    sst = float(((y - y.mean()) ** 2).sum())
    if sst == 0.0:
        raise ValueError("the squared residuals do not vary")
    r2 = 1.0 - float(resid @ resid) / sst
    joint = y.size * r2
    return EngleNg(
        n=int(y.size),
        sign_t=float(t[1]),
        negative_size_t=float(t[2]),
        positive_size_t=float(t[3]),
        joint=joint,
        joint_p=float(stats.chi2.sf(joint, 3)),
    )


@dataclass(frozen=True, slots=True)
class KolmogorovSmirnov:
    """The one-sample Kolmogorov–Smirnov test of U(0, 1)."""

    n: int
    statistic: float
    p_value: float


def ks_uniform(values: ArrayLike) -> KolmogorovSmirnov:
    """KS of probability integral transforms u against U(0, 1) (§9.4, §10), with SciPy's
    exact p-value. Every u must lie in [0, 1]."""
    u = _vector("values", values)
    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("a PIT value lies outside [0, 1]")
    res = stats.kstest(u, "uniform")
    return KolmogorovSmirnov(
        n=int(u.size), statistic=float(res.statistic), p_value=float(res.pvalue)
    )
