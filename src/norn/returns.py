"""Security-return benchmarks: the shrunk mean and the CAPM-implied return (methodology
§7; ADR 0003; A5-1, norn#19).

At a month-end origin t, per security, for each h of ``return_horizons`` (21, 63, 126
and 252 sessions; nothing shorter is stored, §7.4), the expected cumulative log total
return M(h) over t+1 … t+h, its excess form M(h) − F_t(h), and the predictive variance
V_i(h) whose root is the standard deviation (§7.5):

- **Monthly returns** (§7.1): a calendar month's ∑ r over its bars, gap returns
  included, and the excess form less the month's ∑ ρ. Made exact here: a month counts
  only if every bar in it has a summable return, every session in it has a ρ, it has a
  bar, and the month before it has one (so a return that ends in the month began no
  earlier than the month before: neither a first bar's month nor the month after a
  month-long halt carries more than a month's return). Each missing month is counted
  by :class:`~norn.errors.RealizedRefusal`'s codes.
- **F_t(h)** (§7.1): the DTB3 rate d_t in force on t held flat, P_t = 1 − d_t/100 ·
  91/360, F_t(h) = (date(t+h) − date(t)) · ln(1/P_t)/91 over calendar days.
- **The James–Stein shrunk mean** (§7.2): over the last ``js_window_months`` months, at
  least ``history_min_months`` valid, m̂_i the mean excess log return and s²_i =
  σ̂²_i/T_i (σ̂² with divisor T − 1); the peers are the security's size bucket at the
  review of t (the security included) with an own mean; with at least ``peer_min`` of
  them, m̄_p their mean and τ²_p = max(0, Var_p(m̂) − mean_p(s²)) (divisor n − 1); B_i =
  s²_i/(s²_i + τ²_p) clamped to [``js_intensity_min``, ``js_intensity_max``] (τ²_p = 0
  gives B_i = 1); μ̂_i = m̄_p + (1 − B_i)(m̂_i − m̄_p) and M_JS(h) = F_t(h) + μ̂_i · h·12/252.
  A security in no bucket (an ETF, a fund, a common stock that is not a member at the
  review) or in a bucket short of ``peer_min`` is refused ``no_peer``.
- **The CAPM-implied return** (§7.3): β̂_i and se_i by OLS, with an intercept, of the
  monthly simple excess return exp(∑r) − exp(∑ρ) on the market aggregate's, over the
  last ``beta_window_months`` months in which both are valid, at least
  ``history_min_months``; the Vasicek β_i = β̄ + S²/(S² + se²_i) · (β̂_i − β̄), the
  precision-weighted form of §7.3, with β̄ and S² (divisor n − 1) over the common stock
  or the ETFs and funds pooled that have a β̂ at t, at least ``peer_min`` of them; ERP_a(h)
  = exp((μ_m + s²_m/2) h/252) − exp(μ_c h/252) from ``us_cma_v1``'s ex-valuation
  assumptions at ``erp_cma_horizon``; M_CAPM(h) = ln(exp(F_t(h)) + β_i ERP_a(h)) −
  ½V_i(h), refused ``non_finite`` when the logarithm's argument is not positive.

Every input is usable at t: the bars and ρ through t, the bucket of t's review, ``us_vol_v1``'s
variance served at t and ``us_cma_v1``'s assumptions at t. Sums are :func:`math.fsum`.
Reading the inputs and writing the artifact are ``us_ret_v1``'s run, which waits on
``us_cma_v1`` (A5-3).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from norn.errors import InputError, RealizedRefusal, ReturnRefusal
from norn.model import RETURNS_V1, SESSIONS_PER_YEAR, ReturnsConfig
from norn.universe import COMMON_STOCK, ETF, FUND
from norn.walkforward import Calendar

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

Method = Literal["js", "capm"]
#: The cross-sections of the Vasicek prior (§7.3): common stock, and ETFs and funds pooled.
CrossSection = Literal["common_stock", "etf_fund"]
_CROSS_SECTION: dict[str, CrossSection] = {
    COMMON_STOCK: "common_stock",
    ETF: "etf_fund",
    FUND: "etf_fund",
}
_MONTHS_PER_YEAR = 12


# ---------------------------------------------------------------------------------------
# Monthly returns (§7.1)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MonthlyReturns:
    """One series' complete calendar months: ``month_end`` the month's last XNYS session,
    ``r`` its ∑ r and ``rho`` its ∑ ρ (both NaN when the month is missing), ``reason``
    why a month is missing (a :class:`~norn.errors.RealizedRefusal` value, None when it
    counts). A month the calendar does not show to its end is not listed."""

    month_end: tuple[date, ...]
    r: FloatArray
    rho: FloatArray
    reason: tuple[str | None, ...]

    @property
    def excess_log(self) -> FloatArray:
        """∑ r − ∑ ρ: the monthly excess log return (§7.2)."""
        out: FloatArray = self.r - self.rho
        return out

    @property
    def excess_simple(self) -> FloatArray:
        """exp(∑ r) − exp(∑ ρ): the monthly simple excess return (§7.3)."""
        out: FloatArray = np.exp(self.r) - np.exp(self.rho)
        return out

    def window(self, origin: date, months: int) -> slice:
        """The last ``months`` calendar months ending with ``origin``'s, which must be a
        listed month's end: a benchmark is made at month-ends only (exit 3 otherwise)."""
        try:
            k = self.month_end.index(origin)
        except ValueError:
            raise InputError(
                f"{origin} is not a month-end of the series' calendar: the return "
                "benchmarks are made at month-ends (§7)",
                origin=origin.isoformat(),
            ) from None
        return slice(max(0, k - months + 1), k + 1)


def monthly_returns(
    calendar: Calendar,
    r: FloatArray,
    has_bar: BoolArray,
    screened: BoolArray,
    rho: FloatArray,
) -> MonthlyReturns:
    """The calendar months of one series, from per-session arrays aligned to
    ``calendar.sessions``: ``r`` the log return (NaN where none can be summed: a first
    bar, a NULL or a screened return), ``has_bar``, ``screened`` (§3.2) and ``rho``
    (ln(1 + ``rf_return``), NaN where NULL). An aggregate passes ``has_bar`` true on every
    session it has a return or a member; its first month is never complete."""
    n = len(calendar.sessions)
    for name, a in (("r", r), ("has_bar", has_bar), ("screened", screened), ("rho", rho)):
        if a.shape != (n,):
            raise ValueError(f"monthly_returns: {name} has shape {a.shape}, not ({n},)")
    flags = calendar.month_end
    ends = [i for i in range(n) if flags[i] == 1]
    out_end: list[date] = []
    out_r: list[float] = []
    out_rho: list[float] = []
    reasons: list[str | None] = []
    lo = 0
    prev_has_bar: bool | None = None  # None: the month before is not in the calendar
    for hi in ends:
        window = slice(lo, hi + 1)
        bars = has_bar[window]
        reason: str | None
        if prev_has_bar is None or not prev_has_bar:
            reason = RealizedRefusal.SHORT_HISTORY.value
        elif not bars.any():
            reason = RealizedRefusal.RETURN_MISSING.value
        elif (screened[window] & bars).any():
            reason = RealizedRefusal.SCREENED_RETURN.value
        elif np.isnan(r[window][bars]).any() or np.isnan(rho[window]).any():
            reason = RealizedRefusal.RETURN_MISSING.value
        else:
            reason = None
        out_end.append(calendar.sessions[hi])
        reasons.append(reason)
        if reason is None:
            out_r.append(math.fsum(r[window][bars].tolist()))
            out_rho.append(math.fsum(rho[window].tolist()))
        else:
            out_r.append(math.nan)
            out_rho.append(math.nan)
        prev_has_bar = bool(bars.any())
        lo = hi + 1
    return MonthlyReturns(
        tuple(out_end),
        np.array(out_r, dtype=np.float64),
        np.array(out_rho, dtype=np.float64),
        tuple(reasons),
    )


# ---------------------------------------------------------------------------------------
# The expected risk-free return over a window (§7.1)
# ---------------------------------------------------------------------------------------


def expected_rf(
    rate_pct: float, origin: date, end: date, config: ReturnsConfig = RETURNS_V1
) -> float:
    """F_t(h): the log return of holding the DTB3 rate in force on ``origin`` flat over
    the calendar days to ``end``, the window's last session (§7.1)."""
    price = 1.0 - rate_pct / 100.0 * config.bill_days / config.bill_basis_days
    if not (math.isfinite(price) and price > 0.0):
        raise ValueError(f"expected_rf: a DTB3 rate of {rate_pct!r}% gives a bill price {price!r}")
    return (end - origin).days * math.log(1.0 / price) / config.bill_days


def expected_rf_by_horizon(
    calendar: Calendar,
    origin: date,
    rate_pct: float | None,
    config: ReturnsConfig = RETURNS_V1,
) -> dict[int, float] | None:
    """F_t(h) for each of ``return_horizons``, or None when no rate is in force on
    ``origin`` (each benchmark there is refused ``rate_missing``). The calendar must
    show the session t + h of the longest horizon (exit 3 otherwise)."""
    i = calendar.index(origin)
    last = i + config.return_horizons[-1]
    if last >= len(calendar.sessions):
        raise InputError(
            f"the calendar ends on {calendar.sessions[-1]}: it does not show the session "
            f"{config.return_horizons[-1]} sessions after {origin}",
            origin=origin.isoformat(),
        )
    if rate_pct is None or not math.isfinite(rate_pct):
        return None
    return {
        h: expected_rf(rate_pct, origin, calendar.sessions[i + h], config)
        for h in config.return_horizons
    }


# ---------------------------------------------------------------------------------------
# The rows and refusals
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Refused:
    """No value, and why: for a security at an origin (``horizon`` None, an input
    refused before any horizon) or at one horizon."""

    security_id: int
    origin: date
    reason: ReturnRefusal
    detail: str
    horizon: int | None = None


@dataclass(frozen=True)
class ReturnForecast:
    """One benchmark: the expected cumulative log total return ``expected`` (M(h)) over
    t+1 … t+h, ``rf`` (F_t(h)) and the predictive ``variance`` (V_i(h), §7.5)."""

    security_id: int
    origin: date
    method: Method
    horizon: int
    rf: float
    expected: float
    variance: float

    @property
    def excess(self) -> float:
        """M(h) − F_t(h): the expected excess log return."""
        return self.expected - self.rf

    @property
    def sd(self) -> float:
        """√V_i(h): the predictive standard deviation."""
        return math.sqrt(self.variance)


def _per_horizon(refused: Refused, config: ReturnsConfig) -> list[ReturnForecast | Refused]:
    return [
        Refused(refused.security_id, refused.origin, refused.reason, refused.detail, h)
        for h in config.return_horizons
    ]


def _common_refusal(
    security_id: int,
    origin: date,
    rf: Mapping[int, float] | None,
    variances: Mapping[int, float | None],
    h: int,
) -> Refused | None:
    if rf is None:
        why = f"no DTB3 rate is in force on {origin}"
        return Refused(security_id, origin, ReturnRefusal.RATE_MISSING, why, h)
    v = variances.get(h)
    if v is None or not (math.isfinite(v) and v > 0.0):
        why = f"the predictive variance at {h} sessions is {v!r}, not served or not positive"
        return Refused(security_id, origin, ReturnRefusal.VARIANCE_MISSING, why, h)
    return None


# ---------------------------------------------------------------------------------------
# The James–Stein shrunk mean (§7.2)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OwnMean:
    """A security's own monthly excess log mean at a month-end."""

    n_months: int  # T_i
    mean: float  # m̂_i
    variance: float  # σ̂²_i, divisor T − 1
    sampling_variance: float  # s²_i = σ̂²_i / T_i
    first_month: date  # the month-end of the window's first valid month
    origin: date


def own_mean(
    security_id: int,
    monthly: MonthlyReturns,
    origin: date,
    eligible: bool,
    config: ReturnsConfig = RETURNS_V1,
) -> OwnMean | Refused:
    """m̂_i and s²_i over the last ``js_window_months`` months to ``origin``. ``eligible``
    is the coverage universe's 252 sessions since the first bar (``eligible_benchmark``)."""
    window = monthly.window(origin, config.js_window_months)
    x = monthly.excess_log[window]
    valid = ~np.isnan(x)
    n = int(valid.sum())
    if not eligible:
        why = "fewer sessions since the first bar than history_min_returns"
        return Refused(security_id, origin, ReturnRefusal.SHORT_HISTORY, why)
    if n < config.history_min_months:
        why = f"{n} valid months in the window, under {config.history_min_months}"
        return Refused(security_id, origin, ReturnRefusal.SHORT_HISTORY, why)
    values = x[valid].tolist()
    mean = math.fsum(values) / n
    variance = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
    first = monthly.month_end[window][int(np.flatnonzero(valid)[0])]
    return OwnMean(n, mean, variance, variance / n, first, origin)


@dataclass(frozen=True)
class ShrunkMean:
    """μ̂_i at a month-end, with everything it was computed from."""

    security_id: int
    origin: date
    own: OwnMean
    bucket: int
    n_peers: int
    peer_mean: float  # m̄_p
    tau2: float  # τ²_p
    intensity: float  # B_i, clamped
    mean: float  # μ̂_i, monthly


def shrunk_means(
    origin: date,
    owns: Mapping[int, OwnMean | Refused],
    buckets: Mapping[int, int],
    config: ReturnsConfig = RETURNS_V1,
    security_ids: Sequence[int] | None = None,
) -> dict[int, ShrunkMean | Refused]:
    """μ̂ at ``origin`` for ``security_ids`` (every security of ``owns`` if None).

    ``owns`` holds the own mean or refusal of every security, of every bucket member
    above all, since they are the peers; ``buckets`` maps each member at the review of
    ``origin`` to its size bucket.
    """
    members: dict[int, list[OwnMean]] = {}
    for sid in sorted(buckets):
        if sid not in owns:
            raise ValueError(f"size-bucket member {sid} has no own mean on {origin}")
        own = owns[sid]
        if isinstance(own, OwnMean):
            members.setdefault(buckets[sid], []).append(own)
    peers: dict[int, tuple[int, float, float]] = {}
    for b, group in members.items():
        n = len(group)
        if n < config.peer_min:
            continue
        means = [o.mean for o in group]
        centre = math.fsum(means) / n
        spread = math.fsum((m - centre) ** 2 for m in means) / (n - 1)
        noise = math.fsum(o.sampling_variance for o in group) / n
        peers[b] = (n, centre, max(0.0, spread - noise))
    out: dict[int, ShrunkMean | Refused] = {}
    for sid in sorted(owns) if security_ids is None else sorted(set(security_ids)):
        own = owns[sid]
        if isinstance(own, Refused):
            out[sid] = own
            continue
        bucket = buckets.get(sid)
        if bucket is None or bucket not in peers:
            if bucket is None:
                why = "not a size-bucket member at the review: no peer group (§7.2)"
            else:
                n = len(members.get(bucket, []))
                why = f"size bucket {bucket} has {n} peers with a mean, under {config.peer_min}"
            out[sid] = Refused(sid, origin, ReturnRefusal.NO_PEER, why)
            continue
        n, centre, tau2 = peers[bucket]
        s2 = own.sampling_variance
        b_raw = 1.0 if tau2 == 0.0 else s2 / (s2 + tau2)
        intensity = min(config.js_intensity_max, max(config.js_intensity_min, b_raw))
        mean = centre + (1.0 - intensity) * (own.mean - centre)
        out[sid] = ShrunkMean(sid, origin, own, bucket, n, centre, tau2, intensity, mean)
    return out


def js_forecasts(
    shrunk: ShrunkMean | Refused,
    rf: Mapping[int, float] | None,
    variances: Mapping[int, float | None],
    config: ReturnsConfig = RETURNS_V1,
) -> list[ReturnForecast | Refused]:
    """M_JS(h) = F_t(h) + μ̂_i · h·12/252 at each of ``return_horizons``. ``rf`` is
    :func:`expected_rf_by_horizon`'s; ``variances`` maps h to the variance
    ``return_sd_source`` serves at the origin (None where it serves none)."""
    if isinstance(shrunk, Refused):
        return _per_horizon(shrunk, config)
    out: list[ReturnForecast | Refused] = []
    sid, origin = shrunk.security_id, shrunk.origin
    for h in config.return_horizons:
        refused = _common_refusal(sid, origin, rf, variances, h)
        if refused is not None:
            out.append(refused)
            continue
        assert rf is not None
        months = h * _MONTHS_PER_YEAR / SESSIONS_PER_YEAR
        v = variances[h]
        assert v is not None
        out.append(ReturnForecast(sid, origin, "js", h, rf[h], rf[h] + shrunk.mean * months, v))
    return out


# ---------------------------------------------------------------------------------------
# The CAPM-implied return, with a Vasicek β (§7.3)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class OwnBeta:
    """A security's OLS β on the market's monthly simple excess returns at a month-end."""

    n_months: int  # T_i, months both are valid
    beta: float  # β̂_i
    se2: float  # se²_i = (SSR / (T − 2)) / Σ(x − x̄)²
    first_month: date
    origin: date


def own_beta(
    security_id: int,
    security: MonthlyReturns,
    market: MonthlyReturns,
    origin: date,
    eligible: bool,
    config: ReturnsConfig = RETURNS_V1,
) -> OwnBeta | Refused:
    """β̂_i and se_i over the last ``beta_window_months`` months to ``origin`` in which
    the security's and the market's monthly simple excess returns are both valid."""
    if security.month_end != market.month_end:
        raise ValueError("own_beta: the security's and the market's months differ")
    window = security.window(origin, config.beta_window_months)
    y = security.excess_simple[window]
    x = market.excess_simple[window]
    valid = ~np.isnan(y) & ~np.isnan(x)
    n = int(valid.sum())
    if not eligible:
        why = "fewer sessions since the first bar than history_min_returns"
        return Refused(security_id, origin, ReturnRefusal.SHORT_HISTORY, why)
    if n < config.history_min_months:
        why = f"{n} months with both returns valid in the window, under {config.history_min_months}"
        return Refused(security_id, origin, ReturnRefusal.SHORT_HISTORY, why)
    xs, ys = x[valid].tolist(), y[valid].tolist()
    x_bar, y_bar = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((a - x_bar) ** 2 for a in xs)
    if not (math.isfinite(sxx) and sxx > 0.0):
        why = "the market's monthly excess returns do not vary over the window"
        return Refused(security_id, origin, ReturnRefusal.NON_FINITE, why)
    beta = math.fsum((a - x_bar) * (b - y_bar) for a, b in zip(xs, ys, strict=True)) / sxx
    ssr = math.fsum((b - y_bar - beta * (a - x_bar)) ** 2 for a, b in zip(xs, ys, strict=True))
    se2 = ssr / (n - 2) / sxx
    if not (math.isfinite(beta) and math.isfinite(se2)):
        why = f"β̂ = {beta!r}, se² = {se2!r}"
        return Refused(security_id, origin, ReturnRefusal.NON_FINITE, why)
    first = security.month_end[window][int(np.flatnonzero(valid)[0])]
    return OwnBeta(n, beta, se2, first, origin)


@dataclass(frozen=True)
class VasicekBeta:
    """β_i at a month-end, with its prior."""

    security_id: int
    origin: date
    own: OwnBeta
    cross_section: CrossSection
    n_cross: int
    prior_mean: float  # β̄
    prior_variance: float  # S²
    weight: float  # S² / (S² + se²_i): the weight on β̂_i
    beta: float  # β_i


def vasicek_betas(
    origin: date,
    owns: Mapping[int, OwnBeta | Refused],
    types: Mapping[int, str],
    config: ReturnsConfig = RETURNS_V1,
) -> dict[int, VasicekBeta | Refused]:
    """β_i at ``origin`` for every security of ``owns``, each shrunk toward its
    cross-section's prior. ``types`` is each security's instrument type at ``origin``
    (the coverage universe's); ``owns`` must hold every covered security, since the
    cross-section is computed from them."""
    groups: dict[CrossSection, list[float]] = {}
    for sid in sorted(owns):
        if sid not in types or types[sid] not in _CROSS_SECTION:
            raise ValueError(f"security {sid} has no instrument type the benchmarks cover")
        own = owns[sid]
        if isinstance(own, OwnBeta):
            groups.setdefault(_CROSS_SECTION[types[sid]], []).append(own.beta)
    priors: dict[CrossSection, tuple[int, float, float]] = {}
    for g, betas in groups.items():
        n = len(betas)
        if n >= config.peer_min:
            centre = math.fsum(betas) / n
            priors[g] = (n, centre, math.fsum((b - centre) ** 2 for b in betas) / (n - 1))
    out: dict[int, VasicekBeta | Refused] = {}
    for sid in sorted(owns):
        own = owns[sid]
        if isinstance(own, Refused):
            out[sid] = own
            continue
        g = _CROSS_SECTION[types[sid]]
        if g not in priors:
            n = len(groups.get(g, []))
            why = f"the {g} cross-section has {n} β̂ at {origin}, under {config.peer_min}"
            out[sid] = Refused(sid, origin, ReturnRefusal.NO_PEER, why)
            continue
        n, centre, s2 = priors[g]
        if s2 + own.se2 == 0.0:
            why = "the prior's variance and se² are both zero: β is not defined"
            out[sid] = Refused(sid, origin, ReturnRefusal.NON_FINITE, why)
            continue
        weight = s2 / (s2 + own.se2)
        beta = centre + weight * (own.beta - centre)
        out[sid] = VasicekBeta(sid, origin, own, g, n, centre, s2, weight, beta)
    return out


@dataclass(frozen=True)
class ErpInputs:
    """``us_cma_v1``'s assumptions at a month-end and ``erp_cma_horizon``, in the
    ex-valuation form (§7.3, §8.2): the market's expected annualized log return μ_m and
    annualized log variance s²_m, and cash's μ_c."""

    mu_market: float
    s2_market: float
    mu_cash: float

    def erp(self, h: int) -> float:
        """ERP_a(h) = exp((μ_m + s²_m/2) h/252) − exp(μ_c h/252): the arithmetic equity
        premium over h sessions."""
        years = h / SESSIONS_PER_YEAR
        return math.exp((self.mu_market + self.s2_market / 2.0) * years) - math.exp(
            self.mu_cash * years
        )


def capm_forecasts(
    beta: VasicekBeta | Refused,
    rf: Mapping[int, float] | None,
    variances: Mapping[int, float | None],
    erp: ErpInputs | None,
    config: ReturnsConfig = RETURNS_V1,
) -> list[ReturnForecast | Refused]:
    """M_CAPM(h) = ln(exp(F_t(h)) + β_i ERP_a(h)) − ½V_i(h) at each of
    ``return_horizons``; ``erp`` is None when ``us_cma_v1`` has no assumptions at the
    month-end."""
    if isinstance(beta, Refused):
        return _per_horizon(beta, config)
    out: list[ReturnForecast | Refused] = []
    sid, origin = beta.security_id, beta.origin
    for h in config.return_horizons:
        refused = _common_refusal(sid, origin, rf, variances, h)
        if refused is None and erp is None:
            why = f"us_cma_v1 has no assumptions on {origin}"
            refused = Refused(sid, origin, ReturnRefusal.ERP_MISSING, why, h)
        if refused is not None:
            out.append(refused)
            continue
        assert rf is not None and erp is not None
        v = variances[h]
        assert v is not None
        arg = math.exp(rf[h]) + beta.beta * erp.erp(h)
        if not (math.isfinite(arg) and arg > 0.0):
            why = f"exp(F) + β·ERP = {arg!r} at {h} sessions: its logarithm is not defined"
            out.append(Refused(sid, origin, ReturnRefusal.NON_FINITE, why, h))
            continue
        out.append(ReturnForecast(sid, origin, "capm", h, rf[h], math.log(arg) - v / 2.0, v))
    return out
