"""HAR-RV (Corsi 2009), re-estimated at month-end, its values computed daily (ADR 0003,
ADR 0005; methodology §4.1, §6.6, §6.8, §6.9).

The model is a set of direct regressions, one per horizon h, of the mean realized
measure over the next h sessions on its daily, weekly and monthly components::

    (1/h) ∑_{k=1..h} RV_{s+k} = b₀ + b_d RV^(d)_s + b_w RV^(w)_s + b_m RV^(m)_s + e_{s,h}
    V_HAR(h) = h · (b̂₀ + b̂_d RV^(d)_t + b̂_w RV^(w)_t + b̂_m RV^(m)_t)

V_HAR(h) is a variance over h sessions of log returns (methodology §2.5): the sum, not
the mean, of the h sessions' variances.

**The realized measure** (§6.8, ADR 0004 decision 3). For a valid one-session bar with a
range, RV_s = o_s² + GK_s, the squared overnight return plus the Garman–Klass term,
o_s = r_s − c_s and c_s = ln(C_s/O_s) of log *total* returns (§3.6). Otherwise
RV_s = x_s², the squared excess log return. **One proxy per window**: a fit window
uses x² throughout (:attr:`Proxy.SQUARED_RETURN`, flagged with its
:class:`ProxyReason`) for an aggregate, for a fund priced at NAV (its type on the refit
origin), and when more than ``har_degenerate_switch`` of the window's valid one-session
bars lack a range (``ohlc_degenerate``, ``bad_range`` or ``bar_mismatch``, §3.6);
otherwise it uses the range measure. In a range window, a stock's one-trade bar is used
as printed, with its zero range (ADR 0004 decision 3, as for the range estimators), and
a bar with a bad or mismatched range has **no** realized measure: refused ``no_range``
and counted, never zero, and never replaced by x², which would mix two proxies in one
window. The daily values between refits use the proxy their refit chose.

**Rows** (§6.8). The regressors at s are each a mean over the sessions among its lags
that have a measure: RV^(d)_s = RV_s, RV^(w)_s over s−4 … s, RV^(m)_s over s−21 … s.
A row is usable when it has its daily lag and misses at most ``har_lags_missing_max``
(1) of its 22 monthly lags; a session before the fit window counts as missing. Its
target, the mean over s+1 … s+h, is usable when ⌈``min_valid_fraction`` · h⌉ of
those sessions have a measure (the rule of every realized window, §4.1, §5), and
the whole target window must lie inside the fit window: s + h ≤ the refit origin.
With 63 sessions that gives 42 rows at h = 1, 38 at h = 5 and 22 at h = 21 (§6.8's
"about 41 and 21", made exact), and h = 21 first reaches ``har_min_obs`` at 81.

**Estimation** (§6.8, §6.9). Ordinary least squares on the rolling window of the
GARCH refits: the most recent ``fit_window_max`` (2,520) sessions ending at the
month-end origin t_m, which the fit serves (``training_end`` = t_m). The coefficients
are held fixed until the next refit; :func:`forecasts` computes the values at each
daily origin t from them and the measure up to t, and refuses an origin before
``training_end`` (exit 4: ADR 0005 decision 4).

**Refusals** (:class:`~norn.errors.HarRefusal`; codes shared with
:class:`~norn.errors.FallbackReason` but ``lags_missing``):

- ``short_history``: fewer than ``history_min_ewma_har`` valid one-session returns in
  the window (every horizon), or fewer than ``har_min_obs`` usable rows (that horizon);
- ``singular_design``: the condition number of X′X above ``har_cond_max``, computed
  on the design with each column scaled to unit length, so that a design is judged on
  its collinearity and not on the units of the measure (decimal variances near 10⁻⁴
  next to a column of ones would otherwise put a well-posed design above 10¹² by
  scale alone). The walk-forward takes §6.7's steps (1)–(2);
- ``no_range``: the origin's own bar has no usable range in a range window;
- ``lags_missing``: the origin's regressor row cannot be formed (no valid return on
  the origin, or more than ``har_lags_missing_max`` monthly lags missing);
- ``nonpositive_forecast``: a value ≤ 0 or non-finite. Never clipped; the walk-forward
  serves the EWMA state for that origin and horizon, flagged.

HAR has no distribution, so no VaR or ES in v1. Above 63 sessions the stored
month-end values are blended toward the shrunk long-run level by
:func:`blended_horizon_variance` (§6.6).

The API is arrays in, frozen dataclasses out, as in :mod:`norn.volatility.garch`: a
caller hands it one series' :class:`~norn.realized.Returns` (whose validity rule,
methodology §3.2, is the one rule everywhere) and bars on its sessions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from norn.errors import HarRefusal, InputError, OutputInvariantError, UnknownFitFailure
from norn.model import GarchConfig, HarConfig
from norn.realized import (
    BAD_RANGE,
    BAR_MISMATCH,
    DEGENERATE,
    RANGE_OK,
    Returns,
    SessionInputs,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

#: 2 ln 2 − 1, Garman–Klass's weight on c² (methodology §5.4, §6.8).
_GK_C = 2.0 * math.log(2.0) - 1.0


class Subject(StrEnum):
    """What a HAR series describes: it decides whether a range can be asked for."""

    SECURITY = "security"  # a stock or an ETF: the range measure, unless the window switches
    FUND = "fund"  # a fund priced at NAV on the refit origin: x² always (§6.8)
    AGGREGATE = "aggregate"  # the market or a size bucket: no range (§4.3)


class Proxy(StrEnum):
    """The realized measure a window uses, one per window (§6.8)."""

    RANGE = "range"  # o² + GK on every valid bar with a usable range
    SQUARED_RETURN = "squared_return"  # x² on every valid one-session return: flagged


class ProxyReason(StrEnum):
    """Why a window uses x², the row flag's reason."""

    AGGREGATE = "aggregate"
    FUND = "fund"
    DEGENERATE_SHARE = "degenerate_share"  # over har_degenerate_switch of bars lack a range


@dataclass(frozen=True)
class HarInputs:
    """One series for HAR: its sessions, returns and bars.

    ``sessions`` are the XNYS sessions (datetime64[D], strictly increasing);
    ``returns`` its :class:`~norn.realized.Returns` on them; ``bars`` its
    :class:`~norn.realized.SessionInputs` (the adjusted OHLC), or ``None`` for an
    aggregate or a fund, whose measure needs no range. ``subject`` is the series'
    kind on the origin being fitted.
    """

    sessions: NDArray[np.datetime64]
    returns: Returns
    bars: SessionInputs | None
    subject: Subject

    def __post_init__(self) -> None:
        s = np.asarray(self.sessions)
        if s.ndim != 1 or s.dtype != np.dtype("datetime64[D]"):
            raise InputError("HAR sessions must be a 1-D datetime64[D] array")
        if s.size > 1 and not np.all(s[1:] > s[:-1]):
            raise InputError("HAR sessions must be strictly increasing")
        if self.returns.valid.shape != s.shape:
            raise InputError("HAR returns must have one value per session")
        if self.bars is not None and self.bars.has_bar.shape != s.shape:
            raise InputError("HAR bars must have one value per session")
        if self.subject is Subject.SECURITY and self.bars is None:
            raise InputError("a security's HAR measure needs its bars (the range)")


# ---------------------------------------------------------------------------------------
# The realized measure (§6.8)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Measure:
    """RV_s on every session (NaN where none) under one proxy, and the sessions whose
    range measure was refused ``no_range`` (a valid bar without a usable range in a
    range window)."""

    proxy: Proxy
    rv: FloatArray
    no_range: BoolArray


def lacking_range(inputs: HarInputs) -> BoolArray:
    """Valid one-session bars without a usable range (§3.6): degenerate, bad or
    mismatched. A degenerate bar of a stock is still used as printed (ADR 0004
    decision 3); it counts here toward the window's switch to x²."""
    ret = inputs.returns
    if inputs.bars is None:
        out: BoolArray = ret.valid.copy()
        return out
    lacking: BoolArray = ret.valid & np.isin(ret.range_cause, (DEGENERATE, BAD_RANGE, BAR_MISMATCH))
    return lacking


def choose_proxy(
    inputs: HarInputs, lo: int, hi: int, config: HarConfig
) -> tuple[Proxy, ProxyReason | None, float | None]:
    """The proxy of the window of sessions ``lo`` … ``hi``, its reason when it is x²,
    and the share of the window's valid bars lacking a range (``None`` for an aggregate
    or a fund, or a window without a valid bar)."""
    if inputs.subject is Subject.AGGREGATE:
        return Proxy.SQUARED_RETURN, ProxyReason.AGGREGATE, None
    if inputs.subject is Subject.FUND:
        return Proxy.SQUARED_RETURN, ProxyReason.FUND, None
    valid = int(inputs.returns.valid[lo : hi + 1].sum())
    if valid == 0:
        return Proxy.RANGE, None, None
    share = int(lacking_range(inputs)[lo : hi + 1].sum()) / valid
    if share > config.har_degenerate_switch:
        return Proxy.SQUARED_RETURN, ProxyReason.DEGENERATE_SHARE, share
    return Proxy.RANGE, None, share


def realized_measure(inputs: HarInputs, proxy: Proxy) -> Measure:
    """RV_s on every session under ``proxy`` (§6.8). Each session's value depends on
    that session's bar and return alone."""
    ret = inputs.returns
    size = ret.valid.size
    rv = np.full(size, np.nan)
    no_range = np.zeros(size, dtype=bool)
    if proxy is Proxy.SQUARED_RETURN:
        x = ret.x[ret.valid]
        rv[ret.valid] = x * x
        return Measure(proxy, rv, no_range)
    bars = inputs.bars
    if bars is None:
        raise InputError("the range measure needs the bars")
    use = ret.valid & np.isin(ret.range_cause, (RANGE_OK, DEGENERATE))
    no_range = ret.valid & ~use
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.log(bars.close[use] / bars.open[use])
        hl = np.log(bars.high[use] / bars.low[use])
    o = ret.r[use] - c
    rv[use] = o * o + 0.5 * hl * hl - _GK_C * c * c
    if not np.all(np.isfinite(rv[use])):
        raise InputError("a bar with a usable range gave a non-finite realized measure")
    return Measure(proxy, rv, no_range)


# ---------------------------------------------------------------------------------------
# Regressors and targets (§6.8)
# ---------------------------------------------------------------------------------------


def _trailing_windows(rv: FloatArray, n: int) -> FloatArray:
    """Row s: rv[s − n + 1 … s], NaN before the first session."""
    padded = np.concatenate([np.full(n - 1, np.nan), rv])
    return sliding_window_view(padded, n)


def _mean_present(windows: FloatArray) -> tuple[FloatArray, IntArray]:
    present = ~np.isnan(windows)
    count = present.sum(axis=1).astype(np.int64)
    total = np.where(present, windows, 0.0).sum(axis=1)
    mean = np.full(windows.shape[0], np.nan)
    ok = count > 0
    mean[ok] = total[ok] / count[ok]
    return mean, count


@dataclass(frozen=True)
class Regressors:
    """RV^(d), RV^(w), RV^(m) at every session, and whether the row is usable."""

    daily: FloatArray
    weekly: FloatArray
    monthly: FloatArray
    usable: BoolArray

    def design(self, rows: IntArray) -> FloatArray:
        """The design matrix [1, d, w, m] at ``rows``."""
        return np.column_stack(
            [np.ones(rows.size), self.daily[rows], self.weekly[rows], self.monthly[rows]]
        )


def regressors(rv: FloatArray, config: HarConfig) -> Regressors:
    """The three components at every session of ``rv`` (§6.8). Sessions before ``rv``'s
    first count as missing lags."""
    _, w_lag, m_lag = config.har_lags
    weekly, _ = _mean_present(_trailing_windows(rv, w_lag))
    monthly, m_count = _mean_present(_trailing_windows(rv, m_lag))
    daily = rv.copy()
    usable = ~np.isnan(daily) & (m_lag - m_count <= config.har_lags_missing_max)
    return Regressors(daily, weekly, monthly, usable)


def targets(rv: FloatArray, h: int, config: HarConfig) -> tuple[FloatArray, BoolArray]:
    """(1/n_v) ∑ RV over s+1 … s+h at every row s, and whether it is usable: inside
    ``rv`` and with ⌈``min_valid_fraction`` · h⌉ of its sessions measured."""
    n = rv.size
    padded = np.concatenate([rv[1:], np.full(h, np.nan)])
    mean, count = _mean_present(sliding_window_view(padded, h)[:n])
    need = math.ceil(config.min_valid_fraction * h - 1e-9)
    inside = np.arange(n) + h <= n - 1
    return mean, inside & (count >= need)


# ---------------------------------------------------------------------------------------
# The month-end fit (§6.8, §6.9)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HarCoefficients:
    """b₀, b_d, b_w, b_m of one horizon's regression, float64, in the measure's units."""

    b0: float
    b_d: float
    b_w: float
    b_m: float

    def as_array(self) -> FloatArray:
        return np.array([self.b0, self.b_d, self.b_w, self.b_m])


@dataclass(frozen=True)
class HarRegression:
    """One horizon's regression at a refit: coefficients, or the reason it has none.

    ``n_rows`` is the usable rows; ``condition`` the scaled design's X′X condition
    number (``None`` when no regression was attempted).
    """

    horizon: int
    coefficients: HarCoefficients | None
    n_rows: int
    condition: float | None
    reason: HarRefusal | None
    detail: str = ""

    @property
    def accepted(self) -> bool:
        return self.coefficients is not None


@dataclass(frozen=True)
class HarFit:
    """A month-end HAR refit: every horizon's regression on one window, one proxy.

    ``training_start`` is the window's first session with a valid one-session return
    (``None`` if it has none); ``training_end`` the refit origin. ``n_obs`` counts the
    window's valid one-session returns, ``n_no_range`` its bars whose range measure
    was refused (range windows only), ``lacking_share`` the share of its valid bars
    without a range. ``proxy_reason`` is the flag of an x² window.
    """

    subject: Subject
    proxy: Proxy
    proxy_reason: ProxyReason | None
    lacking_share: float | None
    training_start: date | None
    training_end: date
    n_obs: int
    n_no_range: int
    regressions: Mapping[int, HarRegression] = field(default_factory=dict)

    def regression(self, h: int) -> HarRegression:
        try:
            return self.regressions[h]
        except KeyError:
            raise ValueError(f"HAR was not fitted at horizon {h}") from None


def _as_date(session: np.datetime64) -> date:
    value = session.astype("datetime64[D]").item()
    assert isinstance(value, date)
    return value


def _ols(X: FloatArray, y: FloatArray, config: HarConfig) -> tuple[FloatArray | None, float]:
    """OLS of y on X with the columns scaled to unit length; ``None`` when the scaled
    X′X's condition number exceeds ``har_cond_max`` (the number is returned either way)."""
    norms = np.sqrt((X * X).sum(axis=0))
    if not np.all(np.isfinite(norms)) or np.any(norms == 0.0):
        return None, math.inf
    Xs = X / norms
    sv = np.linalg.svd(Xs, compute_uv=False)
    condition = math.inf if sv[-1] == 0.0 else float((sv[0] / sv[-1]) ** 2)
    if not condition <= config.har_cond_max:
        return None, condition
    coef_scaled, *_ = np.linalg.lstsq(Xs, y, rcond=None)
    coef: FloatArray = coef_scaled / norms
    return coef, condition


def regress(measure: FloatArray, h: int, config: HarConfig) -> HarRegression:
    """One horizon's regression on a window's measure (§6.8): the window is ``measure``
    itself, so nothing outside it enters a regressor or a target."""
    reg = regressors(measure, config)
    target, target_ok = targets(measure, h, config)
    rows = np.flatnonzero(reg.usable & target_ok)
    if rows.size < config.har_min_obs:
        return HarRegression(
            h,
            None,
            int(rows.size),
            None,
            HarRefusal.SHORT_HISTORY,
            f"{rows.size} usable rows; {config.har_min_obs} needed",
        )
    X = reg.design(rows)
    y = target[rows]
    coef, condition = _ols(X, y, config)
    if coef is None:
        return HarRegression(
            h,
            None,
            int(rows.size),
            condition,
            HarRefusal.SINGULAR_DESIGN,
            f"scaled X'X condition number {condition!r} > {config.har_cond_max!r}",
        )
    if not np.all(np.isfinite(coef)):
        raise UnknownFitFailure(f"HAR at h = {h}: non-finite coefficients from a finite design")
    return HarRegression(h, HarCoefficients(*map(float, coef)), int(rows.size), condition, None)


def fit(inputs: HarInputs, origin: int, config: HarConfig) -> HarFit:
    """Re-estimate HAR at the month-end session ``origin`` (an index into the sessions).

    The window is the most recent ``fit_window_max`` sessions ending at the origin;
    nothing after the origin is read, whatever ``inputs`` holds beyond it. Every
    horizon of ``config`` is fitted (the daily ones and the month-end ones).
    """
    n = inputs.sessions.size
    if not 0 <= origin < n:
        raise InputError(f"HAR origin {origin} is not a session of the inputs")
    lo = max(0, origin - config.fit_window_max + 1)
    hi = origin
    ret = inputs.returns
    valid = ret.valid[lo : hi + 1]
    n_obs = int(valid.sum())
    training_end = _as_date(inputs.sessions[hi])
    training_start = _as_date(inputs.sessions[lo + int(np.argmax(valid))]) if n_obs else None
    proxy, reason, share = choose_proxy(inputs, lo, hi, config)
    measure = realized_measure(inputs, proxy)
    window_rv = measure.rv[lo : hi + 1]
    n_no_range = int(measure.no_range[lo : hi + 1].sum())

    regressions: dict[int, HarRegression] = {}
    for h in config.horizons:
        if n_obs < config.history_min_ewma_har:
            regressions[h] = HarRegression(
                h,
                None,
                0,
                None,
                HarRefusal.SHORT_HISTORY,
                f"{n_obs} valid returns in the window; {config.history_min_ewma_har} needed",
            )
        else:
            regressions[h] = regress(window_rv, h, config)
    return HarFit(
        subject=inputs.subject,
        proxy=proxy,
        proxy_reason=reason,
        lacking_share=share,
        training_start=training_start,
        training_end=training_end,
        n_obs=n_obs,
        n_no_range=n_no_range,
        regressions=regressions,
    )


# ---------------------------------------------------------------------------------------
# The daily values from the stored coefficients (§6.8; ADR 0005 decision 1)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HarForecasts:
    """V_HAR(h) at each origin, per horizon, NaN where refused, with the reason."""

    origins: list[date]
    values: dict[int, FloatArray]
    reasons: dict[int, NDArray[np.object_]]

    def value(self, origin: date, h: int) -> float | None:
        k = self.origins.index(origin)
        v = float(self.values[h][k])
        return None if math.isnan(v) else v

    def reason(self, origin: date, h: int) -> str | None:
        r = self.reasons[h][self.origins.index(origin)]
        return None if r is None else str(r)


def forecasts(
    fit: HarFit,
    inputs: HarInputs,
    origins: Sequence[int] | IntArray,
    config: HarConfig,
    horizons: Sequence[int] | None = None,
) -> HarForecasts:
    """V_HAR(h) = h · (b̂₀ + b̂_d RV^(d)_t + b̂_w RV^(w)_t + b̂_m RV^(m)_t) at each origin t
    (indices into the sessions), from ``fit``'s coefficients and the measure up to t
    under ``fit``'s proxy. ``horizons`` defaults to the daily ones (1, 5, 21).

    An origin before the fit's ``training_end`` is refused (exit 4): every value has
    ``training_end ≤ origin`` (ADR 0005 decision 4). The value at t reads the sessions
    t − 21 … t only.
    """
    idx = np.asarray(origins, dtype=np.int64)
    n = inputs.sessions.size
    if idx.size and (int(np.min(idx)) < 0 or int(np.max(idx)) >= n):
        raise InputError("a HAR origin is not a session of the inputs")
    days = inputs.sessions[idx]
    end = np.datetime64(fit.training_end, "D")
    if np.any(days < end):
        first = _as_date(days[np.argmax(days < end)])
        raise OutputInvariantError(
            f"a HAR value at origin {first} would use a fit with training_end "
            f"{fit.training_end}: training_end must be on or before the origin",
            origin=first.isoformat(),
            training_end=fit.training_end.isoformat(),
        )
    measure = realized_measure(inputs, fit.proxy)
    reg = regressors(measure.rv, config)
    hs = tuple(config.har_horizons_daily if horizons is None else horizons)
    values: dict[int, FloatArray] = {}
    reasons: dict[int, NDArray[np.object_]] = {}
    no_range = measure.no_range[idx]
    usable = reg.usable[idx]
    d, w, m = reg.daily[idx], reg.weekly[idx], reg.monthly[idx]
    for h in hs:
        r = fit.regression(h)
        value = np.full(idx.size, np.nan)
        reason = np.full(idx.size, None, dtype=object)
        if r.coefficients is None:
            assert r.reason is not None
            reason[:] = r.reason.value
        else:
            reason[no_range] = HarRefusal.NO_RANGE.value
            reason[~usable & ~no_range] = HarRefusal.LAGS_MISSING.value
            ok = usable
            with np.errstate(invalid="ignore", over="ignore"):
                # Term by term, in a fixed order, never a matrix product: BLAS sums in an
                # order that depends on how many origins are in the call, so the value at
                # an origin would depend on its batch (and a chunked run would differ from
                # one run in the last bit; ADR 0005 decision 9).
                c = r.coefficients
                v = h * (((c.b0 + c.b_d * d[ok]) + c.b_w * w[ok]) + c.b_m * m[ok])
            value[ok] = v
            bad = ok.copy()
            bad[ok] = ~(np.isfinite(v) & (v > 0.0))
            reason[bad] = HarRefusal.NONPOSITIVE_FORECAST.value
            value[bad] = np.nan
        values[h] = value
        reasons[h] = reason
    return HarForecasts([_as_date(d) for d in days], values, reasons)


# ---------------------------------------------------------------------------------------
# The blend above 63 sessions (§6.6)
# ---------------------------------------------------------------------------------------


def blend_weight(h: int, config: GarchConfig) -> float:
    """w̄_h = (1/h) ∑_{k=h₀+1}^{h} (1 − δ^{k−h₀}), h₀ = ``blend_start_h``; 0 up to h₀."""
    if h < 1:
        raise ValueError(f"a horizon is at least one session: {h!r}")
    j = h - config.blend_start_h
    if j <= 0:
        return 0.0
    delta = config.blend_delta
    # ∑_{i=1}^{j} δ^i = δ(1 − δ^j)/(1 − δ)
    geometric = delta * -math.expm1(j * math.log(delta)) / (1.0 - delta)
    return (j - geometric) / h


def blended_horizon_variance(
    v_har: float, h: int, long_run_var_shrunk: float | None, config: GarchConfig
) -> float:
    """V_t(h) = (1 − w̄_h)·V_HAR(h) + w̄_h·h·V̄ (§6.6, "Which rows"): HAR has no
    per-session path, so its stored cumulative horizon is blended. Up to
    ``blend_start_h`` it is V_HAR(h) itself; above it V̄ (§6.10) is needed."""
    if not (math.isfinite(v_har) and v_har > 0.0):
        raise ValueError(f"no HAR horizon from a value of {v_har!r}")
    w = blend_weight(h, config)
    if w == 0.0:
        return v_har
    if long_run_var_shrunk is None or not (
        math.isfinite(long_run_var_shrunk) and long_run_var_shrunk > 0.0
    ):
        raise ValueError(f"a horizon above {config.blend_start_h} needs a positive V̄")
    return (1.0 - w) * v_har + w * h * long_run_var_shrunk
