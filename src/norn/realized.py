"""Realized estimates (ADR 0003, ADR 0004; methodology §3.2–§3.6, §5) and, at VM-A8,
realized targets.

Model-independent measurements at the close of each origin t, for every security the
coverage universe (:mod:`norn.universe`) covers on t, from fafnir's one total-return
definition: norn never rebuilds a return from prices and dividends (CLAUDE.md,
invariant 3). Conventions are methodology §2's: r_s = ln(1 + R_s), x_s = r_s − ∑ρ over
the sessions the bar spans, ρ = ln(1 + ``rf_return``), and **variance per session** of
log returns. Volatility estimates are stored as that variance (fafnir's
``security_realized``); :func:`annualized_volatility` is the §2.6 form for display.

The estimates, each null when refused, with its reason counted (never a zero):

========================  ==============================================================
``trailing_total_{m}m``   ∑ r over every bar in (a, t], gap returns included (§5.1)
``trailing_excess_{m}m``  the same minus ∑ ρ over the sessions in (a, t]
``cc_{n}``                (1/n_v) ∑ x² over the valid one-session returns among the last n
                          sessions: zero mean, divisor n_v (§5.2)
``ewma``                  σ²_{t+1|t}, the EWMA state of :mod:`norn.volatility.ewma` (§5.3)
``parkinson_{n}``         (1/(4 ln 2 · n_v)) ∑ (ln(H/L))² (§5.4)
``yang_zhang_{n}``        σ̂²_o + k σ̂²_c + (1 − k) σ̂²_RS, sample variances about the mean
                          for o and c (divisor n_v − 1), k = (α − 1)/(α + (n_v + 1)/(n_v − 1))
                          (§5.4)
``semidev_{n}``           (1/n_v) ∑ min(x, 0)², target zero excess return, every valid
                          return in the divisor (§5.5)
========================  ==============================================================

The window of n sessions is the last n XNYS sessions ending at t, traded or not. It
needs ``min_valid_fraction`` of its n sessions valid (§4.1, §5): n_v ≥ ⌈0.9 n⌉, so 19
of 21, 57 of 63 and 227 of 252.

**Refusals** (:class:`~norn.errors.RealizedRefusal`), in the order tested:

- ``no_range``: a range estimator for a fund priced at NAV, a security whose type on t
  (the attribute snapshot, or ``*_current`` before it: :mod:`norn.universe`) is a fund
  (ADR 0004 decision 3);
- ``short_history``: a shortfall :class:`~norn.universe.Coverage` reports for the
  estimate's requirement (``realized_{n}``, ``trailing_{m}m``, ``ewma_har``); a window
  that begins before the first session read; fewer than ⌈``min_valid_fraction`` · n⌉
  valid one-session returns; an EWMA state not yet seeded;
- ``no_range``: a range window whose ``ohlc_degenerate`` bars are more than
  ``range_degenerate_max_share`` of its n sessions, or with fewer than
  ⌈``min_valid_fraction`` · n⌉ valid bars with a usable range;
- ``screened_return``, ``return_missing``: a trailing window holding a screened or a
  NULL return; the excess form also needs every session's ``rf_return``.

**Bars** (§3.6). A bar has no usable range when its prices are not positive or its high
and low do not bracket its open and close (``bad_range``), or when ``panel_bars`` and
``panel_prices`` do not describe the same bar (``bar_mismatch``: no bars row, or
|ln(C_s/``close_adj``_s)| above ``bar_match_tol``). Such bars are excluded and counted. A
bar flagged ``ohlc_degenerate`` (open = high = low = close) of a security that is not a
fund is **used as printed** (ADR 0004 decision 3: a stock's one-trade bar), with its
zero range, and counted, as long as the window's share of them is within the limit.

**Counted per window** (:attr:`RealizedEstimates.windows`): valid one-session returns,
gap returns and the sessions they span, screened and NULL returns, degenerate bars, bars
with a bad range or a mismatch, bars used by the range estimators, and the §3.4 stale
flag (more than ``stale_run_max`` consecutive valid returns exactly zero: the estimates
are produced and flagged).

Reading the methodology literally where it leaves room (each reported with A4-4):

1. **The one-trade bar.** Methodology §3.6 lists a degenerate bar as having no range and
   §5.4 counts only bars "with a range"; ADR 0004 decision 3 (which governs) uses a
   stock's one-trade bar as printed and refuses a window over a configured share of
   flagged bars. The ADR's rule is implemented; the limit, which Appendix A did not
   name, is ``range_degenerate_max_share`` = 0.10 over the window's n sessions.
2. **Yang–Zhang's k** is (α − 1)/(α + (n_v + 1)/(n_v − 1)), the paper's form, which is
   Appendix A's 0.34/(α + …) at α = 1.34. o_s and c_s are of log *total* returns (§3.6),
   not excess returns: Yang–Zhang demeans them, so ρ, nearly constant, would not
   change σ̂²_o by more than its own variation.
3. **The realized EWMA's "own window rule"** (§5.3) is read as the state's seed: a
   value from the ``ewma_seed_n``-th valid return on, and Coverage's ``ewma_har``
   requirement on the origin. The recursion starts at the first valid return on or
   after ``realized_start`` (or the security's first bar), so its value at t depends on
   nothing but the returns up to t.
4. **A trailing window whose anchor is not a bar.** §5.1 needs a bar on or before the
   anchor a and sums every bar in (a, t]. If the security did not trade on a, its first
   bar after a may be a gap return that began before a; the literal sum includes it,
   so the window then covers slightly more than m months. ∑ρ is over the sessions in
   (a, t], as written.
5. **The stale flag** counts consecutive sessions each with a valid one-session return
   whose total return R is exactly zero (a repeated close); any other session ends the
   run.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from functools import cached_property
from typing import Any, NoReturn

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from norn._planned import planned
from norn.data import READ_BATCH_SIZE, Source, batches
from norn.errors import InputError, RealizedRefusal
from norn.model import (
    REALIZED_V1,
    SESSIONS_PER_YEAR,
    UNIVERSE_V1,
    RealizedConfig,
    UniverseConfig,
)
from norn.universe import FUND, Coverage, coverage, minus_months, screen_pairs
from norn.volatility.ewma import ewma_path

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

#: A bar's range, by cause (methodology §3.6). ``NO_BAR`` marks a session without one;
#: ``AGGREGATE`` an aggregate's session, which has no range by definition (§4.3).
NO_BAR, RANGE_OK, DEGENERATE, BAD_RANGE, BAR_MISMATCH, AGGREGATE = -1, 0, 1, 2, 3, 4

#: The per-window counts, in :attr:`RealizedEstimates.windows`' column order.
WINDOW_COUNTS = (
    "valid",
    "gap_returns",
    "gap_sessions",
    "screened",
    "missing",
    "degenerate",
    "bad_range",
    "bar_mismatch",
    "range_bars",
)


def estimates(config: RealizedConfig = REALIZED_V1) -> tuple[str, ...]:
    """The estimates' names, in a fixed order: the value table's columns."""
    return (
        *(f"trailing_total_{m}m" for m in config.trailing_return_months),
        *(f"trailing_excess_{m}m" for m in config.trailing_return_months),
        *(f"cc_{n}" for n in config.cc_vol_windows),
        "ewma",
        *(f"parkinson_{n}" for n in config.range_vol_windows),
        *(f"yang_zhang_{n}" for n in config.range_vol_windows),
        *(f"semidev_{n}" for n in config.semidev_windows),
    )


def min_valid(config: RealizedConfig, n: int) -> int:
    """⌈``min_valid_fraction`` · n⌉: the valid sessions a window of n needs (§4.1)."""
    return math.ceil(config.min_valid_fraction * n - 1e-9)


# ---------------------------------------------------------------------------------------
# One security's inputs on the sessions (methodology §3.2–§3.6)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionInputs:
    """One security's reads aligned to the XNYS sessions read, one value per session.

    Prices: ``has_bar``, ``total_return`` (NaN when NULL or no bar), ``spanned`` (0 when
    none), ``close_adj``. Bars (``panel_bars``): ``open``, ``high``, ``low``, ``close``
    (NaN without a bars row) and ``degenerate``. ``first_index`` is the session of the
    security's first bar, or −1 if it precedes the read.
    """

    security_id: int
    has_bar: BoolArray
    total_return: FloatArray
    spanned: IntArray
    close_adj: FloatArray
    open: FloatArray
    high: FloatArray
    low: FloatArray
    close: FloatArray
    degenerate: BoolArray
    first_index: int


@dataclass(frozen=True)
class Returns:
    """The returns of §2.3 and the classification of §3.2–§3.6, per session.

    ``r`` is ln(1 + R) on every bar with a return at or under the screen (NaN otherwise),
    ``x`` the excess log return (NaN where r is, or a ρ the bar spans is NULL).
    ``valid`` marks valid one-session returns, ``gap`` returns across more than one
    session, ``screened`` returns excluded by the screen (a return above it, and the
    next bar's return, its reversal: :func:`norn.universe.screen_pairs`), ``reversal``
    the second of those alone, ``missing`` NULL returns on a bar other than the first.
    ``range_cause`` is the bar's range by cause.
    """

    r: FloatArray
    x: FloatArray
    valid: BoolArray
    gap: BoolArray
    screened: BoolArray
    missing: BoolArray
    zero: BoolArray  # a valid return with R exactly zero (§3.4)
    range_cause: NDArray[np.int8]
    reversal: BoolArray  # a screened return that is a print's reversal (norn#51)

    @property
    def valid_x(self) -> FloatArray:
        """x on valid one-session returns, NaN elsewhere: what a daily model and the
        EWMA state see (§3.3: a gap return updates nothing)."""
        out: FloatArray = np.where(self.valid, self.x, np.nan)
        return out

    @property
    def has_return(self) -> BoolArray:
        """A return that can be summed: a bar's return at or under the screen and not
        NULL, one-session or across a gap (r not NaN). What a cumulative window and an
        aggregate take (§3.3); a screened or NULL return is not one."""
        out: BoolArray = ~np.isnan(self.r)
        return out


def classify(
    inputs: SessionInputs, rho: FloatArray, config: RealizedConfig = REALIZED_V1
) -> Returns:
    """Classify each session's return and bar (methodology §3.2–§3.6).

    ``rho`` is ln(1 + ``rf_return``) per session, NaN where NULL. A return at or below
    −1 cannot come from fafnir's definition with positive prices: the read is refused
    (exit 3) rather than guessed around.
    """
    size = inputs.has_bar.size
    R_s = inputs.total_return  # the methodology's R_s
    has_return = inputs.has_bar & ~np.isnan(R_s)
    if np.any(R_s[has_return] <= -1.0):
        raise InputError(
            f"security {inputs.security_id} has a total return at or below -1",
            security_id=inputs.security_id,
        )
    bars = np.flatnonzero(inputs.has_bar)
    printed, reversed_ = screen_pairs(R_s[bars], config.return_screen_upper)
    screened = np.zeros(size, dtype=bool)
    screened[bars[printed | reversed_]] = True
    reversal = np.zeros(size, dtype=bool)
    reversal[bars[reversed_]] = True
    usable = has_return & ~screened
    r = np.full(size, np.nan)
    r[usable] = np.log1p(R_s[usable])
    x = np.full(size, np.nan)
    one = usable & (inputs.spanned == 1)
    x[one] = r[one] - rho[one]
    for i in np.flatnonzero(usable & (inputs.spanned > 1)):
        span = int(inputs.spanned[i])
        if i - span + 1 >= 0:
            x[i] = r[i] - float(np.sum(rho[i - span + 1 : i + 1]))
    valid = one & ~np.isnan(x)
    gap = has_return & (inputs.spanned > 1)
    missing = inputs.has_bar & np.isnan(R_s)
    if inputs.first_index >= 0:
        missing[inputs.first_index] = False  # a first bar has no return (§3.4)
    zero = valid & (R_s == 0.0)

    cause = np.full(size, NO_BAR, dtype=np.int8)
    o, h, lo, c = inputs.open, inputs.high, inputs.low, inputs.close
    with np.errstate(invalid="ignore", divide="ignore"):
        priced = (o > 0) & (h > 0) & (lo > 0) & (c > 0)
        bad = ~priced | (h < np.maximum(o, c)) | (lo > np.minimum(o, c))
        matched = np.abs(np.log(c / inputs.close_adj)) <= config.bar_match_tol
    no_row = np.isnan(o) & np.isnan(h) & np.isnan(lo) & np.isnan(c)
    bar = inputs.has_bar
    cause[bar] = RANGE_OK
    cause[bar & inputs.degenerate] = DEGENERATE
    cause[bar & ~no_row & bad] = BAD_RANGE
    cause[bar & (no_row | (~bad & ~matched))] = BAR_MISMATCH
    return Returns(r, x, valid, gap, screened, missing, zero, cause, reversal)


# ---------------------------------------------------------------------------------------
# The estimators over one security's sessions (methodology §5)
# ---------------------------------------------------------------------------------------


def _window_sum(values: FloatArray, n: int) -> FloatArray:
    """The sum over sessions i − n + 1 … i at each i; NaN before the window fits."""
    out = np.full(values.size, np.nan)
    if values.size >= n:
        out[n - 1 :] = sliding_window_view(values, n).sum(axis=1)
    return out


def _window_count(mask: BoolArray, n: int) -> FloatArray:
    return _window_sum(mask.astype(np.float64), n)


@dataclass(frozen=True)
class Estimate:
    """One estimate at every session: ``value`` (NaN when refused) and ``reason``
    (``None`` when a value exists)."""

    value: FloatArray
    reason: NDArray[np.object_]

    @staticmethod
    def empty(size: int) -> Estimate:
        return Estimate(np.full(size, np.nan), np.full(size, None, dtype=object))


def _refuse(est: Estimate, where: BoolArray, reason: RealizedRefusal) -> None:
    """Refuse at ``where`` unless already refused (the first reason tested stands)."""
    hit = where & (est.reason == None)  # noqa: E711 (an object array's elementwise test)
    est.reason[hit] = reason.value
    est.value[hit] = np.nan


def _valid_window(ret: Returns, n: int, config: RealizedConfig) -> tuple[FloatArray, Estimate]:
    """n_v over each window, and an estimate refused where the window is short."""
    n_v = _window_count(ret.valid, n)
    est = Estimate.empty(ret.valid.size)
    _refuse(est, np.isnan(n_v) | (n_v < min_valid(config, n)), RealizedRefusal.SHORT_HISTORY)
    return n_v, est


def close_to_close(ret: Returns, n: int, config: RealizedConfig = REALIZED_V1) -> Estimate:
    """σ̂²_CC = (1/n_v) ∑ x² over the window's valid one-session returns (§5.2)."""
    n_v, est = _valid_window(ret, n, config)
    sq = np.where(ret.valid, ret.x * ret.x, 0.0)
    ok = est.reason == None  # noqa: E711
    est.value[ok] = _window_sum(sq, n)[ok] / n_v[ok]
    return est


def semideviation(ret: Returns, n: int, config: RealizedConfig = REALIZED_V1) -> Estimate:
    """σ̂²_D = (1/n_v) ∑ min(x, 0)² over every valid return in the window (§5.5)."""
    n_v, est = _valid_window(ret, n, config)
    down = np.where(ret.valid, np.minimum(ret.x, 0.0), 0.0)
    ok = est.reason == None  # noqa: E711
    est.value[ok] = _window_sum(down * down, n)[ok] / n_v[ok]
    return est


def _range_window(
    ret: Returns, inputs: SessionInputs, n: int, config: RealizedConfig
) -> tuple[BoolArray, FloatArray, Estimate]:
    """The bars a range estimator uses, their count per window, and the refusals."""
    _, est = _valid_window(ret, n, config)
    degenerate = _window_count(inputs.has_bar & inputs.degenerate, n)
    _refuse(est, degenerate > config.range_degenerate_max_share * n, RealizedRefusal.NO_RANGE)
    use = ret.valid & np.isin(ret.range_cause, (RANGE_OK, DEGENERATE))
    n_r = _window_count(use, n)
    _refuse(est, n_r < min_valid(config, n), RealizedRefusal.NO_RANGE)
    return use, n_r, est


def parkinson(
    ret: Returns, inputs: SessionInputs, n: int, config: RealizedConfig = REALIZED_V1
) -> Estimate:
    """σ̂²_P = (1/(4 ln 2 · n_v)) ∑ (ln(H/L))² over the window's usable bars (§5.4)."""
    use, n_r, est = _range_window(ret, inputs, n, config)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.where(use, np.log(inputs.high / inputs.low), 0.0)
    ok = est.reason == None  # noqa: E711
    est.value[ok] = _window_sum(hl * hl, n)[ok] / (4.0 * math.log(2.0) * n_r[ok])
    return est


def yang_zhang(
    ret: Returns, inputs: SessionInputs, n: int, config: RealizedConfig = REALIZED_V1
) -> Estimate:
    """σ̂²_YZ = σ̂²_o + k σ̂²_c + (1 − k) σ̂²_RS over the window's usable bars (§5.4).

    o_s = r_s − c_s (the overnight term from the total return, §3.6), c_s = ln(C/O),
    u_s = ln(H/O), d_s = ln(L/O); σ̂²_o and σ̂²_c about their window means with divisor
    n_v − 1; σ̂²_RS = (1/n_v) ∑ [u(u − c) + d(d − c)]; k = (α − 1)/(α + (n_v+1)/(n_v−1)).
    """
    use, n_r, est = _range_window(ret, inputs, n, config)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(use, np.log(inputs.close / inputs.open), 0.0)
        u = np.where(use, np.log(inputs.high / inputs.open), 0.0)
        d = np.where(use, np.log(inputs.low / inputs.open), 0.0)
    o = np.where(use, ret.r - c, 0.0)
    ok = np.flatnonzero(est.reason == None)  # noqa: E711
    if ok.size == 0:
        return est
    nv = n_r[ok]
    rows = ok - (n - 1)  # each origin's row in the sliding windows
    mask = sliding_window_view(use, n)[rows]

    def sample_var(values: FloatArray) -> FloatArray:
        win = sliding_window_view(values, n)[rows]
        mean = win.sum(axis=1) / nv
        dev = np.where(mask, win - mean[:, None], 0.0)
        result: FloatArray = (dev * dev).sum(axis=1) / (nv - 1.0)
        return result

    var_o = sample_var(o)
    var_c = sample_var(c)
    rs_terms = u * (u - c) + d * (d - c)
    var_rs = sliding_window_view(rs_terms, n)[rows].sum(axis=1) / nv
    alpha = config.yz_alpha
    k = (alpha - 1.0) / (alpha + (nv + 1.0) / (nv - 1.0))
    est.value[ok] = var_o + k * var_c + (1.0 - k) * var_rs
    return est


def trailing(
    ret: Returns,
    inputs: SessionInputs,
    rho: FloatArray,
    anchors: IntArray,
    origins: IntArray,
) -> tuple[Estimate, Estimate]:
    """The trailing total and excess log returns at ``origins`` (§5.1).

    ``anchors[k]`` is the session of origin ``origins[k]``'s anchor, −1 if it precedes
    the read. Returns the two estimates, one value per origin.
    """
    total = Estimate.empty(origins.size)
    excess = Estimate.empty(origins.size)
    for k, (a, t) in enumerate(zip(anchors.tolist(), origins.tolist(), strict=True)):
        if a < 0:
            for est in (total, excess):
                est.reason[k] = RealizedRefusal.SHORT_HISTORY.value
            continue
        window = slice(a + 1, t + 1)
        bars = inputs.has_bar[window]
        if np.any(ret.screened[window]):
            reason: str | None = RealizedRefusal.SCREENED_RETURN.value
        elif np.any(np.isnan(ret.r[window][bars])):  # NULL (or a first bar: no return)
            reason = RealizedRefusal.RETURN_MISSING.value
        else:
            reason = None
        if reason is not None:
            total.reason[k] = excess.reason[k] = reason
            continue
        value = float(np.sum(ret.r[window][bars]))
        total.value[k] = value
        rf = rho[window]
        if np.any(np.isnan(rf)):
            excess.reason[k] = RealizedRefusal.RETURN_MISSING.value
        else:
            excess.value[k] = value - float(np.sum(rf))
    return total, excess


def longest_zero_run(ret: Returns, lo: int, hi: int) -> int:
    """The longest run of consecutive valid returns exactly zero among sessions ``lo`` …
    ``hi`` (§3.4), a run that starts before ``lo`` counted from ``lo``. A session
    without a valid zero return (no bar, a gap, a non-zero or screened return) ends a
    run. The fits refuse a window whose run exceeds ``stale_run_max`` (``stale_input``,
    §6.7); the realized estimates flag it (:func:`stale_flags`)."""
    if lo < 0 or hi < lo or hi >= ret.zero.size:
        raise InputError(f"longest_zero_run: sessions {lo}..{hi} are not in the returns")
    zero = ret.zero[lo : hi + 1].astype(np.int8)
    if not zero.any():
        return 0
    edges = np.diff(np.concatenate([[0], zero, [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(np.max(ends - starts))


def stale_flags(ret: Returns, n: int, config: RealizedConfig = REALIZED_V1) -> BoolArray:
    """Whether each window holds more than ``stale_run_max`` consecutive valid returns
    exactly zero (§3.4: the estimates are produced and flagged)."""
    size = ret.zero.size
    run = np.zeros(size, dtype=np.int64)
    for i in np.flatnonzero(ret.zero).tolist():
        run[i] = (int(run[i - 1]) if i > 0 else 0) + 1
    out = np.zeros(size, dtype=bool)
    if not np.any(run > config.stale_run_max):
        return out
    for i in range(n - 1, size):
        lo = i - n + 1
        # A run inside the window is clipped at its first session.
        clipped = np.minimum(run[lo : i + 1], np.arange(1, n + 1))
        out[i] = bool(np.any(clipped > config.stale_run_max))
    return out


def window_counts(ret: Returns, inputs: SessionInputs, n: int) -> dict[str, FloatArray]:
    """Every count of :data:`WINDOW_COUNTS` over each window of n sessions (NaN before
    the window fits the read)."""
    gap_sessions = np.where(ret.gap, inputs.spanned, 0).astype(np.float64)
    cause = ret.range_cause
    return {
        "valid": _window_count(ret.valid, n),
        "gap_returns": _window_count(ret.gap, n),
        "gap_sessions": _window_sum(gap_sessions, n),
        "screened": _window_count(ret.screened, n),
        "missing": _window_count(ret.missing, n),
        "degenerate": _window_count(inputs.has_bar & inputs.degenerate, n),
        "bad_range": _window_count(cause == BAD_RANGE, n),
        "bar_mismatch": _window_count(cause == BAR_MISMATCH, n),
        "range_bars": _window_count(ret.valid & np.isin(cause, (RANGE_OK, DEGENERATE)), n),
    }


# ---------------------------------------------------------------------------------------
# Aggregates (methodology §4.3): one return a session, no range
# ---------------------------------------------------------------------------------------


def aggregate_returns(
    total_return: FloatArray, rho: FloatArray, config: RealizedConfig = REALIZED_V1
) -> Returns:
    """An aggregate's returns (:mod:`norn.aggregates`), classified by the one rule.

    ``total_return`` is the aggregate's simple return on each session, NaN where it
    has none (no member); ``rho`` the session's ln(1 + ``rf_return``). Each return is a
    one-session return (a member's gap return enters on its reopening session, §3.3),
    and :func:`classify` decides validity as for a security, so a change to §3.2's rule
    reaches the aggregates too. Every session's range cause is :data:`AGGREGATE`:
    aggregates have no range (§4.3).
    """
    R = np.asarray(total_return, dtype=np.float64)
    size = R.size
    has_bar = ~np.isnan(R)
    nan = np.full(size, np.nan)
    inputs = SessionInputs(
        security_id=-1,
        has_bar=has_bar,
        total_return=R,
        spanned=has_bar.astype(np.int64),
        close_adj=nan,
        open=nan,
        high=nan,
        low=nan,
        close=nan,
        degenerate=np.zeros(size, dtype=bool),
        first_index=-1,
    )
    ret = classify(inputs, np.asarray(rho, dtype=np.float64), config)
    cause = np.where(has_bar, AGGREGATE, NO_BAR).astype(np.int8)
    return replace(ret, range_cause=cause)


def aggregate_estimates(ret: Returns, config: RealizedConfig = REALIZED_V1) -> dict[str, Estimate]:
    """The realized volatility estimates of an aggregate at every session (§4.3, §5).

    Close-to-close, the EWMA state and the semideviation as for a security; the range
    estimators (Parkinson, Yang–Zhang) refused ``no_range`` at every session, counted,
    never zero: an aggregate has no range. Trailing returns are the CMAs' (VM-A5).
    """
    size = ret.valid.size
    out: dict[str, Estimate] = {}
    for n in config.cc_vol_windows:
        out[f"cc_{n}"] = close_to_close(ret, n, config)
    path = ewma_path(ret.valid_x, config.ewma).variance
    ewma = Estimate(path.copy(), np.full(size, None, dtype=object))
    _refuse(ewma, np.isnan(path), RealizedRefusal.SHORT_HISTORY)
    out["ewma"] = ewma
    for n in config.range_vol_windows:
        for name in ("parkinson", "yang_zhang"):
            est = Estimate.empty(size)
            _refuse(est, np.ones(size, dtype=bool), RealizedRefusal.NO_RANGE)
            out[f"{name}_{n}"] = est
    for n in config.semidev_windows:
        out[f"semidev_{n}"] = semideviation(ret, n, config)
    return out


# ---------------------------------------------------------------------------------------
# Display forms (methodology §2.6)
# ---------------------------------------------------------------------------------------


def annualized_volatility(variance: float) -> float:
    """√(252 · σ²): a per-session variance shown as an annual volatility (§2.6)."""
    if not (math.isfinite(variance) and variance >= 0.0):
        raise ValueError(f"no volatility from a variance of {variance!r}")
    return math.sqrt(SESSIONS_PER_YEAR * variance)


def annualized_trailing_return(log_return: float, months: int) -> float:
    """exp(∑r · 12/m) − 1 for m ≥ 12; a return over less than a year is never
    annualized (§2.6, §5.1)."""
    if months < 12:
        raise ValueError(f"a {months}-month return is never annualized (methodology §2.6)")
    return math.expm1(log_return * 12.0 / months)


# ---------------------------------------------------------------------------------------
# The estimates over a batch of securities
# ---------------------------------------------------------------------------------------


@dataclass
class RealizedEstimates:
    """The realized estimates on every origin, with every refusal and window counted.

    ``values``: one row per origin and covered security (sorted by origin, then
    ``security_id``), one float64 column per estimate (:func:`estimates`), null when
    refused. ``refusals``: one row per refused value, with its reason. ``windows``:
    one row per origin, security and window length, with :data:`WINDOW_COUNTS` and the
    ``stale`` flag. ``coverage`` is the universe the estimates were computed over.
    """

    values: pa.Table
    refusals: pa.Table
    windows: pa.Table
    coverage: Coverage
    limitations: list[dict[str, str]]
    lineage: list[dict[str, Any]] = field(default_factory=list)

    @cached_property
    def _counts(self) -> dict[tuple[date, str, str], int]:
        out: dict[tuple[date, str, str], int] = {}
        for d, e, r in zip(
            self.refusals["origin"].to_pylist(),
            self.refusals["estimate"].to_pylist(),
            self.refusals["reason"].to_pylist(),
            strict=True,
        ):
            out[(d, e, r)] = out.get((d, e, r), 0) + 1
        return out

    def count(self, origin: date, estimate: str, reason: str) -> int:
        """How many securities ``estimate`` was refused for on ``origin``, for ``reason``."""
        return self._counts.get((origin, estimate, reason), 0)

    def totals(self) -> dict[tuple[str, str], int]:
        """Refusals by estimate and reason, summed over the origins, in sorted order."""
        out: dict[tuple[str, str], int] = {}
        for (_, e, r), c in self._counts.items():
            out[(e, r)] = out.get((e, r), 0) + c
        return dict(sorted(out.items()))

    def value(self, origin: date, security_id: int, estimate: str) -> float | None:
        """One estimate, or ``None`` when refused (or not covered: KeyError)."""
        t = self.values
        mask = pc.and_(
            pc.equal(t["origin"], pa.scalar(origin, pa.date32())),
            pc.equal(t["security_id"], security_id),
        )
        rows = t.filter(mask)[estimate].to_pylist()
        if len(rows) != 1:
            raise KeyError((origin, security_id))
        result: float | None = rows[0]
        return result

    def reason(self, origin: date, security_id: int, estimate: str) -> str | None:
        """Why an estimate was refused, or ``None`` if it has a value."""
        t = self.refusals
        mask = pc.and_(
            pc.and_(
                pc.equal(t["origin"], pa.scalar(origin, pa.date32())),
                pc.equal(t["security_id"], security_id),
            ),
            pc.equal(t["estimate"], estimate),
        )
        rows = t.filter(mask)["reason"].to_pylist()
        return str(rows[0]) if rows else None


def _check_configs(config: RealizedConfig, universe: UniverseConfig) -> None:
    """The universe must count the history each estimate needs, under the same screen."""
    problems = []
    if config.return_screen_upper != universe.return_screen_upper:
        problems.append("return_screen_upper differs between the universe and the estimates")
    missing = set(config.windows) - set(universe.realized_windows)
    if missing:
        problems.append(f"the universe counts no history for windows {sorted(missing)}")
    months = set(config.trailing_return_months) - set(universe.trailing_return_months)
    if months:
        problems.append(f"the universe counts no history for months {sorted(months)}")
    if problems:
        raise ValueError("realized: " + "; ".join(problems))


def realized(
    source: Source,
    start: date,
    end: date,
    config: RealizedConfig = REALIZED_V1,
    universe: UniverseConfig = UNIVERSE_V1,
    *,
    batch_size: int = READ_BATCH_SIZE,
) -> RealizedEstimates:
    """The realized estimates on every session from ``start`` to ``end``.

    Computes the coverage universe, then reads, for the covered securities, the prices
    and rates from the earliest first bar (not before ``realized_start``: the EWMA
    recursion starts there) and the bars over the longest window, ``batch_size``
    securities at a time (the performance budgets), and merges: nothing here depends on
    another security, so the result is the one a single read gives. Every lineage block
    is kept.
    """
    _check_configs(config, universe)
    if start < config.realized_start:
        raise InputError(
            f"realized estimates start on {config.realized_start} (realized_start): "
            f"no origin before it, asked for {start}"
        )
    cov = coverage(source, start, end, universe, batch_size=batch_size)
    ids = sorted({int(s) for s in cov.covered["security_id"].to_pylist()})
    if not ids:
        raise InputError(f"realized: no security is covered from {start} to {end}")
    meta = source.universe(start, end, ids)
    firsts = [d for d in meta.table["first_trade_date"].to_pylist() if d is not None]
    lo = max(config.realized_start, min([start, *firsts]))
    calendar = source.calendar(lo, end)
    sessions = sorted(
        {
            d
            for d, is_open in zip(
                calendar.table["date"].to_pylist(),
                calendar.table["is_open"].to_pylist(),
                strict=True,
            )
            if is_open
        }
    )
    if not sessions:
        raise InputError(f"realized: no XNYS session from {lo} to {end}")
    first_origin = bisect.bisect_left(sessions, start)
    bars_lo = sessions[max(0, first_origin - (max(config.windows) - 1))]
    rates = source.rates(sessions[0], end)
    lineage = [*cov.lineage, meta.lineage, calendar.lineage, rates.lineage]
    parts = []
    for batch in batches(ids, batch_size):
        prices = source.prices(sessions[0], end, batch)
        bars = source.bars(bars_lo, end, batch)
        wanted = pa.array(batch, pa.int64())
        mine = replace(
            cov, covered=cov.covered.filter(pc.is_in(cov.covered["security_id"], value_set=wanted))
        )
        parts.append(
            compute_realized(
                sessions=sessions,
                coverage=mine,
                universe=meta.table.filter(pc.is_in(meta.table["security_id"], value_set=wanted)),
                prices=prices.table,
                bars=bars.table,
                rates=rates.table,
                config=config,
            )
        )
        lineage += [prices.lineage, bars.lineage]
    result = merge_realized(parts, cov)
    result.lineage = lineage
    return result


def merge_realized(parts: Sequence[RealizedEstimates], coverage: Coverage) -> RealizedEstimates:
    """One result from computations over disjoint batches of the covered securities:
    each table re-sorted as :func:`compute_realized` sorts it, over ``coverage``."""
    if not parts:
        raise ValueError("nothing to merge")

    def joined(name: str, keys: Sequence[str]) -> pa.Table:
        tables = [getattr(p, name) for p in parts]
        if len(tables) == 1:
            return tables[0]
        order = [(k, "ascending") for k in keys]
        return pa.concat_tables(tables).sort_by(order).combine_chunks()

    return RealizedEstimates(
        values=joined("values", ("origin", "security_id")),
        refusals=joined("refusals", ("origin", "security_id", "estimate")),
        windows=joined("windows", ("origin", "security_id", "window")),
        coverage=coverage,
        limitations=list(coverage.limitations),
    )


def per_security(
    table: pa.Table, columns: Sequence[str], position: dict[date, int], read: str
) -> dict[int, dict[str, NDArray[Any]]]:
    """A read's rows grouped by security: session positions and the named columns."""
    sid = table["security_id"].to_numpy()
    idx = np.empty(len(sid), dtype=np.int64)
    for k, d in enumerate(table["trade_date"].to_pylist()):
        i = position.get(d)
        if i is None:
            raise InputError(
                f"the {read} read has a bar for security {int(sid[k])} on {d}, which is "
                "not an XNYS session",
                security_id=int(sid[k]),
            )
        idx[k] = i
    values = {c: np.array(table[c].to_pylist(), dtype=object) for c in columns}
    order = np.lexsort((idx, sid))
    out: dict[int, dict[str, NDArray[Any]]] = {}
    for part in np.split(order, np.flatnonzero(np.diff(sid[order])) + 1):
        if part.size == 0:
            continue
        if np.any(np.diff(idx[part]) == 0):
            raise InputError(f"the {read} read has two bars on one session for {sid[part[0]]}")
        out[int(sid[part[0]])] = {"idx": idx[part], **{c: values[c][part] for c in columns}}
    return out


def _floats(values: NDArray[Any]) -> FloatArray:
    """A column as float64, NaN where NULL."""
    return np.array([np.nan if v is None else v for v in values.tolist()], dtype=np.float64)


def session_inputs(
    security_id: int,
    size: int,
    price_rows: dict[str, NDArray[Any]] | None,
    bar_rows: dict[str, NDArray[Any]] | None,
    first_index: int,
) -> SessionInputs:
    """Align one security's prices and bars rows to ``size`` sessions."""
    has_bar = np.zeros(size, dtype=bool)
    total = np.full(size, np.nan)
    spanned = np.zeros(size, dtype=np.int64)
    close_adj = np.full(size, np.nan)
    if price_rows is not None:
        i = price_rows["idx"]
        has_bar[i] = True
        total[i] = _floats(price_rows["total_return"])
        spanned[i] = [0 if v is None else int(v) for v in price_rows["sessions_spanned"].tolist()]
        close_adj[i] = _floats(price_rows["close_adj"])
    ohlc = {k: np.full(size, np.nan) for k in ("open_adj", "high_adj", "low_adj", "close_adj")}
    degenerate = np.zeros(size, dtype=bool)
    if bar_rows is not None:
        i = bar_rows["idx"]
        if np.any(~has_bar[i]):
            raise InputError(
                f"security {security_id} has a panel_bars row without a panel_prices bar",
                security_id=security_id,
            )
        for k in ohlc:
            ohlc[k][i] = _floats(bar_rows[k])
        degenerate[i] = [bool(v) for v in bar_rows["ohlc_degenerate"].tolist()]
    return SessionInputs(
        security_id=security_id,
        has_bar=has_bar,
        total_return=total,
        spanned=spanned,
        close_adj=close_adj,
        open=ohlc["open_adj"],
        high=ohlc["high_adj"],
        low=ohlc["low_adj"],
        close=ohlc["close_adj"],
        degenerate=degenerate,
        first_index=first_index,
    )


def _requirements(config: RealizedConfig) -> tuple[str, ...]:
    """The Coverage requirements the estimates read."""
    return (
        *(f"trailing_{m}m" for m in config.trailing_return_months),
        *(f"realized_{n}" for n in config.windows),
        "ewma_har",
    )


def _at(est: Estimate, index: IntArray) -> Estimate:
    """An estimate over every session, taken at the origins' sessions."""
    return Estimate(est.value[index].copy(), est.reason[index].copy())


def _ranked(est: Estimate, short: BoolArray, *, fund: BoolArray | None = None) -> Estimate:
    """The reason that stands at each origin: a fund's ``no_range`` (range estimators),
    then Coverage's shortfall, then the estimator's own."""
    reason = est.reason.copy()
    reason[short] = RealizedRefusal.SHORT_HISTORY.value
    if fund is not None:
        reason[fund] = RealizedRefusal.NO_RANGE.value
    value = est.value.copy()
    value[reason != None] = np.nan  # noqa: E711
    return Estimate(value, reason)


def compute_realized(
    *,
    sessions: Sequence[date],
    coverage: Coverage,
    universe: pa.Table,
    prices: pa.Table,
    bars: pa.Table,
    rates: pa.Table,
    config: RealizedConfig = REALIZED_V1,
) -> RealizedEstimates:
    """:func:`realized` on reads already made.

    ``sessions`` are the open XNYS sessions from the first one read to the last
    origin; ``prices`` and ``rates`` cover them, and ``bars`` every window of every
    origin (a later start is refused: its sessions would count as mismatched bars).
    """
    cal = np.array(sessions, dtype="datetime64[D]")
    position = {d: i for i, d in enumerate(sessions)}
    size = len(sessions)
    names = estimates(config)

    rho = np.full(size, np.nan)
    for d, rf in zip(rates["date"].to_pylist(), rates["rf_return"].to_pylist(), strict=True):
        i = position.get(d)
        if i is not None and rf is not None:
            rho[i] = math.log1p(rf)

    price_rows = per_security(
        prices, ("total_return", "sessions_spanned", "close_adj"), position, "prices"
    )
    bar_lo = bars["trade_date"].to_pylist()
    bar_start = position[min(bar_lo)] if bar_lo else size
    bar_rows = per_security(
        bars,
        ("open_adj", "high_adj", "low_adj", "close_adj", "ohlc_degenerate"),
        position,
        "bars",
    )
    firsts = {
        int(s): d
        for s, d in zip(
            universe["security_id"].to_pylist(),
            universe["first_trade_date"].to_pylist(),
            strict=True,
        )
    }

    cov = coverage.covered
    cov_sid = cov["security_id"].to_numpy()
    cov_origin = cov["origin"].to_numpy().astype("datetime64[D]")
    cov_type = np.array(cov["instrument_type"].to_pylist(), dtype=object)
    eligible = {
        name: cov[name].to_numpy(zero_copy_only=False)
        for name in cov.column_names
        if name.startswith("eligible_")
    }
    if bar_lo and cov.num_rows:
        needed = int(np.searchsorted(cal, cov_origin.min())) - (max(config.windows) - 1)
        if bar_start > max(0, needed):
            raise InputError(
                f"the bars read starts on {min(bar_lo)}: after the first session of the "
                "earliest origin's longest window, whose bars would count as mismatched"
            )
    anchor_dates = {
        m: np.array([minus_months(d.item(), m) for d in cov_origin], dtype="datetime64[D]")
        for m in config.trailing_return_months
    }

    out_values: dict[str, list[FloatArray]] = {name: [] for name in names}
    out_origin: list[NDArray[Any]] = []
    out_sid: list[IntArray] = []
    refusals: list[tuple[np.datetime64, int, str, str]] = []
    window_rows: dict[str, list[NDArray[Any]]] = {
        k: [] for k in ("origin", "security_id", "window", *WINDOW_COUNTS, "stale")
    }

    for sid in sorted(set(cov_sid.tolist())):
        rows = np.flatnonzero(cov_sid == sid)
        origin_idx = np.searchsorted(cal, cov_origin[rows])
        if np.any(origin_idx >= size) or np.any(cal[origin_idx] != cov_origin[rows]):
            raise InputError(f"security {sid}: a covered origin is not a session read")
        first = firsts.get(sid)
        inputs = session_inputs(
            sid,
            size,
            price_rows.get(sid),
            bar_rows.get(sid),
            position.get(first, -1) if first is not None else -1,
        )
        ret = classify(inputs, rho, config)
        fund = cov_type[rows] == FUND
        short = {r: ~eligible[f"eligible_{r}"][rows].astype(bool) for r in _requirements(config)}
        values: dict[str, Estimate] = {}
        for m in config.trailing_return_months:
            anchors = np.searchsorted(cal, anchor_dates[m][rows], side="right") - 1
            total, excess = trailing(ret, inputs, rho, anchors, origin_idx)
            values[f"trailing_total_{m}m"] = _ranked(total, short[f"trailing_{m}m"])
            values[f"trailing_excess_{m}m"] = _ranked(excess, short[f"trailing_{m}m"])
        for n in config.cc_vol_windows:
            est = _at(close_to_close(ret, n, config), origin_idx)
            values[f"cc_{n}"] = _ranked(est, short[f"realized_{n}"])
        path = ewma_path(ret.valid_x, config.ewma).variance
        ewma = Estimate(path.copy(), np.full(size, None, dtype=object))
        _refuse(ewma, np.isnan(path), RealizedRefusal.SHORT_HISTORY)
        values["ewma"] = _ranked(_at(ewma, origin_idx), short["ewma_har"])
        for n in config.range_vol_windows:
            for name, fn in (("parkinson", parkinson), ("yang_zhang", yang_zhang)):
                est = _at(fn(ret, inputs, n, config), origin_idx)
                values[f"{name}_{n}"] = _ranked(est, short[f"realized_{n}"], fund=fund)
        for n in config.semidev_windows:
            est = _at(semideviation(ret, n, config), origin_idx)
            values[f"semidev_{n}"] = _ranked(est, short[f"realized_{n}"])

        origins = cal[origin_idx]
        out_origin.append(origins)
        out_sid.append(np.full(rows.size, sid, dtype=np.int64))
        for name in names:
            est = values[name]
            out_values[name].append(est.value)
            for k in np.flatnonzero(est.reason != None):  # noqa: E711
                refusals.append((origins[k], sid, name, str(est.reason[k])))

        for n in config.windows:
            counts = window_counts(ret, inputs, n)
            stale = stale_flags(ret, n, config)
            window_rows["origin"].append(origins)
            window_rows["security_id"].append(np.full(rows.size, sid, dtype=np.int64))
            window_rows["window"].append(np.full(rows.size, n, dtype=np.int32))
            for key in WINDOW_COUNTS:
                window_rows[key].append(counts[key][origin_idx])
            window_rows["stale"].append(stale[origin_idx])

    return RealizedEstimates(
        values=_values_table(out_origin, out_sid, out_values, names),
        refusals=_refusals_table(refusals),
        windows=_windows_table(window_rows),
        coverage=coverage,
        limitations=list(coverage.limitations),
    )


def _values_table(
    origins: list[NDArray[Any]],
    sids: list[IntArray],
    values: dict[str, list[FloatArray]],
    names: Sequence[str],
) -> pa.Table:
    origin = np.concatenate(origins) if origins else np.array([], dtype="datetime64[D]")
    sid = np.concatenate(sids) if sids else np.array([], dtype=np.int64)
    order = np.lexsort((sid, origin))
    fields: dict[str, pa.Array] = {
        "origin": pa.array(origin[order], pa.date32()),
        "security_id": pa.array(sid[order], pa.int64()),
    }
    for name in names:
        column = np.concatenate(values[name]) if values[name] else np.array([], np.float64)
        column = column[order]
        fields[name] = pa.array(column, pa.float64(), mask=np.isnan(column))
    return pa.table(fields)


def _refusals_table(rows: list[tuple[np.datetime64, int, str, str]]) -> pa.Table:
    rows = sorted(rows, key=lambda r: (r[0], r[1], r[2]))
    return pa.table(
        {
            "origin": pa.array(np.array([r[0] for r in rows], "datetime64[D]"), pa.date32()),
            "security_id": pa.array([r[1] for r in rows], pa.int64()),
            "estimate": pa.array([r[2] for r in rows], pa.string()),
            "reason": pa.array([r[3] for r in rows], pa.string()),
        }
    )


def _windows_table(rows: dict[str, list[NDArray[Any]]]) -> pa.Table:
    def cat(key: str, dtype: Any) -> NDArray[Any]:
        return np.concatenate(rows[key]) if rows[key] else np.array([], dtype=dtype)

    origin = cat("origin", "datetime64[D]")
    sid = cat("security_id", np.int64)
    window = cat("window", np.int32)
    order = np.lexsort((window, sid, origin))
    fields: dict[str, pa.Array] = {
        "origin": pa.array(origin[order], pa.date32()),
        "security_id": pa.array(sid[order], pa.int64()),
        "window": pa.array(window[order], pa.int32()),
    }
    for key in WINDOW_COUNTS:
        column = cat(key, np.float64)[order]
        known = ~np.isnan(column)
        fields[key] = pa.array(np.where(known, column, 0).astype(np.int32), pa.int32(), mask=~known)
    fields["stale"] = pa.array(cat("stale", bool)[order], pa.bool_())
    return pa.table(fields)


def realized_targets() -> NoReturn:
    """Planned: realized targets at maturity (VM-A8, norn#31)."""
    planned("VM-A8", "Realized targets at maturity", 31)
