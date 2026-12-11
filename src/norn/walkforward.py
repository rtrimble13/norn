"""The walk-forward driver: origins, the refit schedule, the rolling window and the
fallback rule (ADR 0005 decisions 1-6 and 9; methodology §6.7-§6.9).

**Origins** (ADR 0005 decisions 1-2; §2.4). Every XNYS session in the run is a daily
origin, for the volatility state of every model: EWMA, GARCH-t and GJR-skew-t store
σ²_{t+1|t}, HAR its 1-, 5- and 21-session values. A **month-end** is the month's last
XNYS session, read from the calendar (the published schedule, known in advance); the
stored horizons of 63 sessions and more are produced on month-end origins only. Above
``blend_start_h`` (63) HAR's value is the regression's V_HAR(h) blended toward V̄
(§6.6), and a row served from the EWMA state is capped and blended as a challenger's
(φ = 1, so φ_d = ``phi_cap``).

**V̄** (§6.10; A4-15). The long-run anchor is set at each month-end from the fit
window and shrunk toward the size bucket's median, so it is computed across the cross
section, before the walk, by :func:`long_run_anchors` over every bucket member (not only
the securities walked), and handed to each security in :attr:`SeriesInputs.anchors`.
The walk recomputes the security's own moments from its own window and refuses (exit 4)
any difference. Every month-end refit in the run records its anchor in ``anchors``,
accepted or not: it is what the GARCH families' horizons above 63 are derived from on
read (``long_run_var_shrunk``, fafnir ADR 0038). A month-end with no V̄ (its refusal
named) has no HAR value above 63, absent and counted.

**Refits** (decision 3; §6.9). GARCH-t, GJR-skew-t and HAR are refitted on each
month-end t_m, on the most recent ``fit_window_max`` (2,520) sessions ending at t_m
(:func:`fit_window`); GARCH needs ``history_min_garch`` (504) valid returns in it. The
fit serves t_m itself and records ``training_start`` and ``training_end`` = t_m.
Between refits the daily filter with fixed parameters advances the GARCH state one
session at a time (:func:`norn.volatility.garch.advance`), and HAR's values are
computed from the held coefficients and the measure up to the origin. A forecast at t
uses the latest refit on or before t; under the fallback's step 1, the latest
*accepted* one.

**The fallback rule** (decision 6; §6.7), for a refit that is not accepted:

1. the last accepted parameters, if at most ``fallback_max_age_months`` old
   (:func:`fallback_age_months`: calendar months from their ``training_end`` to the
   refit), are carried forward and the filter continues with them;
2. otherwise the EWMA state serves, under the challenger's series (HAR: h·σ²);
3. when there is no EWMA state (fewer than ``ewma_seed_n`` valid returns, or short of
   Coverage's ``history_min_ewma_har``) or it is non-finite, the row is absent and
   counted.

Rows under step 1 or 2 carry ``fallback``, the code of the refusal behind them
(``fallback_reason``, :class:`~norn.errors.FallbackReason`) and a reason string
(``fallback_detail``). HAR's own cases (§6.8): ``singular_design`` at a refit takes
steps 1-2; ``nonpositive_forecast`` at an origin goes straight to step 2 for that
origin and horizon; ``short_history`` (too few returns or rows) gives no value; at a
daily origin ``no_range`` and ``lags_missing`` give no value, absent and counted under
their codes. That ``lags_missing`` is not served from the EWMA state is the most
conservative reading, built at A4-10 for the owner to confirm (ADR 0005, A4-10
amendment); no fallback code is added for it.

**Errors.** :class:`~norn.errors.UnknownFitFailure`, or any other exception a fit
raises, propagates (exit 1): it is never caught and never mapped to a reason code.
:func:`check_integrity` refuses rows with ``training_end`` after their origin, or with
a fallback code outside the closed list (exit 4); the driver applies it to its own
output, and the writer (VM-A6) applies it again.

**Chunks** (decision 9). A run over [a, m] hands its final :class:`WalkForwardState`
(each security's EWMA state, GARCH filter state and last accepted parameters with
their ``training_end``, and HAR's coefficients) to a run over (m, b]; the two agree with
one run over [a, b] exactly. A run without a state for a security starts it cold: the
EWMA recursion from the security's first bar or ``realized_start``, and the refits of
the ``fallback_max_age_months`` month-ends before the first origin's, so that the
first origins see the parameters a longer run would have (§6.9: earlier fits only
supply state). Inputs that cannot support that, or a refit window, are refused (exit
3) rather than computed short.

**Output.** Plain pyarrow tables, sorted: ``rows`` by (origin, security, model,
horizon); ``absent`` (the counted rows that have no value), ``refits`` (every refit of
the run's month-ends, accepted or not), ``params`` and ``har_coefficients`` (every
accepted parameter set a row uses or the run fitted). Nothing is written to disk: the
artifact and the persisted state are VM-A6's. Memory is bounded by the batch of
securities and the chunk: one security is walked at a time, over the window plus the
chunk; work is never parallel over dates.
"""

from __future__ import annotations

import bisect
import calendar as _calendar
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import date, timedelta
from enum import StrEnum
from functools import cached_property
from typing import Any, TypeVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from norn import aggregates as AG
from norn.data import READ_BATCH_SIZE, Source, batches
from norn.errors import (
    FallbackReason,
    HarRefusal,
    InputError,
    OutputInvariantError,
    UnknownFitFailure,
)
from norn.model import WALK_FORWARD_V1, WalkForwardConfig
from norn.realized import (
    Returns,
    SessionInputs,
    classify,
    longest_zero_run,
    per_security,
    session_inputs,
)
from norn.universe import FUND, Coverage, compute_coverage, types_by_session
from norn.volatility import garch
from norn.volatility import har as H
from norn.volatility import longrun as LR
from norn.volatility.ewma import INITIAL, EwmaState, ewma_path

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


class Model(StrEnum):
    """The volatility series a walk-forward row belongs to (methodology §6.1)."""

    EWMA = "ewma"
    GARCH_T = garch.Family.GARCH_T.value
    GJR_SKEWT = garch.Family.GJR_SKEWT.value
    HAR = "har"


class Regime(StrEnum):
    """What serves a challenger between two refits."""

    FITTED = "fitted"  # the latest refit was accepted
    CARRIED = "carried"  # fallback step 1: the last accepted parameters, carried forward
    EWMA = "ewma"  # fallback step 2: the EWMA state, flagged
    ABSENT = "absent"  # HAR's short_history (§6.8): no value, counted


#: The codes a fallback row may carry: ADR 0005's closed list.
FALLBACK_CODES = frozenset(r.value for r in FallbackReason)
#: The codes an absent row may be counted under: the fallback codes and HAR's own.
ABSENT_CODES = FALLBACK_CODES | frozenset(r.value for r in HarRefusal)


# ---------------------------------------------------------------------------------------
# The calendar, origins and the rolling window
# ---------------------------------------------------------------------------------------


def _last_day(day: date) -> date:
    return date(day.year, day.month, _calendar.monthrange(day.year, day.month)[1])


@dataclass(frozen=True)
class Calendar:
    """XNYS sessions, strictly increasing, and the day through which the schedule is
    complete. A session is a month-end when the next session falls in a later month;
    the last session is one only if the schedule is known through its month's end."""

    sessions: tuple[date, ...]
    known_through: date

    def __post_init__(self) -> None:
        s = self.sessions
        if not s:
            raise InputError("the calendar has no session")
        if any(b <= a for a, b in zip(s, s[1:], strict=False)):
            raise InputError("calendar sessions must be strictly increasing")
        if s[-1] > self.known_through:
            raise InputError("a calendar session lies after the day it is known through")

    @cached_property
    def days(self) -> NDArray[np.datetime64]:
        """The sessions as datetime64[D]."""
        return np.array(self.sessions, dtype="datetime64[D]")

    @cached_property
    def month_end(self) -> NDArray[np.int8]:
        """1 on a month-end, 0 on another session, -1 where the schedule does not tell."""
        s = self.sessions
        out = np.zeros(len(s), dtype=np.int8)
        for i in range(len(s) - 1):
            if (s[i + 1].year, s[i + 1].month) != (s[i].year, s[i].month):
                out[i] = 1
        out[-1] = 1 if self.known_through >= _last_day(s[-1]) else -1
        return out

    def index(self, day: date) -> int:
        """The position of the session ``day``; refused if it is not a session."""
        i = bisect.bisect_left(self.sessions, day)
        if i == len(self.sessions) or self.sessions[i] != day:
            raise InputError(f"{day} is not a session of the calendar")
        return i


def month_ends(calendar: Calendar, start: date, end: date) -> tuple[date, ...]:
    """The month-ends from ``start`` to ``end``: each month's last XNYS session (§2.4).

    Refused (exit 3) when the schedule does not reach far enough to tell whether a
    session in the range is its month's last.
    """
    lo = bisect.bisect_left(calendar.sessions, start)
    hi = bisect.bisect_right(calendar.sessions, end)
    flags = calendar.month_end[lo:hi]
    if np.any(flags < 0):
        raise InputError(
            f"the calendar is known through {calendar.known_through}: it cannot tell "
            f"whether {calendar.sessions[hi - 1]} is its month's last session",
            known_through=calendar.known_through.isoformat(),
        )
    return tuple(calendar.sessions[lo + int(k)] for k in np.flatnonzero(flags == 1))


@dataclass(frozen=True)
class Origins:
    """A run's origins: every session (``daily``, the state) and the month-ends among
    them (``month_end``: the refits, and the stored horizons of 63 sessions and more)."""

    daily: tuple[date, ...]
    month_end: tuple[date, ...]


def origins(calendar: Calendar, start: date, end: date) -> Origins:
    """The daily and month-end origins from ``start`` to ``end`` (ADR 0005 decisions 1-3)."""
    if end < start:
        raise InputError(f"the run ends on {end}, before it starts on {start}")
    lo = bisect.bisect_left(calendar.sessions, start)
    hi = bisect.bisect_right(calendar.sessions, end)
    if lo == hi:
        raise InputError(f"no XNYS session from {start} to {end}")
    return Origins(calendar.sessions[lo:hi], month_ends(calendar, start, end))


def refit_dates(calendar: Calendar, start: date, end: date) -> tuple[date, ...]:
    """The sessions on which GARCH-t, GJR-skew-t and HAR are refitted: the month-ends."""
    return origins(calendar, start, end).month_end


def fit_window(
    calendar: Calendar, refit: date, config: WalkForwardConfig = WALK_FORWARD_V1
) -> tuple[date, date]:
    """The first and last sessions of the rolling window a refit on ``refit`` sees: the
    most recent ``fit_window_max`` sessions ending at it (§6.9), fewer only where the
    calendar starts later."""
    i = calendar.index(refit)
    return calendar.sessions[max(0, i - config.garch.fit_window_max + 1)], refit


def fallback_age_months(training_end: date, refit: date) -> int:
    """The age of a parameter set at a refit, in calendar months from the month of its
    ``training_end`` to the month of the refit: 1 at the next month-end (§6.7)."""
    return (refit.year - training_end.year) * 12 + refit.month - training_end.month


def may_carry(training_end: date, refit: date, config: WalkForwardConfig = WALK_FORWARD_V1) -> bool:
    """Fallback step 1's test: parameters at most ``fallback_max_age_months`` old."""
    age = fallback_age_months(training_end, refit)
    if age < 0:
        raise OutputInvariantError(
            f"parameters with training_end {training_end} cannot serve a refit on {refit}"
        )
    return age <= config.fallback_max_age_months


# ---------------------------------------------------------------------------------------
# Inputs and the state handed from one run to the next
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesInputs:
    """One security on the run's calendar, one value per session.

    ``returns`` is its :class:`~norn.realized.Returns` (the one validity rule, §3.2);
    ``bars`` its :class:`~norn.realized.SessionInputs` (``None`` for an aggregate);
    ``fund`` whether its instrument type is a fund on each session (HAR's proxy, §6.8);
    ``covered`` the sessions on which it is in the coverage universe (it gets rows only
    there); ``ewma_eligible`` Coverage's ``history_min_ewma_har`` on each session.
    ``first_index`` is its first bar's session, or -1 if that precedes the calendar.
    ``anchors`` is V̄ (or its refusal) at each month-end of the run, from the cross
    section (:func:`long_run_anchors`); a walk with a month-end refit needs it.
    """

    security_id: int
    returns: Returns
    bars: SessionInputs | None
    fund: BoolArray
    covered: BoolArray
    ewma_eligible: BoolArray
    first_index: int
    aggregate: bool = False
    anchors: Mapping[date, LR.AnchorResult] | None = None

    def __post_init__(self) -> None:
        n = self.returns.valid.size
        for name in ("fund", "covered", "ewma_eligible"):
            a = getattr(self, name)
            if a.shape != (n,) or a.dtype != np.bool_:
                raise InputError(f"security {self.security_id}: {name} must be one bool a session")
        if self.bars is not None and self.bars.has_bar.size != n:
            raise InputError(f"security {self.security_id}: bars must be one value a session")
        if self.bars is None and not self.aggregate:
            raise InputError(f"security {self.security_id}: a security's HAR measure needs bars")


@dataclass(frozen=True)
class GarchState:
    """One GARCH family's state at the close of a session.

    ``last_accepted`` is the latest accepted refit, whatever serves now; under
    :attr:`Regime.FITTED` and :attr:`Regime.CARRIED` its parameters are in force and
    ``variance`` is σ²_{t+1|t} filtered with them. ``reason`` and ``detail`` name the
    refusal behind a fallback regime.
    """

    regime: Regime
    last_accepted: garch.AcceptedFit | None
    variance: float | None
    reason: FallbackReason | None
    detail: str | None

    def __post_init__(self) -> None:
        if self.regime is Regime.ABSENT:
            raise ValueError("a GARCH family is never absent by regime: it falls back")
        serving = self.regime in (Regime.FITTED, Regime.CARRIED)
        if serving and (self.last_accepted is None or self.variance is None):
            raise ValueError(f"GARCH regime {self.regime} needs parameters and a variance")
        if not serving and self.variance is not None:
            raise ValueError("the EWMA regime holds no GARCH variance")
        if (self.regime is Regime.FITTED) != (self.reason is None):
            raise ValueError("a fallback regime carries its reason, and only it")


@dataclass(frozen=True)
class HarState:
    """HAR's state at one horizon: ``last_accepted`` is the latest refit whose
    regression at the horizon was accepted; it serves under FITTED and CARRIED."""

    regime: Regime
    last_accepted: H.HarFit | None
    reason: str | None
    detail: str | None

    def __post_init__(self) -> None:
        if self.regime in (Regime.FITTED, Regime.CARRIED) and self.last_accepted is None:
            raise ValueError(f"HAR regime {self.regime} needs an accepted fit")
        if (self.regime is Regime.FITTED) != (self.reason is None):
            raise ValueError("a HAR regime other than FITTED carries its reason, and only it")


@dataclass(frozen=True)
class SeriesState:
    """One security's state at the close of a run: the EWMA state, each GARCH family's
    filter state and last accepted parameters, and HAR's coefficients by horizon."""

    ewma: EwmaState
    garch: Mapping[garch.Family, GarchState]
    har: Mapping[int, HarState]


@dataclass(frozen=True)
class WalkForwardState:
    """What a run hands the next (ADR 0005 decision 9): every security's state at the
    close of ``as_of``, the run's last session. The next run starts on the session after
    it. Persisting it is VM-A6's; this is the in-memory handoff."""

    as_of: date
    series: Mapping[int, SeriesState]


_COLD_DETAIL = "no refit with data on or before the origin"
_COLD_GARCH = GarchState(Regime.EWMA, None, None, FallbackReason.SHORT_HISTORY, _COLD_DETAIL)
_COLD_HAR = HarState(Regime.ABSENT, None, HarRefusal.SHORT_HISTORY.value, _COLD_DETAIL)


# ---------------------------------------------------------------------------------------
# The output
# ---------------------------------------------------------------------------------------

#: One served value per row: σ²_{t+1|t} for EWMA and GARCH (horizon 1); for HAR the
#: cumulative variance over h sessions, V_HAR(h), blended toward V̄ above 63 (§6.6).
ROWS_SCHEMA = pa.schema(
    [
        ("origin", pa.date32()),
        ("security_id", pa.int64()),
        ("model", pa.string()),
        ("horizon", pa.int32()),
        ("value", pa.float64()),
        ("fallback", pa.bool_()),
        ("fallback_step", pa.int8()),
        ("fallback_reason", pa.string()),
        ("fallback_detail", pa.string()),
        ("training_start", pa.date32()),
        ("training_end", pa.date32()),
    ]
)
ABSENT_SCHEMA = pa.schema(
    [
        ("origin", pa.date32()),
        ("security_id", pa.int64()),
        ("model", pa.string()),
        ("horizon", pa.int32()),
        ("reason", pa.string()),
        ("detail", pa.string()),
        ("fallback_step", pa.int8()),
    ]
)
REFITS_SCHEMA = pa.schema(
    [
        ("refit", pa.date32()),
        ("security_id", pa.int64()),
        ("model", pa.string()),
        ("horizon", pa.int32()),
        ("accepted", pa.bool_()),
        ("reason", pa.string()),
        ("detail", pa.string()),
        ("n_obs", pa.int32()),
        ("training_start", pa.date32()),
        ("training_end", pa.date32()),
    ]
)
_PARAM_COLUMNS = (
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
)
PARAMS_SCHEMA = pa.schema(
    [
        ("security_id", pa.int64()),
        ("model", pa.string()),
        ("training_start", pa.date32()),
        ("training_end", pa.date32()),
        ("n_obs", pa.int32()),
        ("loglik", pa.float64()),
        *((c, pa.float64()) for c in _PARAM_COLUMNS),
    ]
)
HAR_COEFFICIENTS_SCHEMA = pa.schema(
    [
        ("security_id", pa.int64()),
        ("horizon", pa.int32()),
        ("training_start", pa.date32()),
        ("training_end", pa.date32()),
        ("proxy", pa.string()),
        ("proxy_reason", pa.string()),
        ("n_rows", pa.int32()),
        ("condition", pa.float64()),
        ("b0", pa.float64()),
        ("b_d", pa.float64()),
        ("b_w", pa.float64()),
        ("b_m", pa.float64()),
    ]
)

#: V̄ at each month-end refit of the run (§6.10), or why there is none.
ANCHORS_SCHEMA = pa.schema(
    [
        ("security_id", pa.int64()),
        ("month_end", pa.date32()),
        ("long_run_var_shrunk", pa.float64()),
        ("own_variance", pa.float64()),
        ("kurtosis", pa.float64()),
        ("sampling_variance", pa.float64()),
        ("bucket", pa.int32()),
        ("n_peers", pa.int32()),
        ("peer_variance", pa.float64()),
        ("tau2", pa.float64()),
        ("intensity", pa.float64()),
        ("no_peer", pa.bool_()),
        ("reason", pa.string()),
        ("detail", pa.string()),
        ("n_obs", pa.int32()),
        ("training_start", pa.date32()),
        ("training_end", pa.date32()),
    ]
)

_SORT = {
    "rows": ("origin", "security_id", "model", "horizon"),
    "absent": ("origin", "security_id", "model", "horizon"),
    "refits": ("refit", "security_id", "model", "horizon"),
    "params": ("security_id", "model", "training_end"),
    "har_coefficients": ("security_id", "horizon", "training_end"),
    "anchors": ("security_id", "month_end"),
}


def _sorted(table: pa.Table, keys: Sequence[str]) -> pa.Table:
    return table.take(pc.sort_indices(table, [(k, "ascending") for k in keys]))


@dataclass(frozen=True)
class WalkForwardResult:
    """A run's output, every table sorted (see the module's docstring)."""

    origins: Origins
    rows: pa.Table
    absent: pa.Table
    refits: pa.Table
    params: pa.Table
    har_coefficients: pa.Table
    anchors: pa.Table
    state: WalkForwardState
    #: securities in the starting state that the run was not given: their state ends here
    dropped: tuple[int, ...] = ()
    lineage: tuple[dict[str, Any], ...] = ()

    def absent_counts(self) -> dict[tuple[str, str], int]:
        """Absent rows by model and reason, summed over origins, in sorted order."""
        return _counts(self.absent, "reason")

    def fallback_counts(self) -> dict[tuple[str, str], int]:
        """Fallback rows by model and reason, summed over origins, in sorted order."""
        rows = self.rows.filter(self.rows["fallback"])
        return _counts(rows, "fallback_reason")


def _counts(table: pa.Table, column: str) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = {}
    for m, r in zip(table["model"].to_pylist(), table[column].to_pylist(), strict=True):
        out[(m, r)] = out.get((m, r), 0) + 1
    return dict(sorted(out.items()))


class _Buffers:
    """Rows collected for one security, as columns."""

    def __init__(self) -> None:
        self.rows: dict[str, list[Any]] = {f.name: [] for f in ROWS_SCHEMA}
        self.absent: dict[str, list[Any]] = {f.name: [] for f in ABSENT_SCHEMA}
        self.refits: dict[str, list[Any]] = {f.name: [] for f in REFITS_SCHEMA}
        self.params: dict[tuple[str, date], garch.AcceptedFit] = {}
        self.coefficients: dict[tuple[int, date], H.HarFit] = {}
        self.anchors: dict[str, list[Any]] = {f.name: [] for f in ANCHORS_SCHEMA}

    def anchor(self, got: LR.AnchorResult) -> None:
        a = self.anchors
        a["security_id"].append(got.security_id)
        a["month_end"].append(got.month_end)
        values: tuple[Any, ...]
        if isinstance(got, LR.Anchor):
            o = got.own
            values = (
                got.variance, o.variance, o.kurtosis, o.sampling_variance, got.bucket,
                got.n_peers, got.peer_variance, got.tau2, got.intensity, got.no_peer, None,
                None, o.n_obs, o.training_start, o.training_end,
            )  # fmt: skip
        else:
            values = (
                None, None, None, None, None, None, None, None, None, None, got.reason.value,
                got.detail, got.n_obs, got.training_start, got.training_end,
            )  # fmt: skip
        for name, v in zip(ANCHORS_SCHEMA.names[2:], values, strict=True):
            a[name].append(v)

    def row(
        self,
        origin: date,
        sid: int,
        model: Model,
        horizon: int,
        value: float,
        step: int | None,
        reason: str | None,
        detail: str | None,
        training: tuple[date | None, date | None],
    ) -> None:
        r = self.rows
        r["origin"].append(origin)
        r["security_id"].append(sid)
        r["model"].append(model.value)
        r["horizon"].append(horizon)
        r["value"].append(value)
        r["fallback"].append(step is not None)
        r["fallback_step"].append(step)
        r["fallback_reason"].append(reason)
        r["fallback_detail"].append(detail)
        r["training_start"].append(training[0])
        r["training_end"].append(training[1])

    def absent_row(
        self,
        origin: date,
        sid: int,
        model: Model,
        horizon: int,
        reason: str,
        detail: str,
        step: int | None,
    ) -> None:
        a = self.absent
        a["origin"].append(origin)
        a["security_id"].append(sid)
        a["model"].append(model.value)
        a["horizon"].append(horizon)
        a["reason"].append(reason)
        a["detail"].append(detail)
        a["fallback_step"].append(step)

    def refit(
        self,
        day: date,
        sid: int,
        model: Model,
        horizon: int | None,
        reason: str | None,
        detail: str | None,
        n_obs: int,
        training: tuple[date | None, date | None],
    ) -> None:
        f = self.refits
        f["refit"].append(day)
        f["security_id"].append(sid)
        f["model"].append(model.value)
        f["horizon"].append(horizon)
        f["accepted"].append(reason is None)
        f["reason"].append(reason)
        f["detail"].append(detail)
        f["n_obs"].append(n_obs)
        f["training_start"].append(training[0])
        f["training_end"].append(training[1])

    def tables(self, sid: int) -> dict[str, pa.Table]:
        params: dict[str, list[Any]] = {f.name: [] for f in PARAMS_SCHEMA}
        for (model, _), fit in sorted(self.params.items()):
            named = fit.contract_params()
            params["security_id"].append(sid)
            params["model"].append(model)
            params["training_start"].append(fit.training_start)
            params["training_end"].append(fit.training_end)
            params["n_obs"].append(fit.n_obs)
            params["loglik"].append(fit.loglik)
            for c in _PARAM_COLUMNS:
                params[c].append(named[c])
        coef: dict[str, list[Any]] = {f.name: [] for f in HAR_COEFFICIENTS_SCHEMA}
        for (h, _), hf in sorted(self.coefficients.items()):
            reg = hf.regression(h)
            assert reg.coefficients is not None
            coef["security_id"].append(sid)
            coef["horizon"].append(h)
            coef["training_start"].append(hf.training_start)
            coef["training_end"].append(hf.training_end)
            coef["proxy"].append(hf.proxy.value)
            coef["proxy_reason"].append(None if hf.proxy_reason is None else hf.proxy_reason.value)
            coef["n_rows"].append(reg.n_rows)
            coef["condition"].append(reg.condition)
            b = reg.coefficients
            for name, v in (("b0", b.b0), ("b_d", b.b_d), ("b_w", b.b_w), ("b_m", b.b_m)):
                coef[name].append(v)
        return {
            "rows": pa.table(self.rows, schema=ROWS_SCHEMA),
            "absent": pa.table(self.absent, schema=ABSENT_SCHEMA),
            "refits": pa.table(self.refits, schema=REFITS_SCHEMA),
            "params": pa.table(params, schema=PARAMS_SCHEMA),
            "har_coefficients": pa.table(coef, schema=HAR_COEFFICIENTS_SCHEMA),
            "anchors": pa.table(self.anchors, schema=ANCHORS_SCHEMA),
        }


# ---------------------------------------------------------------------------------------
# The integrity check (ADR 0005 decision 4)
# ---------------------------------------------------------------------------------------


def check_integrity(rows: pa.Table) -> None:
    """Refuse (exit 4) a set of forecast rows that breaks walk-forward integrity.

    Every row with fitted parameters has ``training_start ≤ training_end ≤ origin``
    (ADR 0005 decision 4; CLAUDE.md, invariant 1); every fallback row carries a code from
    ADR 0005's closed list and a reason string, with parameters exactly when it is step
    1; every other row carries none and has its parameters unless it is EWMA's own.
    The writer (VM-A6) calls it on every artifact; the driver calls it on its output.
    """
    missing = [c for c in ROWS_SCHEMA.names if c not in rows.column_names]
    if missing:
        raise OutputInvariantError(f"forecast rows lack the columns {missing}")
    origin = rows["origin"]
    end, start = rows["training_end"], rows["training_start"]
    late = pc.fill_null(pc.greater(end, origin), False)
    if pc.any(late).as_py():
        bad = rows.filter(late)
        first = bad.slice(0, 1).to_pylist()[0]
        raise OutputInvariantError(
            f"{bad.num_rows} forecast rows use parameters fitted after their origin: "
            f"security {first['security_id']}, {first['model']} at {first['origin']} has "
            f"training_end {first['training_end']}",
            violations=bad.num_rows,
            origin=first["origin"].isoformat(),
            security_id=first["security_id"],
            model=first["model"],
            training_end=first["training_end"].isoformat(),
        )
    if pc.any(pc.fill_null(pc.greater(start, end), False)).as_py():
        raise OutputInvariantError("a forecast row has training_start after training_end")
    if pc.any(pc.is_null(origin)).as_py() or pc.any(pc.is_null(rows["value"])).as_py():
        raise OutputInvariantError("a forecast row has no origin or no value")
    flag = pc.fill_null(rows["fallback"], False)
    step, reason, detail = rows["fallback_step"], rows["fallback_reason"], rows["fallback_detail"]
    codes = pa.array(sorted(FALLBACK_CODES), pa.string())
    good = pc.and_(
        pc.and_(
            pc.is_in(step, value_set=pa.array([1, 2], pa.int8())), pc.is_in(reason, value_set=codes)
        ),
        pc.greater(pc.utf8_length(pc.fill_null(detail, "")), 0),
    )
    bad = pc.invert(pc.fill_null(good, False))
    if pc.any(pc.and_(flag, bad)).as_py():
        first = rows.filter(pc.and_(flag, bad)).slice(0, 1).to_pylist()[0]
        raise OutputInvariantError(
            "a fallback row needs step 1 or 2, a code from ADR 0005's closed list and a "
            f"reason: {first!r}"
        )
    carries = pc.or_(pc.or_(pc.is_valid(step), pc.is_valid(reason)), pc.is_valid(detail))
    if pc.any(pc.and_(pc.invert(flag), carries)).as_py():
        raise OutputInvariantError("a row that is not a fallback carries a fallback code")
    step_one = pc.fill_null(pc.equal(step, 1), False)
    own = pc.and_(pc.invert(flag), pc.not_equal(rows["model"], Model.EWMA.value))
    fitted = pc.or_(step_one, pc.fill_null(own, False))
    if not pc.all(pc.equal(pc.is_valid(end), fitted)).as_py():
        raise OutputInvariantError(
            "training_end must be stated exactly on rows served by fitted parameters"
        )


# ---------------------------------------------------------------------------------------
# One security's walk
# ---------------------------------------------------------------------------------------

_T = TypeVar("_T", Returns, SessionInputs)


def _head(obj: _T, n: int) -> _T:
    """``obj`` with every per-session array cut at session ``n``: nothing after the run's
    last origin can enter its computation."""
    cut = {
        f.name: getattr(obj, f.name)[:n]
        for f in fields(obj)
        if isinstance(getattr(obj, f.name), np.ndarray)
    }
    return replace(obj, **cut)


def _need(series: SeriesInputs, first_needed: int, day: date, what: str) -> None:
    """Refuse a computation that needs sessions before the inputs' first one, unless the
    security had no bar before it (exit 3)."""
    if first_needed < 0 and series.first_index < 0:
        raise InputError(
            f"security {series.security_id}: {what} on {day} needs sessions before the "
            "first one read, and the security traded before it: read a longer lookback",
            security_id=series.security_id,
        )


def _stale_detail(
    ret: Returns, days: Sequence[date], lo: int, i: int, config: WalkForwardConfig
) -> str | None:
    """Why sessions ``lo`` … ``i`` hold a stale price (§3.4: more than ``stale_run_max``
    consecutive valid returns exactly zero), or ``None``: the fits' check and V̄'s."""
    run = longest_zero_run(ret, lo, i)
    limit = config.realized.stale_run_max
    if run <= limit:
        return None
    return (
        f"{run} consecutive zero returns in the window ending {days[i]}, over "
        f"stale_run_max = {limit}: a stale price (§3.4)"
    )


def long_run_own(
    sid: int,
    x: FloatArray,
    ret: Returns,
    days: Sequence[date],
    i: int,
    series: SeriesInputs,
    config: WalkForwardConfig,
) -> LR.OwnLongRun | LR.LongRunRefusal:
    """A series' own long-run moments at month-end ``i`` (§6.10): over the refits' fit
    window, or for an aggregate the window from its first return (``lr_window_aggregate``).
    ``x`` is ``ret.valid_x``. The same function serves the walk and the cross section."""
    if series.aggregate:
        if series.first_index < 0:
            raise InputError(
                f"aggregate {sid}: V̄'s window starts at its first return, before the inputs",
                security_id=sid,
            )
        lo = 0
    else:
        lo = i - config.garch.fit_window_max + 1
        _need(series, lo - 1, days[i], "V̄'s window")
        lo = max(0, lo)
    stale = _stale_detail(ret, days, lo, i, config)
    return LR.own_or_refusal(sid, x[lo : i + 1], days[lo : i + 1], config.long_run, stale)


def _same_own(own: LR.OwnLongRun | LR.LongRunRefusal, got: LR.AnchorResult) -> bool:
    if isinstance(got, LR.Anchor):
        return own == got.own
    return isinstance(own, LR.LongRunRefusal) and (own.reason, own.n_obs) == (
        got.reason,
        got.n_obs,
    )


class _Walk:
    """The walk of one security from the session after its state (or its cold start)
    to the run's last origin."""

    def __init__(
        self,
        cal: Calendar,
        series: SeriesInputs,
        a: int,
        b: int,
        p0: int,
        prior: SeriesState | None,
        config: WalkForwardConfig,
        out: _Buffers,
    ) -> None:
        self.cal = cal
        self.days = cal.sessions
        self.s = series
        self.sid = series.security_id
        self.a, self.b, self.p0 = a, b, p0
        self.n = b + 1
        self.prior = prior
        self.config = config
        self.out = out
        self.returns = _head(series.returns, self.n)
        self.bars = None if series.bars is None else _head(series.bars, self.n)
        self.x = self.returns.valid_x
        self.sess64 = cal.days[: self.n]
        self.month_end = cal.month_end[: self.n] == 1
        self.emit = np.flatnonzero(series.covered[a : self.n]) + a
        # A month-end before the security's first bar has nothing to fit: the cold state
        # (no refit with data) already describes it, and no refit is logged.
        born = max(series.first_index, 0)
        self.refits = [i for i in range(max(p0, born), self.n) if self.month_end[i]]
        self.refit_set = frozenset(self.refits)

    # -- EWMA -------------------------------------------------------------------------

    def walk_ewma(self) -> EwmaState:
        """The EWMA state at every session from the walk's start, and its rows."""
        self.ewma_var = np.full(self.n, np.nan)
        if self.prior is None:
            # The recursion starts at realized_start or the first bar, as the realized
            # EWMA's does (§5.3); a history that began before the inputs cannot be rebuilt.
            start = bisect.bisect_left(self.days, self.config.realized.realized_start)
            if self.s.first_index < 0 and self.days[0] > self.config.realized.realized_start:
                raise InputError(
                    f"security {self.sid}: a cold start needs its history from its first bar "
                    f"or realized_start ({self.config.realized.realized_start}); the inputs "
                    f"begin on {self.days[0]}, after both: hand over the state instead",
                    security_id=self.sid,
                )
            if start < self.n:
                path = ewma_path(self.x[start:], self.config.ewma, INITIAL)
                self.ewma_var[start:] = path.variance
                final = path.state
            else:
                final = INITIAL
        else:
            path = ewma_path(self.x[self.p0 :], self.config.ewma, self.prior.ewma)
            self.ewma_var[self.p0 :] = path.variance
            final = path.state
        for i in self.emit:
            value, reason, detail = self.ewma_at(int(i))
            if value is None:
                assert reason is not None and detail is not None
                self.out.absent_row(self.days[i], self.sid, Model.EWMA, 1, reason, detail, None)
            else:
                self.out.row(
                    self.days[i], self.sid, Model.EWMA, 1, value, None, None, None, (None, None)
                )
        return final

    def ewma_at(self, i: int) -> tuple[float | None, str | None, str | None]:
        """The EWMA state at origin ``i`` if it can serve, else why not (§6.2; step 3)."""
        v = float(self.ewma_var[i])
        if math.isnan(v):
            return (
                None,
                FallbackReason.SHORT_HISTORY.value,
                "no EWMA state: under ewma_seed_n valid returns",
            )
        if not self.s.ewma_eligible[i]:
            return (
                None,
                FallbackReason.SHORT_HISTORY.value,
                "no EWMA state: under history_min_ewma_har valid returns in the window",
            )
        if not math.isfinite(v):
            return None, FallbackReason.NON_FINITE.value, f"EWMA state {v!r} is not finite"
        if not v > 0.0:
            raise OutputInvariantError(
                f"security {self.sid}: the EWMA state on {self.days[i]} is {v!r}, not positive",
                security_id=self.sid,
            )
        return v, None, None

    # -- GARCH-t and GJR-skew-t ---------------------------------------------------------

    def walk_garch(self, family: garch.Family) -> GarchState:
        model = Model(family.value)
        cfg = self.config
        st = self.prior.garch[family] if self.prior is not None else _COLD_GARCH
        var = st.variance
        for i in range(self.p0, self.n):
            day = self.days[i]
            if st.regime in (Regime.FITTED, Regime.CARRIED):
                assert st.last_accepted is not None and var is not None
                var = garch.advance(st.last_accepted.params, var, float(self.x[i]))
            if i in self.refit_set:
                _need(self.s, i - cfg.garch.fit_window_max, day, f"the {model} refit's window")
                result = self._stale_garch(family, i) or garch.fit(
                    family, self.x[: i + 1], self.sess64[: i + 1], cfg.garch
                )
                st, var = self._after_garch_refit(model, i, st, var, result)
            if i >= self.a and self.s.covered[i]:
                self._garch_row(model, i, st, var)
        return replace(st, variance=var) if st.regime is not Regime.EWMA else st

    def _stale(self, i: int, window: int) -> str | None:
        """Why the fit window of ``window`` sessions ending at ``i`` is stale (§3.4: more
        than ``stale_run_max`` consecutive valid returns exactly zero), or ``None``."""
        return _stale_detail(self.returns, self.days, max(0, i - window + 1), i, self.config)

    # -- V̄ ----------------------------------------------------------------------------

    def walk_anchors(self) -> None:
        """V̄ at each of the run's month-end refits (§6.10): the cross section's, checked
        against this walk's own window; recorded, accepted or refused."""
        self.vbar: dict[int, LR.AnchorResult] = {}
        for r in self.refits:
            if r < self.a:
                continue
            day = self.days[r]
            got = None if self.s.anchors is None else self.s.anchors.get(day)
            if got is None:
                raise InputError(
                    f"security {self.sid}: no V̄ (§6.10) for the refit on {day}; it is "
                    "computed across the size bucket (long_run_anchors) before the walk",
                    security_id=self.sid,
                )
            own = long_run_own(self.sid, self.x, self.returns, self.days, r, self.s, self.config)
            if got.security_id != self.sid or got.month_end != day or not _same_own(own, got):
                raise OutputInvariantError(
                    f"security {self.sid}: V̄'s own moments on {day} differ between the "
                    f"cross section ({got!r}) and the walk ({own!r})",
                    security_id=self.sid,
                )
            self.vbar[r] = got
            self.out.anchor(got)

    def _anchor_at(self, i: int, h: int) -> LR.Anchor | None:
        """V̄ for a HAR value above 63 at month-end origin ``i``; when it is refused, the
        row is absent and counted under the refusal's code."""
        day = self.days[i]
        got = self.vbar.get(i)
        if got is None:
            raise OutputInvariantError(
                f"security {self.sid}: HAR at h = {h} on {day} has no month-end refit's V̄",
                security_id=self.sid,
            )
        if isinstance(got, LR.LongRunRefusal):
            detail = f"no V̄ on {day} (§6.10): {got.detail}"
            self.out.absent_row(day, self.sid, Model.HAR, h, got.reason.value, detail, None)
            return None
        return got

    def _stale_garch(self, family: garch.Family, i: int) -> garch.RejectedFit | None:
        """§6.7's second check, after history: a window with a stale run is refused
        ``stale_input`` before arch sees it. A window short of history is left to the
        fit, which names ``short_history`` first."""
        cfg = self.config.garch
        lo = max(0, i - cfg.fit_window_max + 1)
        valid = np.flatnonzero(self.returns.valid[lo : i + 1])
        if valid.size < cfg.history_min_garch:
            return None
        why = self._stale(i, cfg.fit_window_max)
        if why is None:
            return None
        return garch.RejectedFit(
            family=family,
            reason=FallbackReason.STALE_INPUT,
            detail=why,
            n_obs=int(valid.size),
            training_start=self.days[lo + int(valid[0])],
            training_end=self.days[i],
            params=None,
            loglik=None,
            converged=None,
        )

    def _after_garch_refit(
        self,
        model: Model,
        i: int,
        st: GarchState,
        var: float | None,
        result: garch.FitResult,
    ) -> tuple[GarchState, float | None]:
        day = self.days[i]
        in_run = i >= self.a
        if isinstance(result, garch.AcceptedFit):
            if in_run:
                self.out.refit(
                    day,
                    self.sid,
                    model,
                    None,
                    None,
                    None,
                    result.n_obs,
                    (result.training_start, result.training_end),
                )
                self.out.params[(model.value, result.training_end)] = result
            return GarchState(Regime.FITTED, result, result.state, None, None), result.state
        if in_run:
            self.out.refit(
                day,
                self.sid,
                model,
                None,
                result.reason.value,
                result.detail,
                result.n_obs,
                (result.training_start, result.training_end),
            )
        last = st.last_accepted
        if last is not None and may_carry(last.training_end, day, self.config):
            if st.regime not in (Regime.FITTED, Regime.CARRIED) or var is None:
                raise OutputInvariantError(
                    f"security {self.sid}: {model} parameters of {last.training_end} were "
                    f"not in force before the refit on {day}, yet are young enough to carry"
                )
            age = fallback_age_months(last.training_end, day)
            detail = (
                f"refit on {day} refused ({result.detail}); carrying the parameters "
                f"fitted on {last.training_end}, {age} month(s) old"
            )
            return GarchState(Regime.CARRIED, last, var, result.reason, detail), var
        why = (
            "no accepted parameters"
            if last is None
            else f"the last accepted, fitted on {last.training_end}, are over "
            f"{self.config.fallback_max_age_months} months old"
        )
        detail = f"refit on {day} refused ({result.detail}); {why}: the EWMA state serves"
        return GarchState(Regime.EWMA, last, None, result.reason, detail), None

    def _garch_row(self, model: Model, i: int, st: GarchState, var: float | None) -> None:
        day = self.days[i]
        if st.regime in (Regime.FITTED, Regime.CARRIED):
            fit = st.last_accepted
            assert fit is not None and var is not None
            if not (math.isfinite(var) and var > 0.0):
                raise OutputInvariantError(
                    f"security {self.sid}: the {model} filter's state on {day} is {var!r}",
                    security_id=self.sid,
                )
            self.out.params[(model.value, fit.training_end)] = fit
            step = None if st.regime is Regime.FITTED else 1
            reason = None if st.reason is None else st.reason.value
            self.out.row(
                day,
                self.sid,
                model,
                1,
                var,
                step,
                reason,
                st.detail,
                (fit.training_start, fit.training_end),
            )
            return
        assert st.reason is not None and st.detail is not None
        value, why, more = self.ewma_at(i)
        if value is None:
            self.out.absent_row(day, self.sid, model, 1, st.reason.value, f"{st.detail}; {more}", 3)
        else:
            self.out.row(
                day, self.sid, model, 1, value, 2, st.reason.value, st.detail, (None, None)
            )

    # -- HAR --------------------------------------------------------------------------

    def walk_har(self) -> dict[int, HarState]:
        cfg = self.config
        hcfg = cfg.har
        horizons = hcfg.horizons
        states = {h: (self.prior.har[h] if self.prior is not None else _COLD_HAR) for h in horizons}
        lag = hcfg.har_lags[-1]
        if self.emit.size:
            first = int(self.emit[0])
            _need(self.s, first - lag, self.days[first], "HAR's regressors")
        seg = self.p0
        for r in self.refits:
            self._har_values(seg, r - 1, states)
            _need(self.s, r - hcfg.fit_window_max, self.days[r], "the HAR refit's window")
            fit = self._stale_har(r, H.fit(self._har_inputs(self._subject(r)), r, hcfg))
            for h in horizons:
                states[h] = self._after_har_refit(r, h, states[h], fit)
            seg = r
        self._har_values(seg, self.b, states)
        return states

    def _stale_har(self, r: int, fit: H.HarFit) -> H.HarFit:
        """§6.7's stale check for HAR, after history: every regression the refit would
        accept or refuse for another reason is refused ``stale_input`` instead, so its
        coefficients are never served; ``short_history`` still names itself."""
        why = self._stale(r, self.config.har.fit_window_max)
        if why is None:
            return fit
        regs = {
            h: (
                reg
                if reg.reason is HarRefusal.SHORT_HISTORY
                else H.HarRegression(
                    h, None, reg.n_rows, reg.condition, HarRefusal.STALE_INPUT, why
                )
            )
            for h, reg in fit.regressions.items()
        }
        return replace(fit, regressions=regs)

    def _subject(self, i: int) -> H.Subject:
        if self.s.aggregate:
            return H.Subject.AGGREGATE
        return H.Subject.FUND if self.s.fund[i] else H.Subject.SECURITY

    def _har_inputs(self, subject: H.Subject) -> H.HarInputs:
        bars = None if subject is H.Subject.AGGREGATE else self.bars
        return H.HarInputs(self.sess64, self.returns, bars, subject)

    def _after_har_refit(self, r: int, h: int, st: HarState, fit: H.HarFit) -> HarState:
        day = self.days[r]
        reg = fit.regression(h)
        if r >= self.a:
            self.out.refit(
                day,
                self.sid,
                Model.HAR,
                h,
                None if reg.reason is None else reg.reason.value,
                reg.detail or None,
                fit.n_obs,
                (fit.training_start, fit.training_end),
            )
        if reg.accepted:
            if r >= self.a:
                self.out.coefficients[(h, fit.training_end)] = fit
            return HarState(Regime.FITTED, fit, None, None)
        if reg.reason is HarRefusal.SHORT_HISTORY:
            detail = f"refit on {day} gave no regression ({reg.detail}): no value (§6.8)"
            return HarState(Regime.ABSENT, st.last_accepted, reg.reason.value, detail)
        if reg.reason not in (HarRefusal.SINGULAR_DESIGN, HarRefusal.STALE_INPUT):
            raise UnknownFitFailure(
                f"security {self.sid}: HAR's refit on {day} at h = {h} refused with "
                f"{reg.reason!r}, which no fallback step names"
            )
        last = st.last_accepted
        code = FallbackReason(reg.reason.value).value
        if last is not None and may_carry(last.training_end, day, self.config):
            age = fallback_age_months(last.training_end, day)
            detail = (
                f"refit on {day} refused ({reg.detail}); carrying the coefficients fitted "
                f"on {last.training_end}, {age} month(s) old"
            )
            return HarState(Regime.CARRIED, last, code, detail)
        why = (
            "no accepted coefficients"
            if last is None
            else f"the last accepted, fitted on {last.training_end}, are over "
            f"{self.config.fallback_max_age_months} months old"
        )
        detail = f"refit on {day} refused ({reg.detail}); {why}: the EWMA state serves"
        return HarState(Regime.EWMA, last, code, detail)

    def _har_values(self, lo: int, hi: int, states: Mapping[int, HarState]) -> None:
        """HAR's rows at the origins of sessions ``lo`` … ``hi``, all under one state."""
        lo = max(lo, self.a)
        if hi < lo:
            return
        at = self.emit[(self.emit >= lo) & (self.emit <= hi)]
        if at.size == 0:
            return
        at_me = at[self.month_end[at]]
        hcfg = self.config.har
        groups: dict[int, tuple[H.HarFit, list[int]]] = {}
        for h in hcfg.horizons:
            idx = at if h in hcfg.har_horizons_daily else at_me
            if idx.size == 0:
                continue
            st = states[h]
            if st.regime in (Regime.FITTED, Regime.CARRIED):
                assert st.last_accepted is not None
                groups.setdefault(id(st.last_accepted), (st.last_accepted, []))[1].append(h)
            elif st.regime is Regime.EWMA:
                assert st.reason is not None and st.detail is not None
                for i in idx:
                    self._har_ewma(int(i), h, st.reason, st.detail)
            else:
                assert st.reason is not None and st.detail is not None
                for i in idx:
                    self.out.absent_row(
                        self.days[i], self.sid, Model.HAR, h, st.reason, st.detail, None
                    )
        for fit, hs in groups.values():
            daily = [h for h in hs if h in hcfg.har_horizons_daily]
            monthly = [h for h in hs if h not in hcfg.har_horizons_daily]
            for idx, part in ((at, daily), (at_me, monthly)):
                if part and idx.size:
                    values = H.forecasts(fit, self._har_inputs(fit.subject), idx, hcfg, part)
                    for h in part:
                        self._har_rows(idx, h, values, states[h])

    def _har_rows(self, idx: IntArray, h: int, values: H.HarForecasts, st: HarState) -> None:
        fit = st.last_accepted
        assert fit is not None
        step = None if st.regime is Regime.FITTED else 1
        training = (fit.training_start, fit.training_end)
        used = False
        for k, i in enumerate(idx.tolist()):
            day = self.days[i]
            v = float(values.values[h][k])
            why = values.reasons[h][k]
            if why is None:
                if h > self.config.garch.blend_start_h:
                    anchor = self._anchor_at(i, h)
                    if anchor is None:
                        continue
                    v = H.blended_horizon_variance(v, h, anchor.variance, self.config.garch)
                self.out.row(day, self.sid, Model.HAR, h, v, step, st.reason, st.detail, training)
                used = True
            elif why == HarRefusal.NONPOSITIVE_FORECAST.value:
                self._har_ewma(
                    i,
                    h,
                    why,
                    f"the HAR value at h = {h} is not positive and finite: the "
                    "EWMA state serves (§6.8)",
                )
            elif why in (HarRefusal.NO_RANGE.value, HarRefusal.LAGS_MISSING.value):
                detail = (
                    "the origin's bar has no usable range in a range window"
                    if why == HarRefusal.NO_RANGE.value
                    else "the origin's regressor row cannot be formed: no value, no "
                    "fallback (A4-10; owner to confirm)"
                )
                self.out.absent_row(day, self.sid, Model.HAR, h, str(why), detail, None)
            else:
                raise UnknownFitFailure(
                    f"security {self.sid}: HAR at {day}, h = {h}, refused with {why!r}, "
                    "which no rule names"
                )
        if used:
            self.out.coefficients[(h, fit.training_end)] = fit

    def _har_ewma(self, i: int, h: int, reason: str, detail: str) -> None:
        """Fallback step 2 for HAR at origin ``i`` and horizon ``h``: h·σ² (§6.2), capped
        and blended toward V̄ above 63 (§6.6: φ = 1, so φ_d = ``phi_cap``); step 3 when
        there is no EWMA state."""
        day = self.days[i]
        value, _, more = self.ewma_at(i)
        if value is None:
            self.out.absent_row(day, self.sid, Model.HAR, h, reason, f"{detail}; {more}", 3)
            return
        gcfg = self.config.garch
        served = h * value
        if h > gcfg.blend_start_h:
            anchor = self._anchor_at(i, h)
            if anchor is None:
                return
            served = garch.horizon_variance(value, 1.0, 0.0, h, anchor.variance, gcfg)
        self.out.row(day, self.sid, Model.HAR, h, served, 2, reason, detail, (None, None))


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------


def _cold_start(cal: Calendar, a: int, config: WalkForwardConfig) -> int:
    """The first session a cold start walks from: the month-end ``fallback_max_age_months``
    before the one in force at the first origin, or the first origin when the calendar
    holds no month-end before it (each security's inputs are then checked)."""
    ends = [i for i in np.flatnonzero(cal.month_end[: a + 1] == 1).tolist()]
    if not ends:
        return a
    k = max(0, len(ends) - 1 - config.fallback_max_age_months)
    return int(ends[k])


def _cold_check(
    cal: Calendar, a: int, p0: int, series: SeriesInputs, config: WalkForwardConfig
) -> None:
    """A cold start must see every refit a longer run would have used at its first origin:
    refused when they precede the calendar and the security traded before it."""
    need = config.fallback_max_age_months + 1
    got = int(np.sum(cal.month_end[p0 : a + 1] == 1))
    if got < need and series.first_index < 0:
        raise InputError(
            f"security {series.security_id}: a cold start on {cal.sessions[a]} needs the "
            f"{need} month-end refits before it, and the calendar holds {got}: read a "
            "longer lookback or hand over the state",
            security_id=series.security_id,
        )


def walk_forward(
    calendar: Calendar,
    series: Iterable[SeriesInputs],
    start: date,
    end: date,
    config: WalkForwardConfig = WALK_FORWARD_V1,
    state: WalkForwardState | None = None,
) -> WalkForwardResult:
    """Walk every security of ``series`` over the origins from ``start`` to ``end``.

    Each security's arrays are on ``calendar.sessions``; it is walked alone, from the
    session after ``state.as_of`` (which must be the session before ``start``) with its
    state, or from a cold start. Rows are produced on the origins where it is covered.
    Every table is sorted; the rows pass :func:`check_integrity`.
    """
    if start < config.forecast_origin_start:
        raise InputError(
            f"no forecast origin before forecast_origin_start "
            f"({config.forecast_origin_start}); asked for {start}"
        )
    org = origins(calendar, start, end)
    a = calendar.index(org.daily[0])
    b = calendar.index(org.daily[-1])
    if state is not None and (a == 0 or calendar.sessions[a - 1] != state.as_of):
        raise InputError(
            f"the state handed over is as of {state.as_of}; a run from {start} needs "
            f"it as of the session before its first origin",
            as_of=state.as_of.isoformat(),
        )
    cold_p0 = _cold_start(calendar, a, config)
    n = len(calendar.sessions)
    parts: dict[str, list[pa.Table]] = {k: [] for k in _SORT}
    new_states: dict[int, SeriesState] = {}
    for s in series:
        if s.returns.valid.size != n:
            raise InputError(f"security {s.security_id}: its arrays are not on the calendar")
        if s.security_id in new_states:
            raise InputError(f"security {s.security_id} is given twice")
        prior = None if state is None else state.series.get(s.security_id)
        if prior is None:
            p0 = cold_p0
            _cold_check(calendar, a, p0, s, config)
        else:
            p0 = a
        out = _Buffers()
        walk = _Walk(calendar, s, a, b, p0, prior, config, out)
        ewma_state = walk.walk_ewma()
        walk.walk_anchors()
        garch_states = {f: walk.walk_garch(f) for f in garch.Family}
        har_states = walk.walk_har()
        new_states[s.security_id] = SeriesState(ewma_state, garch_states, har_states)
        for k, t in out.tables(s.security_id).items():
            parts[k].append(t)
    tables = {
        k: _sorted(pa.concat_tables(v) if v else _empty(k), _SORT[k]) for k, v in parts.items()
    }
    check_integrity(tables["rows"])
    dropped = () if state is None else tuple(sorted(set(state.series) - set(new_states)))
    return WalkForwardResult(
        origins=org,
        rows=tables["rows"],
        absent=tables["absent"],
        refits=tables["refits"],
        params=tables["params"],
        har_coefficients=tables["har_coefficients"],
        anchors=tables["anchors"],
        state=WalkForwardState(calendar.sessions[b], dict(sorted(new_states.items()))),
        dropped=dropped,
    )


def _empty(name: str) -> pa.Table:
    schema = {
        "rows": ROWS_SCHEMA,
        "absent": ABSENT_SCHEMA,
        "refits": REFITS_SCHEMA,
        "params": PARAMS_SCHEMA,
        "har_coefficients": HAR_COEFFICIENTS_SCHEMA,
        "anchors": ANCHORS_SCHEMA,
    }[name]
    return schema.empty_table()


def merge(results: Sequence[WalkForwardResult]) -> WalkForwardResult:
    """One result from runs over disjoint batches of securities on the same origins."""
    if not results:
        raise ValueError("nothing to merge")
    first = results[0]
    if any(r.origins != first.origins or r.state.as_of != first.state.as_of for r in results):
        raise ValueError("only results over the same origins merge")
    series: dict[int, SeriesState] = {}
    for r in results:
        if set(series) & set(r.state.series):
            raise ValueError("a security is in two batches")
        series.update(r.state.series)
    tables = {
        k: _sorted(pa.concat_tables([getattr(r, k) for r in results]), _SORT[k]) for k in _SORT
    }
    return WalkForwardResult(
        origins=first.origins,
        rows=tables["rows"],
        absent=tables["absent"],
        refits=tables["refits"],
        params=tables["params"],
        har_coefficients=tables["har_coefficients"],
        anchors=tables["anchors"],
        state=WalkForwardState(first.state.as_of, dict(sorted(series.items()))),
        dropped=tuple(sorted({d for r in results for d in r.dropped} - set(series))),
        lineage=tuple(block for r in results for block in r.lineage),
    )


# ---------------------------------------------------------------------------------------
# Reading a batch of securities from a Source
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WalkForwardInputs:
    """A batch of securities read for a run: the calendar, each security's inputs, and
    the lineage block of every read."""

    calendar: Calendar
    series: list[SeriesInputs]
    lineage: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    coverage: Coverage | None = None  # the batch's coverage: its counts and limitations


def read_inputs(
    source: Source,
    start: date,
    end: date,
    security_ids: Sequence[int],
    config: WalkForwardConfig = WALK_FORWARD_V1,
    state: WalkForwardState | None = None,
    windows_only: bool = False,
) -> WalkForwardInputs:
    """Read the securities ``security_ids`` for a run over ``start`` … ``end``.

    Nothing dated after ``end`` is read but the calendar to the end of ``end``'s month
    (the published schedule, which says whether ``end`` is a month-end). The lookback
    reaches back over the first refit's window, Coverage's history window, and for a
    security without a state, its cold start (the refits before the first origin, and
    the EWMA recursion from its first bar or ``realized_start``). ``windows_only``
    reads no cold start, only the windows of the month-ends from ``start`` (V̄'s cross
    section, :func:`long_run_anchors`).
    """
    ids = sorted({int(i) for i in security_ids})
    if not ids:
        raise InputError("read_inputs: no security asked for")
    meta = source.universe(start, end, ids)
    firsts = {
        int(s): d
        for s, d in zip(
            meta.table["security_id"].to_pylist(),
            meta.table["first_trade_date"].to_pylist(),
            strict=True,
        )
    }
    if not firsts:
        raise InputError(f"read_inputs: none of the securities trades from {start} to {end}")
    window = config.garch.fit_window_max
    months = config.fallback_max_age_months + 2
    back = start - timedelta(days=int((window + 23 * months) * 7 / 5 * 1.1) + 31)
    cold = [
        sid for sid in firsts if not windows_only and (state is None or sid not in state.series)
    ]
    cold_firsts = [d for sid, d in firsts.items() if sid in cold and d is not None]
    ewma_from = max(config.realized.realized_start, min(cold_firsts)) if cold_firsts else back
    known = [d for d in firsts.values() if d is not None]
    cal_lo = min([back, ewma_from, *known])
    calendar_read = source.calendar(cal_lo, _last_day(end))
    every = sorted(
        {
            d
            for d, is_open in zip(
                calendar_read.table["date"].to_pylist(),
                calendar_read.table["is_open"].to_pylist(),
                strict=True,
            )
            if is_open
        }
    )
    full = Calendar(tuple(every), _last_day(end))
    a = bisect.bisect_left(full.sessions, start)
    if a == len(full.sessions) or full.sessions[a] > end:
        raise InputError(f"no XNYS session from {start} to {end}")
    later = np.flatnonzero(full.month_end[a:] == 1)
    first_refit = a + int(later[0]) if later.size else a
    lo = min(first_refit - window, a - config.universe.history_window - 1)
    if cold:
        lo = min(lo, _cold_start(full, a, config) - window)
        lo = min(lo, bisect.bisect_left(full.sessions, ewma_from))
    lo = max(0, lo)
    sessions = full.sessions[lo:]
    cal = Calendar(sessions, full.known_through)
    read_from = sessions[0]
    prices = source.prices(read_from, end, ids)
    bars = source.bars(read_from, end, ids)
    rates = source.rates(read_from, end)
    snapshots = source.attribute_snapshots(read_from, end, ids)
    coverage = compute_coverage(
        sessions=[d for d in full.sessions if d <= end],
        universe=meta.table,
        prices=prices.table,
        rates=rates.table,
        snapshots=snapshots.table,
        start=start,
        end=end,
        config=config.universe,
    )
    types = types_by_session(sessions, meta.table, snapshots.table, config.universe)

    position = {d: i for i, d in enumerate(sessions)}
    size = len(sessions)
    rho = np.full(size, np.nan)
    for d, rf in zip(
        rates.table["date"].to_pylist(), rates.table["rf_return"].to_pylist(), strict=True
    ):
        i = position.get(d)
        if i is not None and rf is not None:
            rho[i] = math.log1p(rf)
    price_rows = per_security(
        prices.table, ("total_return", "sessions_spanned", "close_adj"), position, "prices"
    )
    bar_rows = per_security(
        bars.table,
        ("open_adj", "high_adj", "low_adj", "close_adj", "ohlc_degenerate"),
        position,
        "bars",
    )
    cov = coverage.covered
    cov_sid = cov["security_id"].to_numpy()
    cov_idx = np.array([position[d] for d in cov["origin"].to_pylist()], dtype=np.int64)
    cov_ewma = cov["eligible_ewma_har"].to_numpy(zero_copy_only=False).astype(bool)
    series: list[SeriesInputs] = []
    for sid in sorted(set(cov_sid.tolist())):
        first = firsts.get(sid)
        inputs = session_inputs(
            sid,
            size,
            price_rows.get(sid),
            bar_rows.get(sid),
            position.get(first, -1) if first is not None else -1,
        )
        returns = classify(inputs, rho, config.realized)
        mine = cov_sid == sid
        covered = np.zeros(size, dtype=bool)
        covered[cov_idx[mine]] = True
        eligible = np.zeros(size, dtype=bool)
        eligible[cov_idx[mine]] = cov_ewma[mine]
        series.append(
            SeriesInputs(
                security_id=sid,
                returns=returns,
                bars=inputs,
                fund=np.asarray(types[sid] == FUND, dtype=bool),
                covered=covered,
                ewma_eligible=eligible,
                first_index=inputs.first_index,
            )
        )
    lineage = (
        *coverage.lineage,
        *(r.lineage for r in (meta, calendar_read, prices, bars, rates, snapshots)),
    )
    return WalkForwardInputs(cal, series, tuple(lineage), coverage)


def long_run_anchors(
    source: Source,
    start: date,
    end: date,
    security_ids: Sequence[int],
    config: WalkForwardConfig = WALK_FORWARD_V1,
    batch_size: int = READ_BATCH_SIZE,
    lineage: list[dict[str, Any]] | None = None,
) -> dict[int, dict[date, LR.AnchorResult]]:
    """V̄ (§6.10) at every month-end from ``start`` to ``end``, for ``security_ids``.

    The peers are each month-end review's size-bucket members (§4.3, the review at t_m as
    known at its close), so every member's own moments are read, whether it is walked or
    not, from far enough back that a halted member still has its bars
    (``halt_carry_max_days``). A member whose moments cannot be read is refused (exit 3):
    a median over the members that happened to be read is not the bucket's.

    ``lineage``, when given, receives the lineage block of every read made here.
    """
    reads: list[dict[str, Any]] = [] if lineage is None else lineage
    calendar_read = source.calendar(start, _last_day(end))
    reads.append(calendar_read.lineage)
    open_days = sorted(
        d
        for d, is_open in zip(
            calendar_read.table["date"].to_pylist(),
            calendar_read.table["is_open"].to_pylist(),
            strict=True,
        )
        if is_open
    )
    cal = Calendar(tuple(open_days), _last_day(end))
    month_ends = [d for d, m in zip(cal.sessions, cal.month_end, strict=True) if m and d <= end]
    if not month_ends:
        return {}
    agg = AG.aggregates(
        source,
        month_ends[0],
        end,
        config.aggregates,
        config.realized,
        config.universe,
        final_review=True,
        batch_size=batch_size,
    )
    reads += agg.lineage
    reviews: dict[date, dict[int, int]] = {d: {} for d in month_ends}
    for d, sid, bucket in zip(
        agg.buckets["review_date"].to_pylist(),
        agg.buckets["security_id"].to_pylist(),
        agg.buckets["bucket"].to_pylist(),
        strict=True,
    ):
        if d in reviews:
            reviews[d][int(sid)] = int(bucket)
    wanted = sorted({int(i) for i in security_ids} | {s for r in reviews.values() for s in r})
    read_start = month_ends[0] - timedelta(days=config.aggregates.halt_carry_max_days)
    owns: dict[date, dict[int, LR.OwnLongRun | LR.LongRunRefusal]] = {d: {} for d in month_ends}
    for batch in batches(wanted, batch_size):
        inputs = read_inputs(source, read_start, end, batch, config, windows_only=True)
        reads += inputs.lineage
        days = inputs.calendar.sessions
        where = {d: i for i, d in enumerate(days)}
        for series in inputs.series:
            x = series.returns.valid_x
            for d in month_ends:
                owns[d][series.security_id] = long_run_own(
                    series.security_id, x, series.returns, days, where[d], series, config
                )
    out: dict[int, dict[date, LR.AnchorResult]] = {}
    for d in month_ends:
        missing = sorted(set(reviews[d]) - set(owns[d]))
        if missing:
            raise InputError(
                f"V̄ on {d}: size-bucket members {missing[:5]} have no returns read; the "
                "peer median would be over the members that happened to be read",
                month_end=d.isoformat(),
            )
        walked = [i for i in security_ids if i in owns[d]]
        for sid, got in LR.anchors(d, owns[d], reviews[d], config.long_run, walked).items():
            out.setdefault(sid, {})[d] = got
    return out


def run(
    source: Source,
    start: date,
    end: date,
    config: WalkForwardConfig = WALK_FORWARD_V1,
    state: WalkForwardState | None = None,
    security_ids: Sequence[int] | None = None,
    batch_size: int = READ_BATCH_SIZE,
) -> WalkForwardResult:
    """Read and walk the securities trading from ``start`` to ``end`` (or
    ``security_ids``), ``batch_size`` at a time (the performance budgets), and merge."""
    if security_ids is None:
        traded = source.universe(start, end).table["security_id"].to_pylist()
        ids = sorted({int(s) for s in traded})
    else:
        ids = sorted({int(s) for s in security_ids})
    if not ids:
        raise InputError(f"no security trades from {start} to {end}")
    anchor_reads: list[dict[str, Any]] = []
    anchors = long_run_anchors(source, start, end, ids, config, batch_size, anchor_reads)
    results: list[WalkForwardResult] = []
    for batch in batches(ids, batch_size):
        given = None
        if state is not None:
            mine = set(batch)
            given = WalkForwardState(
                state.as_of, {s: v for s, v in state.series.items() if s in mine}
            )
        inputs = read_inputs(source, start, end, batch, config, given)
        series = [replace(s, anchors=anchors.get(s.security_id, {})) for s in inputs.series]
        result = walk_forward(inputs.calendar, series, start, end, config, given)
        results.append(replace(result, lineage=inputs.lineage))
    merged = merge(results)
    merged = replace(merged, lineage=(*anchor_reads, *merged.lineage))
    if state is not None:
        dropped = tuple(sorted(set(state.series) - set(merged.state.series)))
        merged = replace(merged, dropped=dropped)
    return merged
