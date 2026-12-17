"""The model evaluation layer: forecasts paired with their targets, the pending rule's
counts, accuracy aggregates and fit diagnostics (ADR 0007 decisions 2–6; methodology
§9.1–§9.4, §9.7, §10).

**Pairs.** A forecast is paired with the target of its (level, entity or security,
origin, horizon) (:func:`target_lookup`, over :class:`norn.realized.Targets` and
:class:`norn.aggregates.AggregateTargets`). Its status is the target's for the measure
scored: ``scored``, ``pending`` or ``refused``. A forecast with no target at all is
refused here (exit 3): the score run asks for every forecast's target, and a missing one
is a bug, never a silent omission.

**Variance** (:func:`variance_accuracy`, §9.1, §9.3). The forecast is restricted to the
target's covered sessions, V^c = ∑_{k covered} σ²_{t+k|t}, and scored against
RV = ∑ x² over them. Measures, per cell: ``qlike`` (mean L_Q over pairs with RV > 0),
``qlike_prime`` (mean L_Q′), ``mse_var``, the Mincer–Zarnowitz coefficients ``mz_alpha``,
``mz_beta``, ``mz_r2`` (levels, pooled), and for a challenger ``dm_stat_vs_benchmark`` and
``dm_p_vs_benchmark``: Diebold–Mariano on the per-origin cross-sectional mean d̄_t of
L_Q′(challenger) − L_Q′(benchmark), over the pairs both scored, with HAC lags
ℓ = max(ℓ_min, ⌊4(T/100)^{2/9}⌋), ℓ_min = :func:`hac_lag_floor`; the p-value is
one-sided, the challenger's loss lower.

**VaR** (:func:`var_accuracy`, §9.4). One-session VaR on daily origins: hit
I = 1{r_{t+1} < −VaR_t}, r the realized log total return. VaR is about the risk-free
log return (§6.11), VaR_t = −(F_t(1) + q_a σ_{t+1|t}), and F_t(1) is the session's ρ, so
the hit is x_{t+1} < q_a σ_{t+1|t} with x the excess return: the forecast is given as
the loss about the risk-free return, −q_a σ, and scored against the target's excess
form (*made exact at A8-4*). Per tail probability a (suffix ``95`` for 0.05, ``99`` for
0.01):
``var_hit_rate``, ``kupiec_p``, and ``christoffersen_p`` (conditional coverage), the
transitions pooled over securities, each security's hits on consecutive sessions only.

**Cells.** One row per series × horizon × level × entity (null: pooled over securities)
× slice × month of origin × measure × provenance. Provenance is the forecast's,
``live`` or ``backfilled``, and is never pooled (invariant 8). Slices: ``all``,
``input_clean`` and ``input_flagged`` (``input_dq``), ``fallback_without`` and
``fallback_with``. Every row carries ``n`` (the pairs its value uses), ``n_pending``,
``n_refused`` (the cell's forecasts whose target is pending or refused for the measure),
``n_flagged_input`` (of the ``n`` pairs) and ``complete_through`` (the latest maturity
among the cell's forecasts). A value that does not exist for the cell (no pair, too few
for the regression or the test, a degenerate statistic) is null, never NaN; its
denominators are still stated.

**Fit diagnostics** (:func:`fit_diagnostics`, §10): per fit for aggregates, and across
fits per series × level × refit date.

**Evaluation statistics** (:func:`evaluation_diagnostics`): a score run's whole-run
statistics, the ones the first thresholds judge.

**Thresholds** (:class:`DiagnosticsConfig`, :func:`judge`; ADR 0007 decisions 7-8): a
separate, versioned configuration, outside the model hash and inside the run id. The
score run and ``norn diagnose`` are :mod:`norn.scoring`'s.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pyarrow as pa

from norn.aggregates import AggregateTargets
from norn.errors import InputError
from norn.evaluation import generic as G
from norn.realized import VARIANCE_MEASURE, Targets

Cadence = Literal["daily", "month_end"]

SCORED, PENDING, REFUSED = "scored", "pending", "refused"
LEVEL_SECURITY, LEVEL_AGGREGATE = "security", "aggregate"
PROVENANCES = ("live", "backfilled")

#: The slices of ADR 0007 decision 6, by the names fafnir's ``accuracy.slice`` takes.
SLICES = ("all", "input_clean", "input_flagged", "fallback_without", "fallback_with")

#: The accuracy dataset's columns (``accuracy`` in :mod:`norn.artifacts.datasets`).
ACCURACY_COLUMNS = (
    "series_code",
    "horizon_sessions",
    "level",
    "entity_code",
    "slice",
    "origin_month",
    "measure",
    "provenance",
    "value",
    "n",
    "n_pending",
    "n_refused",
    "n_flagged_input",
    "complete_through",
)

_TAIL_NAMES = {0.05: "95", 0.01: "99"}


def hac_lag_floor(horizon: int, cadence: Cadence) -> int:
    """ℓ_min, the origin steps over which h-session target windows overlap (§9.3):
    h − 1 on daily origins, ⌈h/21⌉ − 1 on month-end origins. ADR 0007's "at least
    h − 1 lags", in units of the origin grid; every HAC test here passes at least it."""
    if horizon < 1:
        raise ValueError(f"a horizon is at least one session: {horizon}")
    if cadence == "daily":
        return horizon - 1
    if cadence == "month_end":
        return math.ceil(horizon / 21) - 1
    raise ValueError(f"cadence must be 'daily' or 'month_end', got {cadence!r}")


# ---------------------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------------------

#: A target's key: (level, entity_code, security_id, origin, horizon); entity_code is
#: None for a security, security_id None for an aggregate.
Key = tuple[str, str | None, int | None, date, int]


@dataclass(frozen=True)
class Target:
    """One target as a pair needs it."""

    matured_on: date
    pending: bool
    log_return: float | None  # None: pending, or the return measure refused
    variance: float | None  # None: pending, or the variance measure refused
    covered: np.ndarray | None  # the window's covered sessions (None while pending)
    #: The excess form, x = r − ∑ρ over the window (None: pending, refused, or a NULL ρ
    #: in the window), which VaR is scored against (§6.11, §9.4).
    excess_return: float | None = None

    def status(self, measure: str) -> str:
        if self.pending:
            return PENDING
        value = self.variance if measure == VARIANCE_MEASURE else self.log_return
        return REFUSED if value is None else SCORED

    def excess_status(self) -> str:
        """The status of the excess return, which a VaR hit needs."""
        if self.pending:
            return PENDING
        return REFUSED if self.excess_return is None else SCORED


def target_lookup(
    security: Targets | None = None, aggregate: AggregateTargets | None = None
) -> dict[Key, Target]:
    """Every target of a score run by key: scored and pending rows, and the requests
    whose two measures were refused (no row, but a status)."""
    out: dict[Key, Target] = {}
    if security is not None:
        for r in security.table.to_pylist():
            key: Key = (
                LEVEL_SECURITY,
                None,
                int(r["security_id"]),
                r["origin_date"],
                int(r["horizon_sessions"]),
            )
            out[key] = Target(
                r["matured_on"],
                bool(r["pending"]),
                r["realized_log_return"],
                r["realized_variance"],
                None if r["pending"] else security.covered[key[2:]],  # type: ignore[index]
                r["realized_excess_log_return"],
            )
        for r in security.refusals.to_pylist():
            key = (
                LEVEL_SECURITY,
                None,
                int(r["security_id"]),
                r["origin_date"],
                int(r["horizon_sessions"]),
            )
            out.setdefault(key, Target(r["matured_on"], False, None, None, None))
    if aggregate is not None:
        for r in aggregate.table.to_pylist():
            key = (
                LEVEL_AGGREGATE,
                r["entity_code"],
                None,
                r["origin_date"],
                int(r["horizon_sessions"]),
            )
            out[key] = Target(
                r["matured_on"],
                bool(r["pending"]),
                r["realized_log_return"],
                r["realized_variance"],
                None
                if r["pending"]
                else aggregate.covered[(r["aggregate"], r["origin_date"], key[4])],
                r["realized_excess_log_return"],
            )
        for r in aggregate.refusals.to_pylist():
            key = (
                LEVEL_AGGREGATE,
                r["entity_code"],
                None,
                r["origin_date"],
                int(r["horizon_sessions"]),
            )
            out.setdefault(key, Target(r["matured_on"], False, None, None, None))
    return out


def _key(row: Mapping[str, Any]) -> Key:
    level = row["level"]
    if level == LEVEL_SECURITY:
        if row["security_id"] is None or row.get("entity_code") is not None:
            raise InputError("a security forecast names its security_id and no entity_code")
        return (
            level,
            None,
            int(row["security_id"]),
            row["origin_date"],
            int(row["horizon_sessions"]),
        )
    if level == LEVEL_AGGREGATE:
        if row["entity_code"] is None or row.get("security_id") is not None:
            raise InputError("an aggregate forecast names its entity_code and no security_id")
        return (level, row["entity_code"], None, row["origin_date"], int(row["horizon_sessions"]))
    raise InputError(f"a forecast's level is security or aggregate, got {level!r}")


def _target(lookup: Mapping[Key, Target], key: Key) -> Target:
    t = lookup.get(key)
    if t is None:
        raise InputError(f"no target for the forecast {key}: the score run must ask for it")
    return t


def _month(day: date) -> date:
    return day.replace(day=1)


def _slices(input_dq: bool, fallback: bool) -> tuple[str, ...]:
    return (
        "all",
        "input_flagged" if input_dq else "input_clean",
        "fallback_with" if fallback else "fallback_without",
    )


def _check_provenance(value: str) -> str:
    if value not in PROVENANCES:
        raise InputError(f"a forecast's provenance is live or backfilled, got {value!r}")
    return value


# ---------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------

#: A cell: (series_code, horizon, level, entity_code, slice, origin_month, provenance).
Cell = tuple[str, int, str, str | None, str, date, str]


@dataclass
class _Tally:
    """One cell's forecasts: counts by status and the latest maturity."""

    n_pending: int = 0
    n_refused: int = 0
    complete_through: date | None = None

    def saw(self, status: str, matured_on: date) -> None:
        if status == PENDING:
            self.n_pending += 1
        elif status == REFUSED:
            self.n_refused += 1
        if self.complete_through is None or matured_on > self.complete_through:
            self.complete_through = matured_on


@dataclass
class _Rows:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self,
        cell: Cell,
        tally: _Tally,
        measure: str,
        value: float | None,
        n: int,
        n_flagged: int,
    ) -> None:
        series, h, level, entity, slice_, month, provenance = cell
        if value is not None and not math.isfinite(value):
            raise InputError(f"{measure} for {cell} is not finite: {value}")
        assert tally.complete_through is not None
        self.rows.append(
            {
                "series_code": series,
                "horizon_sessions": h,
                "level": level,
                "entity_code": entity,
                "slice": slice_,
                "origin_month": month,
                "measure": measure,
                "provenance": provenance,
                "value": value,
                "n": n,
                "n_pending": tally.n_pending,
                "n_refused": tally.n_refused,
                "n_flagged_input": n_flagged,
                "complete_through": tally.complete_through,
            }
        )

    def table(self) -> pa.Table:
        types = {
            "horizon_sessions": pa.int32(),
            "origin_month": pa.date32(),
            "value": pa.float64(),
            "n": pa.int32(),
            "n_pending": pa.int32(),
            "n_refused": pa.int32(),
            "n_flagged_input": pa.int32(),
            "complete_through": pa.date32(),
        }
        order = sorted(
            self.rows,
            key=lambda r: (
                r["series_code"],
                r["horizon_sessions"],
                r["level"],
                r["entity_code"] or "",
                r["slice"],
                r["origin_month"],
                r["measure"],
                r["provenance"],
            ),
        )
        return pa.table(
            {
                c: pa.array([r[c] for r in order], types.get(c, pa.string()))
                for c in ACCURACY_COLUMNS
            }
        )


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


# ---------------------------------------------------------------------------------------
# Variance
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _VarPair:
    entity_or_security: tuple[str | None, int | None]
    origin: date
    forecast: float
    realized: float
    input_dq: bool


def _variance_pairs(
    forecasts: pa.Table, lookup: Mapping[Key, Target]
) -> tuple[dict[Cell, _Tally], dict[Cell, list[_VarPair]], dict[tuple[Any, ...], float]]:
    tallies: dict[Cell, _Tally] = defaultdict(_Tally)
    pairs: dict[Cell, list[_VarPair]] = defaultdict(list)
    loss_prime: dict[tuple[Any, ...], float] = {}  # (series, key, provenance) → L_Q′
    seen: set[tuple[str, Key]] = set()
    for row in forecasts.to_pylist():
        key = _key(row)
        series = str(row["series_code"])
        if (series, key) in seen:
            raise InputError(f"two forecasts of {series} for {key}")
        seen.add((series, key))
        provenance = _check_provenance(row["provenance"])
        t = _target(lookup, key)
        status = t.status(VARIANCE_MEASURE)
        sv = np.asarray(row["session_variance"], dtype=np.float64)
        if sv.size != key[4] or not np.all(np.isfinite(sv)) or np.any(sv <= 0.0):
            raise InputError(
                f"{series} {key}: the forecast's session variances must be {key[4]} "
                "positive finite values"
            )
        pair: _VarPair | None = None
        if status == SCORED:
            assert t.covered is not None and t.variance is not None
            vc = float(np.sum(sv[t.covered]))
            pair = _VarPair((key[1], key[2]), key[3], vc, float(t.variance), bool(row["input_dq"]))
            loss_prime[(series, key, provenance)] = float(
                G.qlike_comparison([pair.realized], [pair.forecast])[0]
            )
        for s in _slices(bool(row["input_dq"]), bool(row["fallback"])):
            cell: Cell = (series, key[4], key[0], key[1], s, _month(key[3]), provenance)
            tallies[cell].saw(status, t.matured_on)
            if pair is not None:
                pairs[cell].append(pair)
    return tallies, pairs, loss_prime


def variance_accuracy(
    forecasts: pa.Table,
    lookup: Mapping[Key, Target],
    *,
    benchmark_of: Mapping[str, str],
    cadence: Cadence,
) -> pa.Table:
    """Accuracy aggregates of variance forecasts (module docstring; §9.1, §9.3).

    ``forecasts``: one row per series and (level, entity or security, origin, horizon),
    with ``series_code``, ``level``, ``entity_code``, ``security_id``, ``origin_date``,
    ``horizon_sessions``, ``provenance``, ``input_dq``, ``fallback`` and
    ``session_variance``, the list σ²_{t+k|t}, k = 1 … h. ``benchmark_of`` maps each
    challenger's code to its benchmark's; a benchmark is not in it. ``cadence`` is the
    origins' (daily or month-end), which sets the HAC lag floor.
    """
    tallies, pairs, loss_prime = _variance_pairs(forecasts, lookup)
    out = _Rows()
    by_key_series: dict[tuple[str, Key, str], dict[str, Any]] = {}
    for row in forecasts.to_pylist():
        by_key_series[(str(row["series_code"]), _key(row), row["provenance"])] = row
    for cell in sorted(tallies, key=_cell_order):
        tally = tallies[cell]
        ps = pairs.get(cell, [])
        f = np.array([p.forecast for p in ps])
        rv = np.array([p.realized for p in ps])
        flagged = sum(p.input_dq for p in ps)
        pos = rv > 0
        lq = G.qlike(rv[pos], f[pos]).tolist() if pos.any() else []
        out.add(
            cell,
            tally,
            "qlike",
            _mean(lq),
            len(lq),
            sum(p.input_dq for p, ok in zip(ps, pos, strict=True) if ok),
        )
        out.add(
            cell,
            tally,
            "qlike_prime",
            _mean(G.qlike_comparison(rv, f).tolist() if ps else []),
            len(ps),
            flagged,
        )
        out.add(
            cell, tally, "mse_var", _mean(G.mse(rv, f).tolist() if ps else []), len(ps), flagged
        )
        mz = _mz(rv, f)
        for name, value in zip(("mz_alpha", "mz_beta", "mz_r2"), mz, strict=True):
            out.add(
                cell,
                tally,
                name,
                value,
                len(ps) if value is not None else 0,
                flagged if value is not None else 0,
            )
        series = cell[0]
        if series in benchmark_of:
            stat, p, n_origins, n_pairs, n_fl = _dm_cell(
                cell, ps, by_key_series, benchmark_of[series], loss_prime, cadence
            )
            out.add(cell, tally, "dm_stat_vs_benchmark", stat, n_pairs, n_fl)
            out.add(cell, tally, "dm_p_vs_benchmark", p, n_pairs, n_fl)
    return out.table()


def _cell_order(cell: Cell) -> tuple[Any, ...]:
    series, h, level, entity, slice_, month, provenance = cell
    return (series, h, level, entity or "", slice_, month, provenance)


def _mz(rv: np.ndarray, f: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """The Mincer–Zarnowitz coefficients in levels, pooled; None where they do not exist
    (fewer than three pairs, or a realized or forecast value that does not vary)."""
    if rv.size < 3 or np.ptp(rv) == 0.0 or np.ptp(f) == 0.0:
        return None, None, None
    mz = G.mincer_zarnowitz(rv, f, form="levels", lags=0)
    return mz.intercept, mz.slope, mz.r_squared


def _dm_cell(
    cell: Cell,
    pairs: Sequence[_VarPair],
    rows: Mapping[tuple[str, Key, str], Mapping[str, Any]],
    benchmark: str,
    loss_prime: Mapping[tuple[Any, ...], float],
    cadence: Cadence,
) -> tuple[float | None, float | None, int, int, int]:
    """DM of the challenger against its benchmark over a cell's origins: d̄_t over the
    pairs both scored at t; None where the test does not exist."""
    series, h, level, entity, _slice, _month_, provenance = cell
    by_origin: dict[date, list[float]] = defaultdict(list)
    n_pairs = n_flagged = 0
    for p in pairs:
        key: Key = (level, p.entity_or_security[0], p.entity_or_security[1], p.origin, h)
        mine = loss_prime[(series, key, provenance)]
        theirs = loss_prime.get((benchmark, key, provenance))
        if theirs is None:
            continue
        by_origin[p.origin].append(mine - theirs)
        n_pairs += 1
        n_flagged += int(p.input_dq)
    origins = sorted(by_origin)
    d = np.array([float(np.mean(by_origin[o])) for o in origins])
    stat, p_less, _lags = _dm(d, h, cadence)
    return stat, p_less, len(origins), n_pairs, n_flagged


def _dm(d: np.ndarray, h: int, cadence: Cadence) -> tuple[float | None, float | None, int | None]:
    """Diebold–Mariano on the per-origin mean loss differences ``d`` of an h-session
    target, with HAC lags of at least ℓ_min (§9.3): the statistic, the one-sided p that
    the first forecast's loss is less, and the lags; None where the test does not exist
    (fewer than two origins, as many lags as origins, or no variation)."""
    t = d.size
    if t < 2:
        return None, None, None
    lags = G.newey_west_lag(t, lag_floor=hac_lag_floor(h, cadence))
    if lags >= t or np.ptp(d) == 0.0:
        return None, None, lags
    step = h if cadence == "daily" else math.ceil(h / 21)
    try:
        dm = G.diebold_mariano(d, lags=lags, horizon=step)
    except ValueError:
        return None, None, lags
    return dm.statistic, dm.p_less, lags


# ---------------------------------------------------------------------------------------
# The evaluation report: a challenger against its benchmark over a whole period (A8-5)
# ---------------------------------------------------------------------------------------

#: A series over a period: (series_code, horizon, level, entity_code, slice, provenance).
PeriodCell = tuple[str, int, str, str | None, str, str]


@dataclass
class PeriodLosses:
    """What a period's comparisons rest on, accumulated month by month so that a long
    period is never held whole (performance budgets): per series cell, the forecasts
    scored, pending and refused; per challenger cell, for each origin, the sums of the
    challenger's and the benchmark's QLIKE′ over the pairs both scored, and their
    count."""

    benchmark_of: dict[str, str]
    counts: dict[PeriodCell, list[int]] = field(default_factory=dict)
    paired: dict[PeriodCell, dict[date, list[float]]] = field(default_factory=dict)

    def merge(self, other: PeriodLosses) -> None:
        if other.benchmark_of != self.benchmark_of:
            raise InputError("a period's months must compare the same series")
        for cell, c in other.counts.items():
            mine = self.counts.setdefault(cell, [0, 0, 0])
            for i, v in enumerate(c):
                mine[i] += v
        for cell, by_origin in other.paired.items():
            into = self.paired.setdefault(cell, {})
            for origin, sums in by_origin.items():
                if origin in into:
                    raise InputError(f"{cell}: origin {origin} is in two months")
                into[origin] = list(sums)


def period_losses(
    forecasts: pa.Table, lookup: Mapping[Key, Target], *, benchmark_of: Mapping[str, str]
) -> PeriodLosses:
    """The losses of one batch of origins (a month) for :func:`comparisons`, from the
    forecasts and targets :func:`variance_accuracy` takes. A challenger's pair is the
    forecast of each key both it and its benchmark scored, in the challenger's slice."""
    tallies, pairs, loss_prime = _variance_pairs(forecasts, lookup)
    out = PeriodLosses(dict(benchmark_of))
    for cell, tally in tallies.items():
        series, h, level, entity, slice_, _month_, provenance = cell
        pc_: PeriodCell = (series, h, level, entity, slice_, provenance)
        ps = pairs.get(cell, [])
        counts = out.counts.setdefault(pc_, [0, 0, 0])
        counts[0] += len(ps)
        counts[1] += tally.n_pending
        counts[2] += tally.n_refused
        bench = benchmark_of.get(series)
        for p in ps:
            key: Key = (level, p.entity_or_security[0], p.entity_or_security[1], p.origin, h)
            if bench is None:
                continue
            mine = loss_prime[(series, key, provenance)]
            theirs = loss_prime.get((bench, key, provenance))
            if theirs is None:
                continue
            sums = out.paired.setdefault(pc_, {}).setdefault(p.origin, [0.0, 0.0, 0])
            sums[0] += mine
            sums[1] += theirs
            sums[2] += 1
    return out


#: A comparison's verdict: the challenger's QLIKE′ is significantly less than its
#: benchmark's at the report's level (``beats``), it is not (``does_not_beat``), or
#: the test does not exist (``not_testable``).
VERDICTS = ("beats", "does_not_beat", "not_testable")


def comparisons(losses: PeriodLosses, *, cadence: Cadence, alpha: float) -> list[dict[str, Any]]:
    """Each challenger against its benchmark over the period, per horizon, level,
    entity, slice and provenance (ADR 0003 decision 6, ADR 0007): the mean QLIKE′ of each
    over the pairs both scored, the Diebold–Mariano statistic on the per-origin mean
    differences with HAC lags of at least ℓ_min, its one-sided p, and the verdict at
    ``alpha``: ``beats`` when the challenger's mean is lower and p < ``alpha``
    (methodology §9.8, conditions 1 and 2). Live and backfilled are never pooled;
    ``fallback_with`` and ``fallback_without`` are the rows with and without a fallback.
    Counts are the challenger's: forecasts scored, pending and refused."""
    if not 0.0 < alpha < 0.5:
        raise InputError(f"a report's significance level is in (0, 0.5), got {alpha}")
    rows = []
    for cell in sorted(losses.counts, key=lambda c: (c[0], c[1], c[2], c[3] or "", c[4], c[5])):
        series, h, level, entity, slice_, provenance = cell
        bench = losses.benchmark_of.get(series)
        if bench is None:
            continue
        scored, pending, refused = losses.counts[cell]
        by_origin = losses.paired.get(cell, {})
        origins = sorted(by_origin)
        n_pairs = int(sum(by_origin[o][2] for o in origins))
        mine = sum(by_origin[o][0] for o in origins)
        theirs = sum(by_origin[o][1] for o in origins)
        d = np.array([(by_origin[o][0] - by_origin[o][1]) / by_origin[o][2] for o in origins])
        stat, p, lags = _dm(d, h, cadence)
        if stat is None or p is None:
            verdict = "not_testable"
        else:
            verdict = "beats" if p < alpha and mine < theirs else "does_not_beat"
        rows.append(
            {
                "challenger": series,
                "benchmark": bench,
                "horizon_sessions": h,
                "level": level,
                "entity_code": entity,
                "slice": slice_,
                "provenance": provenance,
                "n_origins": len(origins),
                "n_pairs": n_pairs,
                "n_scored": int(scored),
                "n_pending": int(pending),
                "n_refused": int(refused),
                "qlike_prime_challenger": mine / n_pairs if n_pairs else None,
                "qlike_prime_benchmark": theirs / n_pairs if n_pairs else None,
                "mean_difference": float(np.mean(d)) if d.size else None,
                "hac_lags": lags,
                "dm_stat": stat,
                "dm_p_less": p,
                "verdict": verdict,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------
# VaR
# ---------------------------------------------------------------------------------------


def var_accuracy(
    forecasts: pa.Table, lookup: Mapping[Key, Target], *, sessions: Sequence[date]
) -> pa.Table:
    """Accuracy aggregates of one-session VaR on daily origins (module docstring; §9.4).

    ``forecasts``: one row per series, (level, entity or security, origin) and tail
    probability, with ``series_code``, ``level``, ``entity_code``, ``security_id``,
    ``origin_date``, ``provenance``, ``input_dq``, ``fallback``, ``tail`` (a, 0.05 or
    0.01) and ``var``, the loss about the risk-free return, −q_a σ_{t+1|t} (positive).
    Targets are the one-session ones; the hit is the excess return below −``var``.
    ``sessions`` are the XNYS sessions, so that only hits on consecutive sessions make a
    transition.
    """
    position = {d: i for i, d in enumerate(sessions)}
    tallies: dict[tuple[Cell, float], _Tally] = defaultdict(_Tally)
    hits: dict[tuple[Cell, float], list[tuple[tuple[str | None, int | None], int, int, bool]]]
    hits = defaultdict(list)
    seen: set[tuple[str, Key, float]] = set()
    for row in forecasts.to_pylist():
        key = _key({**row, "horizon_sessions": 1})
        series = str(row["series_code"])
        tail = float(row["tail"])
        if tail not in _TAIL_NAMES:
            raise InputError(f"a VaR tail probability is 0.05 or 0.01, got {tail}")
        if (series, key, tail) in seen:
            raise InputError(f"two VaR forecasts of {series} at {tail} for {key}")
        seen.add((series, key, tail))
        var = float(row["var"])
        if not (math.isfinite(var) and var > 0.0):
            raise InputError(f"{series} {key}: VaR must be a positive finite loss, got {var}")
        provenance = _check_provenance(row["provenance"])
        t = _target(lookup, key)
        status = t.excess_status()
        if key[3] not in position:
            raise InputError(f"origin {key[3]} is not an XNYS session given")
        for s in _slices(bool(row["input_dq"]), bool(row["fallback"])):
            cell: Cell = (series, 1, key[0], key[1], s, _month(key[3]), provenance)
            tallies[(cell, tail)].saw(status, t.matured_on)
            if status == SCORED:
                assert t.excess_return is not None
                hits[(cell, tail)].append(
                    (
                        (key[1], key[2]),
                        position[key[3]],
                        int(t.excess_return < -var),
                        bool(row["input_dq"]),
                    )
                )
    out = _Rows()
    for cell, tail in sorted(tallies, key=lambda ct: (*_cell_order(ct[0]), ct[1])):
        tally = tallies[(cell, tail)]
        hs = hits.get((cell, tail), [])
        name = _TAIL_NAMES[tail]
        n = len(hs)
        flagged = sum(h[3] for h in hs)
        total = sum(h[2] for h in hs)
        out.add(cell, tally, f"var_hit_rate_{name}", total / n if n else None, n, flagged)
        out.add(
            cell,
            tally,
            f"kupiec_p_{name}",
            G.kupiec([h[2] for h in hs], alpha=tail).p_value if n else None,
            n,
            flagged,
        )
        counts = _transitions(hs)
        value = None
        if n and sum(counts) >= 1:
            value = G.christoffersen_counts(
                *counts, n=n, hits=total, alpha=tail
            ).conditional_coverage_p
        out.add(cell, tally, f"christoffersen_p_{name}", value, n, flagged)
    return out.table()


def _transitions(
    hits: Iterable[tuple[tuple[str | None, int | None], int, int, bool]],
) -> tuple[int, int, int, int]:
    """n₀₀, n₀₁, n₁₀, n₁₁ pooled over entities, a pair only on consecutive sessions."""
    by_entity: dict[tuple[str | None, int | None], dict[int, int]] = defaultdict(dict)
    for entity, k, hit, _ in hits:
        by_entity[entity][k] = hit
    n = [0, 0, 0, 0]
    for series in by_entity.values():
        for k, hit in series.items():
            nxt = series.get(k + 1)
            if nxt is not None:
                n[2 * hit + nxt] += 1
    return n[0], n[1], n[2], n[3]


# ---------------------------------------------------------------------------------------
# Fit diagnostics (§10)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FitDiagnosticsConfig:
    """The fit diagnostics' numbers (methodology §10; Appendix A, scope ``eval``):
    outside every model hash. ``reject_alpha`` is the level a test's rejection is
    counted at; ``phi_cap`` the version's persistence cap (``persistence_capped``)."""

    lb_lags: tuple[int, ...]
    archlm_lags: int
    reject_alpha: float
    phi_cap: float


#: Version 1: ``lb_lags`` 10 and 22, ``archlm_lags`` 5 (Appendix A); rejections at 5%;
#: ``us_vol_v1``'s ``phi_cap``.
FIT_DIAGNOSTICS_V1 = FitDiagnosticsConfig(
    lb_lags=(10, 22), archlm_lags=5, reject_alpha=0.05, phi_cap=0.995
)

#: The methods whose fits are GARCH-family (standardized residuals and a distribution).
GARCH_METHODS = ("garch_t", "gjr_skewt")
HAR_COEFFICIENTS = ("har_bd", "har_bw", "har_bm")
_QUANTILES = ((0.05, "q05"), (0.5, "q50"), (0.95, "q95"))


@dataclass(frozen=True)
class FitRecord:
    """One fit, as ``security_param`` (or ``param``) stores it, with its standardized
    residuals.

    ``params`` holds the contract's names (``alpha``, ``beta``, ``gamma``, ``kappa``,
    ``nu``, ``skew_lambda``, ``har_bd`` …). ``fallback_reason`` is None for an accepted
    fit. ``z`` is z_s = ε_s/σ_s over the fit window's valid sessions for an accepted
    GARCH-family fit (:func:`standardized_residuals`), else None.
    """

    series_code: str
    method: str
    level: str
    entity_code: str | None
    security_id: int | None
    refit_date: date
    converged: bool | None
    fallback_reason: str | None
    params: Mapping[str, float | None]
    z: np.ndarray | None = None


def standardized_residuals(params: Any, x: np.ndarray, initial: Any) -> np.ndarray:
    """z_s = (x_s − μ)/σ_s over the fit window (§10): norn's filter from the fit's initial
    state over ``x`` (NaN where a session has no valid return, advanced by its
    expectation), at the valid sessions only."""
    from norn.volatility.garch import filter_variance

    path = filter_variance(params, x, initial)
    ok = ~np.isnan(x)
    out: np.ndarray = (x[ok] - params.mu) / np.sqrt(path.variance[ok])
    return out


def per_fit(
    record: FitRecord, config: FitDiagnosticsConfig = FIT_DIAGNOSTICS_V1
) -> dict[str, float | None]:
    """One fit's statistics (§10): for an accepted GARCH-family fit, the Ljung–Box
    p-values on z and z² at each of ``lb_lags``, ARCH-LM's, the Engle–Ng joint test's
    (GJR only), KS on the PIT of z under the fitted law, and φ, its half-life
    ln ½/ln φ, ν and κ; for HAR, its coefficients. A statistic that cannot be computed
    (too few residuals, a series that does not vary) is None."""
    out: dict[str, float | None] = {}
    p = record.params
    if record.method in GARCH_METHODS:
        phi = _persistence(p)
        out["phi"] = phi
        out["half_life"] = (
            math.log(0.5) / math.log(phi) if phi is not None and 0.0 < phi < 1.0 else None
        )
        out["nu"] = p.get("nu")
        out["kappa"] = p.get("kappa")
        z = record.z
        names = [
            *(f"ljung_box_z_{lag}_p" for lag in config.lb_lags),
            *(f"ljung_box_sq_{lag}_p" for lag in config.lb_lags),
            "arch_lm_p",
            *(["sign_bias_p"] if record.method == "gjr_skewt" else []),
            "ks_pit_p",
        ]
        out.update(dict.fromkeys(names))
        if z is not None:
            for lag in config.lb_lags:
                out[f"ljung_box_z_{lag}_p"] = _attempt(lambda n=lag: G.ljung_box(z, lags=n).p_value)
                out[f"ljung_box_sq_{lag}_p"] = _attempt(
                    lambda n=lag: G.ljung_box(z * z, lags=n).p_value
                )
            out["arch_lm_p"] = _attempt(lambda: G.arch_lm(z, lags=config.archlm_lags).p_value)
            if record.method == "gjr_skewt":
                out["sign_bias_p"] = _attempt(lambda: G.engle_ng(z).joint_p)
            out["ks_pit_p"] = _attempt(lambda: G.ks_uniform(_pit(record)).p_value)
    elif record.method == "har_rv":
        for c in HAR_COEFFICIENTS:
            out[c] = p.get(c)
    return out


def _persistence(p: Mapping[str, float | None]) -> float | None:
    a, b, g, k = (p.get(n) for n in ("alpha", "beta", "gamma", "kappa"))
    if a is None or b is None:
        return None
    return a + b + (g or 0.0) * (k if k is not None else 0.5)


def _attempt(fn: Any) -> float | None:
    """A statistic, or None where it cannot be computed (the generic layer refused)."""
    try:
        return float(fn())
    except ValueError:
        return None


def _pit(record: FitRecord) -> np.ndarray:
    from norn.volatility.garch import skewt_cdf, standardized_t_cdf

    assert record.z is not None
    nu = record.params.get("nu")
    if nu is None:
        raise ValueError("no nu")
    if record.method == "gjr_skewt":
        zeta = record.params.get("skew_lambda")
        if zeta is None:
            raise ValueError("no skew")
        return skewt_cdf(record.z, nu, zeta)
    return standardized_t_cdf(record.z, nu)


def fit_diagnostics(
    records: Sequence[FitRecord], config: FitDiagnosticsConfig = FIT_DIAGNOSTICS_V1
) -> pa.Table:
    """Fit diagnostics as rows of the ``diagnostic`` dataset, scope ``fit``, without
    threshold and breach, which :func:`judge` adds (§10; ADR 0007 decision 2).

    **Per fit**, for aggregates (level ``aggregate``): each of :func:`per_fit`'s
    statistics, dated by the refit.

    **Across fits**, per series × level × refit date, pooled over the level's entities
    (entity null): ``n_fits``; ``nonconverged_share`` (of the fits the optimizer reported
    on); ``fallback_share`` and ``fallback_share_<reason>``; for each test,
    ``<test>_reject_share`` at ``reject_alpha`` over the fits it was computed on; the
    5%, 50% and 95% quantiles of φ, κ, ν (``phi_q50`` …) over accepted fits;
    ``persistence_capped_share`` (φ above ``phi_cap``); ``phi_change_median``, the median
    |φ − φ_previous| against each entity's previous accepted refit; and for HAR
    ``har_negative_share_<coefficient>``. A share or quantile over no fit is null.
    """
    rows: list[dict[str, Any]] = []
    previous: dict[tuple[str, str, str | None, int | None], float] = {}
    groups: dict[tuple[str, str, date], list[tuple[FitRecord, dict[str, float | None]]]]
    groups = defaultdict(list)
    for r in sorted(
        records,
        key=lambda r: (
            r.series_code,
            r.level,
            r.refit_date,
            r.entity_code or "",
            r.security_id or 0,
        ),
    ):
        stats_ = per_fit(r, config) if r.fallback_reason is None else {}
        groups[(r.series_code, r.level, r.refit_date)].append((r, stats_))
        if r.level == LEVEL_AGGREGATE:
            for name, value in stats_.items():
                rows.append(_diag(r.series_code, r.refit_date, name, r.level, r.entity_code, value))
    for (series, level, day), members in sorted(groups.items()):

        def add(
            name: str, value: float | None, key: tuple[str, date, str] = (series, day, level)
        ) -> None:
            rows.append(_diag(key[0], key[1], name, key[2], None, value))

        add("n_fits", float(len(members)))
        reported = [r for r, _ in members if r.converged is not None]
        add(
            "nonconverged_share",
            sum(1 for r in reported if not r.converged) / len(reported) if reported else None,
        )
        add("fallback_share", sum(1 for r, _ in members if r.fallback_reason) / len(members))
        reasons = sorted({r.fallback_reason for r, _ in members if r.fallback_reason})
        for reason in reasons:
            add(
                f"fallback_share_{reason}",
                sum(1 for r, _ in members if r.fallback_reason == reason) / len(members),
            )
        accepted = [(r, st) for r, st in members if r.fallback_reason is None]
        tests = sorted({k for _, st in accepted for k in st if k.endswith("_p")})
        for test in tests:
            values = [st[test] for _, st in accepted if st.get(test) is not None]
            add(
                f"{test[:-2]}_reject_share",
                sum(1 for v in values if v is not None and v < config.reject_alpha) / len(values)
                if values
                else None,
            )
        for stat in ("phi", "kappa", "nu"):
            spread = [float(v) for _, st in accepted if (v := st.get(stat)) is not None]
            for q, label in _QUANTILES:
                add(f"{stat}_{label}", float(np.quantile(spread, q)) if spread else None)
        phis = [(r, st["phi"]) for r, st in accepted if st.get("phi") is not None]
        if any(r.method in GARCH_METHODS for r, _ in members):
            add(
                "persistence_capped_share",
                sum(1 for _, v in phis if v is not None and v > config.phi_cap) / len(phis)
                if phis
                else None,
            )
            changes = []
            for r, v in phis:
                k = (r.series_code, r.level, r.entity_code, r.security_id)
                if k in previous and v is not None:
                    changes.append(abs(v - previous[k]))
            add("phi_change_median", float(np.median(changes)) if changes else None)
            for r, v in phis:
                if v is not None:
                    previous[(r.series_code, r.level, r.entity_code, r.security_id)] = v
        if any(r.method == "har_rv" for r, _ in members):
            for c in HAR_COEFFICIENTS:
                values = [st[c] for _, st in accepted if st.get(c) is not None]
                add(
                    f"har_negative_share_{c[4:]}",
                    sum(1 for v in values if v is not None and v < 0.0) / len(values)
                    if values
                    else None,
                )
    return pa.table(
        {
            "series_code": pa.array([r["series_code"] for r in rows], pa.string()),
            "origin_date": pa.array([r["origin_date"] for r in rows], pa.date32()),
            "scope": pa.array([r["scope"] for r in rows], pa.string()),
            "name": pa.array([r["name"] for r in rows], pa.string()),
            "level": pa.array([r["level"] for r in rows], pa.string()),
            "entity_code": pa.array([r["entity_code"] for r in rows], pa.string()),
            "value": pa.array([r["value"] for r in rows], pa.float64()),
        }
    )


def _diag(
    series: str, day: date, name: str, level: str, entity: str | None, value: float | None
) -> dict[str, Any]:
    if value is not None and not math.isfinite(value):
        raise InputError(f"fit diagnostic {name} of {series} on {day} is not finite: {value}")
    return {
        "series_code": series,
        "origin_date": day,
        "scope": "fit",
        "name": name,
        "level": level,
        "entity_code": entity,
        "value": value,
    }


def term_structure_gap(stored: Sequence[float], derived: Sequence[float]) -> float:
    """Term-structure consistency (§10): the largest |stored − derived|/derived over the
    horizons where a stored V_t(h) and the closed form's both exist."""
    s, d = np.asarray(stored, dtype=np.float64), np.asarray(derived, dtype=np.float64)
    if s.shape != d.shape or s.size == 0 or np.any(d <= 0.0):
        raise InputError("term-structure consistency needs matching positive horizons")
    return float(np.max(np.abs(s - d) / d))


# ---------------------------------------------------------------------------------------
# Evaluation statistics of a score run (scope ``evaluation``)
# ---------------------------------------------------------------------------------------

#: An evaluation row's name: the statistic, the horizon and the provenance, since the
#: ``diagnostic`` dataset has neither column and live and backfilled are never pooled.
_EVALUATION_NAME = re.compile(
    r"^(?P<base>[a-z][a-z0-9_]*?)_h(?P<h>[0-9]+)_(?P<prov>live|backfilled)$"
)


def evaluation_name(base: str, horizon: int, provenance: str) -> str:
    """``<statistic>_h<h>_<provenance>``, the name of a score run's whole-run statistic."""
    return f"{base}_h{horizon}_{_check_provenance(provenance)}"


def base_name(scope: str, name: str) -> str:
    """The statistic a row's name is of: an evaluation row's without its horizon and
    provenance, any other row's as it is."""
    if scope == "evaluation":
        m = _EVALUATION_NAME.match(name)
        if m is None:
            raise InputError(f"an evaluation diagnostic is <statistic>_h<h>_<provenance>: {name!r}")
        return m.group("base")
    return name


def evaluation_diagnostics(
    variance: pa.Table,
    var: pa.Table | None,
    lookup: Mapping[Key, Target],
    *,
    sessions: Sequence[date],
) -> pa.Table:
    """A score run's whole-run statistics (ADR 0007 decision 8's first thresholds), rows
    of the ``diagnostic`` dataset with scope ``evaluation`` and no date, per series ×
    level × horizon × provenance, pooled over every forecast of the run (slice ``all``):

    - ``n_forecasts``; ``pending_share`` and ``refused_share``, of the forecasts, for the
      variance measure; ``qlike`` (mean L_Q over the scored pairs with RV > 0);
      ``mz_beta`` and ``mz_beta_gap`` = |β − 1| (levels, pooled);
    - at one session, per tail (``95``, ``99``), from ``var``: ``var_hit_rate``,
      ``kupiec_p`` and ``christoffersen_p`` over every scored hit, transitions on
      consecutive sessions of one entity.

    ``variance`` and ``var`` are :func:`variance_accuracy`'s and :func:`var_accuracy`'s
    forecast tables. A statistic that does not exist is null."""
    rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in variance.to_pylist():
        key = _key(row)
        groups[
            (str(row["series_code"]), key[0], key[4], _check_provenance(row["provenance"]))
        ].append(row)
    for (series, level, h, provenance), members in sorted(groups.items()):
        f: list[float] = []
        rv: list[float] = []
        n_pending = n_refused = 0
        for row in members:
            key = _key(row)
            t = _target(lookup, key)
            status = t.status(VARIANCE_MEASURE)
            if status == PENDING:
                n_pending += 1
            elif status == REFUSED:
                n_refused += 1
            else:
                assert t.covered is not None and t.variance is not None
                sv = np.asarray(row["session_variance"], dtype=np.float64)
                f.append(float(np.sum(sv[t.covered])))
                rv.append(float(t.variance))
        n = len(members)
        fa, ra = np.array(f), np.array(rv)
        pos = ra > 0
        _, beta, _ = _mz(ra, fa)

        def add(
            base: str,
            value: float | None,
            key: tuple[str, str, int, str] = (series, level, h, provenance),
        ) -> None:
            rows.append(
                _evaluation_row(key[0], key[1], evaluation_name(base, key[2], key[3]), value)
            )

        add("n_forecasts", float(n))
        add("pending_share", n_pending / n)
        add("refused_share", n_refused / n)
        add("qlike", float(np.mean(G.qlike(ra[pos], fa[pos]))) if pos.any() else None)
        add("mz_beta", beta)
        add("mz_beta_gap", None if beta is None else abs(beta - 1.0))
    if var is not None:
        position = {d: i for i, d in enumerate(sessions)}
        hits: dict[
            tuple[str, str, str, float], list[tuple[tuple[str | None, int | None], int, int, bool]]
        ]
        hits = defaultdict(list)
        seen: set[tuple[str, str, str, float]] = set()
        for row in var.to_pylist():
            key = _key({**row, "horizon_sessions": 1})
            series, provenance, tail = (
                str(row["series_code"]),
                _check_provenance(row["provenance"]),
                float(row["tail"]),
            )
            if tail not in _TAIL_NAMES:
                raise InputError(f"a VaR tail probability is 0.05 or 0.01, got {tail}")
            group = (series, key[0], provenance, tail)
            seen.add(group)
            t = _target(lookup, key)
            if t.excess_status() == SCORED:
                assert t.excess_return is not None
                if key[3] not in position:
                    raise InputError(f"origin {key[3]} is not an XNYS session given")
                hits[group].append(
                    (
                        (key[1], key[2]),
                        position[key[3]],
                        int(t.excess_return < -float(row["var"])),
                        False,
                    )
                )
        for group in sorted(seen):
            series, level, provenance, tail = group
            hs = hits.get(group, [])
            name = _TAIL_NAMES[tail]
            n = len(hs)
            total = sum(x[2] for x in hs)
            counts = _transitions(hs)
            cc = None
            if n and sum(counts) >= 1:
                cc = G.christoffersen_counts(
                    *counts, n=n, hits=total, alpha=tail
                ).conditional_coverage_p
            for base, value in (
                (f"var_hit_rate_{name}", total / n if n else None),
                (
                    f"kupiec_p_{name}",
                    G.kupiec([x[2] for x in hs], alpha=tail).p_value if n else None,
                ),
                (f"christoffersen_p_{name}", cc),
            ):
                rows.append(
                    _evaluation_row(series, level, evaluation_name(base, 1, provenance), value)
                )
    return _diagnostic_table(rows)


def _evaluation_row(series: str, level: str, name: str, value: float | None) -> dict[str, Any]:
    if value is not None and not math.isfinite(value):
        raise InputError(f"evaluation diagnostic {name} of {series} is not finite: {value}")
    return {
        "series_code": series,
        "origin_date": None,
        "scope": "evaluation",
        "name": name,
        "level": level,
        "entity_code": None,
        "value": value,
    }


def _diagnostic_table(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    return pa.table(
        {
            "series_code": pa.array([r["series_code"] for r in rows], pa.string()),
            "origin_date": pa.array([r["origin_date"] for r in rows], pa.date32()),
            "scope": pa.array([r["scope"] for r in rows], pa.string()),
            "name": pa.array([r["name"] for r in rows], pa.string()),
            "level": pa.array([r["level"] for r in rows], pa.string()),
            "entity_code": pa.array([r["entity_code"] for r in rows], pa.string()),
            "value": pa.array([r["value"] for r in rows], pa.float64()),
        }
    )


# ---------------------------------------------------------------------------------------
# Thresholds (ADR 0007 decisions 7-8)
# ---------------------------------------------------------------------------------------

SCOPES = ("fit", "evaluation", "output")
Breach = Literal["above", "below"]


@dataclass(frozen=True)
class Threshold:
    """One threshold: a statistic of a scope (its base name, :func:`base_name`) is
    breached when its value is ``above`` or ``below`` ``value``."""

    scope: str
    name: str
    breach: Breach
    value: float

    def __post_init__(self) -> None:
        if self.scope not in SCOPES:
            raise InputError(f"a threshold's scope is one of {SCOPES}, got {self.scope!r}")
        if self.breach not in ("above", "below"):
            raise InputError(f"a threshold is breached above or below, got {self.breach!r}")
        if not (isinstance(self.value, int | float) and math.isfinite(self.value)):
            raise InputError(f"threshold {self.scope}.{self.name}: {self.value!r} is not a number")

    def breached(self, value: float) -> bool:
        return value > self.value if self.breach == "above" else value < self.value


@dataclass(frozen=True)
class DiagnosticsConfig:
    """The diagnostics configuration (ADR 0007 decision 7): the thresholds a run's
    statistics are judged against, and the fit diagnostics' own numbers. Outside every
    model hash; its hash is part of the run id, and the manifest records it whole
    (``diagnostics``)."""

    version: int
    thresholds: tuple[Threshold, ...]
    fit: FitDiagnosticsConfig = FIT_DIAGNOSTICS_V1

    def __post_init__(self) -> None:
        keys = [(t.scope, t.name) for t in self.thresholds]
        if len(set(keys)) != len(keys):
            raise InputError("a statistic has one threshold per scope")
        # One order, so that a configuration equals itself read back from its document.
        ordered = tuple(sorted(self.thresholds, key=lambda t: (t.scope, t.name)))
        object.__setattr__(self, "thresholds", ordered)

    def threshold(self, scope: str, name: str) -> Threshold | None:
        base = base_name(scope, name)
        for t in self.thresholds:
            if t.scope == scope and t.name == base:
                return t
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "thresholds": [
                {"scope": t.scope, "name": t.name, "breach": t.breach, "value": t.value}
                for t in sorted(self.thresholds, key=lambda t: (t.scope, t.name))
            ],
            "fit": {
                "lb_lags": list(self.fit.lb_lags),
                "archlm_lags": self.fit.archlm_lags,
                "reject_alpha": self.fit.reject_alpha,
                "phi_cap": self.fit.phi_cap,
            },
        }


def diagnostics_from_dict(
    doc: Any, where: str = "the diagnostics configuration"
) -> DiagnosticsConfig:
    """A configuration as :meth:`DiagnosticsConfig.as_dict` writes it (exit 3 if it is
    not one): every key present, nothing more."""
    try:
        if set(doc) != {"version", "thresholds", "fit"}:
            raise InputError(f"{where}: keys are version, thresholds and fit, got {sorted(doc)}")
        fit = doc["fit"]
        if set(fit) != {"lb_lags", "archlm_lags", "reject_alpha", "phi_cap"}:
            raise InputError(f"{where}: fit has lb_lags, archlm_lags, reject_alpha, phi_cap")
        thresholds = []
        for t in doc["thresholds"]:
            if set(t) != {"scope", "name", "breach", "value"}:
                raise InputError(f"{where}: a threshold has scope, name, breach and value: {t}")
            thresholds.append(Threshold(t["scope"], t["name"], t["breach"], float(t["value"])))
        if not isinstance(doc["version"], int) or doc["version"] < 1:
            raise InputError(f"{where}: version is a positive integer")
        return DiagnosticsConfig(
            version=doc["version"],
            thresholds=tuple(thresholds),
            fit=FitDiagnosticsConfig(
                lb_lags=tuple(int(x) for x in fit["lb_lags"]),
                archlm_lags=int(fit["archlm_lags"]),
                reject_alpha=float(fit["reject_alpha"]),
                phi_cap=float(fit["phi_cap"]),
            ),
        )
    except (TypeError, ValueError, KeyError) as exc:
        raise InputError(f"{where}: not a diagnostics configuration ({exc})") from exc


#: Version 1: the first thresholds (ADR 0007 decision 8), set at A8-4 and **to be
#: reviewed on the pilot at G3** (A11-1). Shares are of fits, of state rows or of
#: forecasts; p-values are of the whole run's test.
DIAGNOSTICS_V1 = DiagnosticsConfig(
    version=1,
    thresholds=(
        Threshold("fit", "nonconverged_share", "above", 0.05),
        Threshold("fit", "fallback_share", "above", 0.25),
        Threshold("fit", "persistence_capped_share", "above", 0.25),
        Threshold("fit", "ljung_box_sq_10_reject_share", "above", 0.25),
        Threshold("output", "fallback_share", "above", 0.25),
        Threshold("evaluation", "pending_share", "above", 0.02),
        Threshold("evaluation", "refused_share", "above", 0.10),
        Threshold("evaluation", "mz_beta_gap", "above", 0.5),
        Threshold("evaluation", "kupiec_p_95", "below", 0.01),
        Threshold("evaluation", "kupiec_p_99", "below", 0.01),
        Threshold("evaluation", "christoffersen_p_95", "below", 0.01),
        Threshold("evaluation", "christoffersen_p_99", "below", 0.01),
    ),
)


def judge(rows: pa.Table, config: DiagnosticsConfig) -> pa.Table:
    """``rows`` (the ``diagnostic`` dataset's columns, with or without ``threshold`` and
    ``breached``) judged under ``config``: ``threshold`` the statistic's, null where it
    has none; ``breached`` true where the value passes it, false otherwise and where the
    value is null (never null, ADR 0007 decision 10)."""
    base = rows.drop_columns(
        [c for c in ("threshold", "breached", "run_id") if c in rows.schema.names]
    )
    thresholds: list[float | None] = []
    breached: list[bool] = []
    for scope, name, value in zip(
        base["scope"].to_pylist(), base["name"].to_pylist(), base["value"].to_pylist(), strict=True
    ):
        if scope not in SCOPES:
            raise InputError(f"a diagnostic's scope is one of {SCOPES}, got {scope!r}")
        t = config.threshold(scope, name)
        thresholds.append(None if t is None else t.value)
        breached.append(t is not None and value is not None and t.breached(float(value)))
    return base.append_column("threshold", pa.array(thresholds, pa.float64())).append_column(
        "breached", pa.array(breached, pa.bool_())
    )


def breaches(judged: pa.Table) -> list[dict[str, Any]]:
    """The breached rows, as JSON-ready objects, in the table's order."""
    out = []
    for r in judged.filter(judged["breached"]).to_pylist():
        out.append(
            {
                "series_code": r["series_code"],
                "origin_date": None if r["origin_date"] is None else r["origin_date"].isoformat(),
                "scope": r["scope"],
                "name": r["name"],
                "level": r["level"],
                "entity_code": r["entity_code"],
                "value": r["value"],
                "threshold": r["threshold"],
            }
        )
    return out
