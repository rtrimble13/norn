"""Scoring a CMA model's runs: the realized long horizons, and the forecasts paired with
them (A8-6, norn#88; ADR 0003 decision 7, ADR 0007; methodology §9.1, §9.6).

**The forecasts** of a month-end origin t at h = 252·Y sessions, from a run's files:

- a class's annualized log return, ln(1 + G) of each ``exp_return_geo`` in ``cma``;
- a class's or an aggregate's annualized volatility, √(252·V_t(h)/h) of each variance in
  ``aggregate_forecast``, and the benchmark's, ``volatility`` of the trailing history.
  The volatility a CMA's row repeats is ``aggregate_forecast``'s and is scored once.

**The realized figures** are the class's own over the 12·Y months after t: 12 × the mean
of its monthly log total returns and the root of 12 × their sample variance. They are
:func:`norn.cma.trailing` at the last month-end of the window, so a forecast, its
benchmark and what happened are in one definition. A month without a return refuses both,
counted; none is filled.

**Delistings.** The market and the size buckets are the target aggregates (§4.3): fu's
imputed return enters on its landing session, and while one is missing the window is
pending, US equity's with the market's. An ETF proxy that closed has zero after its last
bar.

**Maturity.** 12·Y months end a few sessions from t + h. A figure is scored once both
have closed, the later being its ``matured_on`` (invariant 9).

**The aggregates' variance** is scored on daily returns too, as a volatility model's is:
QLIKE and the other measures of §9.3 against :func:`norn.aggregates.aggregate_targets`,
whose rows are the run's ``aggregate_target``. A class's is not: that dataset's
variance is of daily returns, which a Treasury bucket does not have.

The aggregates are read a calendar year at a time, and only the months the matured
windows need (:func:`norn.aggregates.target_history`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from norn import aggregates as AG
from norn import cma as C
from norn import cma_run as CR
from norn.artifacts.assemble import FALLBACK
from norn.data import READ_BATCH_SIZE, Source
from norn.errors import InputError, UsageError
from norn.evaluation import model as M
from norn.evaluation.track_record import MONTHS_PER_YEAR, Quantity, Vintage, months_of
from norn.model import AssetClassesConfig, UsCmaConfig, WalkForwardConfig
from norn.run import release
from norn.walkforward import Calendar

if TYPE_CHECKING:
    from norn.scoring import ModelMonths, ScoredRun

LEVEL_CLASS = "asset_class"
#: How far past the as-of the published calendar is read: whether it ends a month.
_AHEAD = timedelta(days=14)
#: Sessions between a member leaving and the day it is dropped, beyond its carry.
_AFTER_CARRY = timedelta(days=14)


@dataclass(frozen=True)
class Forecast:
    """One long-horizon forecast of a run (module docstring)."""

    series: str
    level: str
    entity: str
    origin: date
    horizon: int
    quantity: Quantity
    value: float
    provenance: str
    input_dq: bool | None = None
    fallback: bool | None = None
    #: V_t(h) itself, of an ``aggregate_forecast`` row.
    variance: float | None = None


def forecasts(run: ScoredRun, origins: set[date]) -> list[Forecast]:
    """The forecasts of ``run`` at ``origins``."""
    if not origins:
        return []
    within = (min(origins), max(origins))
    out: list[Forecast] = []
    figures = run.dataset(
        "cma", within, where=[("statistic", "in", ["exp_return_geo", "volatility"])]
    )
    for r in [] if figures is None else figures.to_pylist():
        if r["origin_date"] not in origins:
            continue
        key = (r["series_code"], LEVEL_CLASS, r["asset_class_code"], r["origin_date"],
               int(r["horizon_sessions"]))  # fmt: skip
        if r["statistic"] == "exp_return_geo":
            out.append(Forecast(*key, "return", math.log1p(r["value"]), run.provenance))
        elif r["series_code"] == CR.TRAILING:
            out.append(Forecast(*key, "volatility", float(r["value"]), run.provenance))
    variances = run.dataset("aggregate_forecast", within)
    for r in [] if variances is None else variances.to_pylist():
        if r["origin_date"] not in origins:
            continue
        h, v = int(r["horizon_sessions"]), float(r["variance"])
        out.append(
            Forecast(
                r["series_code"],
                r["level"],
                r["entity_code"],
                r["origin_date"],
                h,
                "volatility",
                math.sqrt(C.SESSIONS_PER_YEAR * v / h),
                run.provenance,
                bool(r["input_dq"]),
                bool(r["flags"] & FALLBACK),
                v,
            )
        )
    return out


# ---------------------------------------------------------------------------------------
# What was realized
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Windows:
    """The calendar of a score run's long horizons: where each window ends, where it has
    closed as of ``as_of``."""

    calendar: Calendar
    as_of: date

    @staticmethod
    def read(source: Source, first: date, as_of: date) -> tuple[Windows, dict[str, Any]]:
        got = source.calendar(first, as_of + _AHEAD)
        days = [
            d
            for d, is_open in zip(
                got.table["date"].to_pylist(), got.table["is_open"].to_pylist(), strict=True
            )
            if is_open
        ]
        return Windows(Calendar(tuple(days), as_of + _AHEAD), as_of), got.lineage

    @cached_property
    def month_ends(self) -> list[date]:
        """The month-ends closed as of the as-of."""
        flags = self.calendar.month_end.tolist()
        days = self.calendar.sessions
        return [d for d, m in zip(days, flags, strict=True) if m == 1 and d <= self.as_of]

    def end(self, origin: date, horizon: int) -> tuple[date, date] | None:
        """The window's last month-end and the day both it and t + h have closed, or None
        when they have not (module docstring)."""
        ends = self.month_ends
        if origin not in ends:
            raise InputError(f"a CMA origin is a month-end: {origin}")
        k = ends.index(origin) + months_of(horizon)
        s = self.calendar.index(origin) + horizon
        days = self.calendar.sessions
        if k >= len(ends) or s >= len(days) or days[s] > self.as_of:
            return None
        return ends[k], max(ends[k], days[s])


@dataclass
class Realized:
    """What the matured windows realized: the monthly returns of a model's classes and
    of the aggregates, and which windows wait on a delisting return."""

    classes: C.AssetClassReturns
    config: AssetClassesConfig
    pending: Sequence[Mapping[str, Any]]
    months: dict[tuple[str, str], C.ClassReturns] = field(default_factory=dict)

    def _aggregate_of(self, level: str, entity: str) -> str | None:
        """The aggregate a figure is of, by name: US equity's is the market."""
        if level == M.LEVEL_AGGREGATE:
            return next(n for n in self.classes.aggregate_months if AG.aggregate_code(n) == entity)
        proxy = next(c.proxy for c in self.config.classes if c.code == entity)
        return AG.MARKET if proxy == "market_aggregate" else None

    def _returns(self, level: str, entity: str) -> C.ClassReturns:
        got = self.months.get((level, entity))
        if got is None:
            if level == M.LEVEL_AGGREGATE:
                name = self._aggregate_of(level, entity)
                assert name is not None
                got = self.classes.aggregate_months[name]
            else:
                got = self.classes.series(entity)
                closed = self.classes.closed.get(entity)
                if closed is not None:
                    got = closed_after(got, closed)
            self.months[(level, entity)] = got
        return got

    def waits(self, level: str, entity: str, origin: date, end: date) -> bool:
        """Whether a member whose last bar is in [``origin``, ``end``) has no return yet."""
        name = self._aggregate_of(level, entity)
        return name is not None and any(
            AG._applies(name, p["bucket"]) and origin <= p["last_bar"] < end for p in self.pending
        )

    def of(
        self, level: str, entity: str, last_month: date, horizon: int
    ) -> C.Trailing | C.TrailingRefused:
        """The realized figures of the window ending at the month-end ``last_month``."""
        years = months_of(horizon) // MONTHS_PER_YEAR
        return C.trailing(self._returns(level, entity), last_month, years)


def closed_after(returns: C.ClassReturns, last_bar: date) -> C.ClassReturns:
    """A closed ETF's months: zero in every month after its last bar's (ADR 0003)."""
    r = returns.r.copy()
    reason = list(returns.reason)
    for k, m in enumerate(returns.month_end):
        if (m.year, m.month) > (last_bar.year, last_bar.month):
            r[k], reason[k] = 0.0, None
    return replace(returns, r=r, reason=tuple(reason))


# ---------------------------------------------------------------------------------------
# Paired
# ---------------------------------------------------------------------------------------


@dataclass
class CmaScored:
    """What a score run scores of its CMA models: each model's vintages, and its
    aggregates' variance forecasts paired with their daily targets."""

    vintages: dict[str, list[Vintage]] = field(default_factory=dict)
    variance: dict[str, M.VariancePairs] = field(default_factory=dict)
    targets: list[pa.Table] = field(default_factory=list)
    refused: dict[str, int] = field(default_factory=dict)
    lineage: list[dict[str, Any]] = field(default_factory=list)
    not_matured: int = 0

    def refuse(self, name: str) -> None:
        self.refused[name] = self.refused.get(name, 0) + 1


def _source_of(asked: Mapping[str, ModelMonths]) -> WalkForwardConfig:
    """The one configuration the models' aggregates are built on."""
    given: dict[str, WalkForwardConfig] = {}
    for spec, mm in asked.items():
        config = mm.runs[0].model.config
        assert isinstance(config, UsCmaConfig)
        given[spec] = CR._source_config(config)
    first = next(iter(given.values()))
    for wf in given.values():
        if (wf.aggregates, wf.realized, wf.universe) != (
            first.aggregates,
            first.realized,
            first.universe,
        ):
            raise UsageError(
                f"{', '.join(given)}: their aggregates are not the same, so they have no one "
                "realized target: score them apart"
            )
    return first


def score_cma(
    source: Source,
    asked: Mapping[str, ModelMonths],
    as_of: date,
    batch_size: int = READ_BATCH_SIZE,
) -> CmaScored:
    """Every matured forecast of the CMA models ``asked``, paired (module docstring)."""
    out = CmaScored()
    wf = _source_of(asked)
    first = min(min(mm.origins) for mm in asked.values())
    windows, block = Windows.read(source, first - timedelta(days=14), as_of)
    out.lineage.append(block)
    matured: dict[str, list[tuple[Forecast, date, date]]] = {}
    for spec, mm in asked.items():
        matured[spec] = []
        for run in mm.runs:
            for f in forecasts(run, set(run.origins()) & set(mm.origins)):
                closed = windows.end(f.origin, f.horizon)
                if closed is None:
                    out.not_matured += 1
                else:
                    matured[spec].append((f, *closed))
    every = [m for one in matured.values() for m in one]
    if not every:
        return out

    begin = min(f.origin for f, _, _ in every)
    end = max(matured_on for _, _, matured_on in every)
    after = windows.month_ends[windows.month_ends.index(begin) + 1]
    # A member that left is known to have by its carry's end: read on to it, so that a
    # window it left in is pending and not scored on a carried zero.
    through = min(as_of, end + timedelta(days=wf.aggregates.halt_carry_max_days) + _AFTER_CARRY)
    through = max(d for d in windows.calendar.sessions if d <= through)
    aggs, members = AG.target_history(
        source,
        C.aggregates_start(after),
        through,
        wf.aggregates,
        wf.realized,
        wf.universe,
        batch_size=batch_size,
    )
    out.lineage += aggs.lineage
    release()
    left = sorted({int(s) for s in aggs.delistings["security_id"].to_pylist()})
    if left:
        fu = source.delisting_returns(left, aggs.sessions[0], as_of)
        out.lineage.append(fu.lineage)
        returns = fu.table
    else:
        returns = _NO_RETURNS
    joined = AG.pending_delistings(aggs.delistings, returns)
    pending = [r for r in joined.to_pylist() if r["pending"]]
    target = replace(AG.with_delisting_returns(aggs, returns), lineage=[])

    for spec, mm in asked.items():
        if not matured[spec]:
            continue
        config = mm.runs[0].model.config
        assert isinstance(config, UsCmaConfig)
        classes = C.asset_class_returns(
            source,
            after,
            end,
            config.asset_classes,
            aggregates_config=wf.aggregates,
            realized=wf.realized,
            universe=wf.universe,
            market=target,
        )
        out.lineage += classes.lineage
        realized = Realized(classes, config.asset_classes, pending)
        out.vintages[spec] = [
            _vintage(f, last_month, matured_on, realized, out)
            for f, last_month, matured_on in matured[spec]
        ]
        release()
    _score_variance(matured, aggs, members, returns, as_of, out)
    return out


_NO_RETURNS = pa.table(
    {
        "security_id": pa.array([], pa.int64()),
        "date": pa.array([], pa.date32()),
        "return_imputed": pa.array([], pa.bool_()),
        "total_return": pa.array([], pa.float64()),
    }
)


def _vintage(
    f: Forecast, last_month: date, matured_on: date, realized: Realized, out: CmaScored
) -> Vintage:
    pending = realized.waits(f.level, f.entity, f.origin, matured_on)
    value: float | None = None
    if not pending:
        got = realized.of(f.level, f.entity, last_month, f.horizon)
        if isinstance(got, C.TrailingRefused):
            out.refuse(f"{f.quantity}_{got.reason.value}")
        else:
            value = got.mu if f.quantity == "return" else math.sqrt(got.variance)
    return Vintage(
        f.series,
        f.level,
        f.entity,
        f.origin,
        f.horizon,
        f.quantity,
        f.value,
        f.provenance,
        matured_on,
        value,
        pending,
        f.input_dq,
        f.fallback,
    )


def _score_variance(
    matured: Mapping[str, Sequence[tuple[Forecast, date, date]]],
    aggs: AG.Aggregates,
    members: AG.Members,
    returns: pa.Table,
    as_of: date,
    out: CmaScored,
) -> None:
    """The aggregates' variance forecasts against their daily targets, V_t(h) spread evenly
    over the window's sessions (§9.1)."""
    names = {AG.aggregate_code(n): n for n in AG._names_of(aggs)}
    mine = {
        spec: [f for f, _, _ in rows if f.level == M.LEVEL_AGGREGATE]
        for spec, rows in matured.items()
    }
    requests = sorted({(names[f.entity], f.origin, f.horizon) for fs in mine.values() for f in fs})
    if not requests:
        return
    targets = AG.aggregate_targets(aggs, returns, requests, as_of, members=members)
    if targets.table.num_rows:
        out.targets.append(targets.artifact())
    for r in targets.refusals.to_pylist():
        out.refuse(f"{r['measure']}_{r['reason']}")
    frame = M.target_lookup(aggregate=targets)
    for spec, fs in mine.items():
        if not fs:
            continue
        table = pa.table(
            {
                "series_code": pa.array([f.series for f in fs], pa.string()),
                "level": pa.array([f.level for f in fs], pa.string()),
                "entity_code": pa.array([f.entity for f in fs], pa.string()),
                "security_id": pa.nulls(len(fs), pa.int64()),
                "origin_date": pa.array([f.origin for f in fs], pa.date32()),
                "horizon_sessions": pa.array([f.horizon for f in fs], pa.int64()),
                "provenance": pa.array([f.provenance for f in fs], pa.string()),
                "input_dq": pa.array([bool(f.input_dq) for f in fs], pa.bool_()),
                "fallback": pa.array([bool(f.fallback) for f in fs], pa.bool_()),
                "session_variance": pa.array(
                    [np.full(f.horizon, (f.variance or 0.0) / f.horizon) for f in fs],
                    pa.list_(pa.float64()),
                ),
            }
        )
        out.variance[spec] = M.pair_variance(table, frame)
