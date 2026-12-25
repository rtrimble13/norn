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

**VaR and ES** (:func:`var_accuracy`, §9.4). At one session, on daily origins: hit
I = 1{r_{t+1} < −VaR_t}, r the realized log total return. VaR is about the risk-free
log return (§6.11), VaR_t = −(F_t(1) + q_a σ_{t+1|t}), and F_t(1) is the session's ρ, so
the hit is x_{t+1} < q_a σ_{t+1|t} with x the excess return: the forecast is given as
the loss about the risk-free return, −q_a σ, and scored against the target's excess
form (*made exact at A8-4*). Per tail probability a (suffix ``95`` for 0.05, ``99`` for
0.01):
``var_hit_rate``, ``kupiec_p``, and ``christoffersen_p`` (conditional coverage), the
transitions pooled over securities, each security's hits on consecutive sessions only;
``es_z2``, Acerbi and Székely's Z2, and ``es_z2_p``, its simulated p-value (:class:`_Z2`).
The ten-day figures are the same over origins ten sessions apart (*A8-6*).

**Cells.** One row per series × horizon × level × entity (null: pooled over securities)
× slice × month of origin × measure × provenance. Provenance is the forecast's,
``live`` or ``backfilled``, and is never pooled (invariant 8). Slices: ``all``,
``input_clean`` and ``input_flagged`` (``input_dq``), ``fallback_without`` and
``fallback_with``, and those of the labels given (:class:`Labels`: regime, size and
liquidity, :mod:`norn.slices`). Every row carries ``n`` (the pairs its value uses), ``n_pending``,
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
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date, timedelta
from functools import cached_property, lru_cache
from typing import Any, Literal, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray
from scipy import sparse

from norn.aggregates import AggregateTargets
from norn.errors import InputError
from norn.evaluation import generic as G
from norn.realized import VARIANCE_MEASURE, Targets

Cadence = Literal["daily", "month_end"]

SCORED, PENDING, REFUSED = "scored", "pending", "refused"
LEVEL_SECURITY, LEVEL_AGGREGATE = "security", "aggregate"
PROVENANCES = ("live", "backfilled")

#: The slices every forecast row gives (ADR 0007 decision 6), by the names fafnir's
#: ``accuracy.slice`` takes; the regime, size and liquidity ones are the labels'.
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
#: The VaR tail probabilities scored.
TAILS = tuple(_TAIL_NAMES)

#: The ES backtest's simulation (§9.4): ``es_sim_draws`` and its seed.
ES_DRAWS, ES_SEED = 10_000, 20_261_225
# The points of a tail, as shares of its probability, at which its law is computed;
# between them the simulation interpolates in the logarithm.
_TAIL_SHARES = np.geomspace(1e-7, 1.0, 65)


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
# Targets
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


# A key as one integer, so that forecasts and targets join by sorting: the entity (a
# security_id, or an aggregate's place in the frame's names above _AGGREGATE_BASE), the
# origin in days since 1970, the horizon.
_ORIGIN_BITS, _HORIZON_BITS = 16, 12
_AGGREGATE_BASE = 1 << 33

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


_EPOCH = date(1970, 1, 1)


def _day_number(day: date) -> int:
    return (day - _EPOCH).days


def _date_of(number: int) -> date:
    return _EPOCH + timedelta(days=int(number))


def _pack(entity: IntArray, origin: IntArray, horizon: IntArray) -> IntArray:
    if entity.size and (
        entity.min() < 0
        or origin.min() < 0
        or origin.max() >= 1 << _ORIGIN_BITS
        or horizon.min() < 1
        or horizon.max() >= 1 << _HORIZON_BITS
    ):
        raise InputError("a key's security_id, origin or horizon is outside the range scored")
    out: IntArray = (((entity << _ORIGIN_BITS) | origin) << _HORIZON_BITS) | horizon
    return out


def _column(table: pa.Table, name: str, dtype: Any) -> NDArray[Any]:
    """A column as an array of ``dtype``; a null is NaN in a float, refused elsewhere."""
    c = table[name]
    if pa.types.is_date32(c.type):
        c = c.cast(pa.int32())
    if c.null_count:
        if not np.issubdtype(dtype, np.floating):
            raise InputError(f"{name} is null in {c.null_count} row(s)")
        c = pc.fill_null(c.cast(pa.float64()), math.nan)
    if isinstance(c, pa.ChunkedArray):
        c = c.combine_chunks()
    out: NDArray[Any] = np.asarray(c.to_numpy(zero_copy_only=False)).astype(dtype)
    return out


@dataclass(frozen=True)
class TargetFrame:
    """The targets of a set of keys, as sorted columns. ``frame[key]`` is one of them as
    a :class:`Target`. A value refused or pending is NaN; ``covered_at`` is where the
    target's covered sessions start in ``covered`` (−1 while pending)."""

    names: tuple[str, ...]  # the aggregates' codes
    key: IntArray
    matured_on: IntArray
    pending: BoolArray
    log_return: FloatArray
    variance: FloatArray
    excess_return: FloatArray
    covered_at: IntArray
    covered: BoolArray

    @staticmethod
    def build(rows: Sequence[tuple[Key, Target]]) -> TargetFrame:
        """A frame from targets by key; of two for one key the first stands."""
        names = tuple(sorted({k[1] for k, _ in rows if k[0] == LEVEL_AGGREGATE and k[1]}))
        place = {n: _AGGREGATE_BASE + i for i, n in enumerate(names)}
        n = len(rows)
        entity = np.empty(n, dtype=np.int64)
        at = np.full(n, -1, dtype=np.int64)
        flat: list[NDArray[Any]] = []
        size = 0
        for i, (k, t) in enumerate(rows):
            entity[i] = place[str(k[1])] if k[0] == LEVEL_AGGREGATE else int(k[2] or 0)
            if t.covered is not None:
                if t.covered.size != k[4]:
                    raise InputError(f"the target of {k} covers {t.covered.size} sessions")
                at[i] = size
                size += t.covered.size
                flat.append(t.covered)
        origin = np.array([_day_number(k[3]) for k, _ in rows], dtype=np.int64)
        horizon = np.array([k[4] for k, _ in rows], dtype=np.int64)

        def values(name: str) -> FloatArray:
            got = (getattr(t, name) for _, t in rows)
            return np.array([math.nan if v is None else v for v in got], dtype=np.float64)

        return TargetFrame._sorted(
            names,
            _pack(entity, origin, horizon),
            np.array([_day_number(t.matured_on) for _, t in rows], dtype=np.int64),
            np.array([t.pending for _, t in rows], dtype=np.bool_),
            values("log_return"),
            values("variance"),
            values("excess_return"),
            at,
            np.concatenate(flat).astype(np.bool_) if flat else np.zeros(0, dtype=np.bool_),
        )

    @staticmethod
    def _sorted(
        names: tuple[str, ...],
        key: IntArray,
        matured_on: IntArray,
        pending: BoolArray,
        log_return: FloatArray,
        variance: FloatArray,
        excess_return: FloatArray,
        covered_at: IntArray,
        covered: BoolArray,
    ) -> TargetFrame:
        unique, first = np.unique(key, return_index=True)
        return TargetFrame(
            names,
            unique,
            matured_on[first],
            pending[first],
            log_return[first],
            variance[first],
            excess_return[first],
            covered_at[first],
            covered,
        )

    @staticmethod
    def of_securities(targets: Targets) -> TargetFrame:
        """The frame of a score run's security targets: scored and pending rows, and the
        requests whose two measures were refused (no row, but a status)."""
        t, r = targets.table, targets.refusals
        n, m = t.num_rows, r.num_rows
        key = [
            _pack(
                _column(x, "security_id", np.int64),
                _column(x, "origin_date", np.int64),
                _column(x, "horizon_sessions", np.int64),
            )
            for x in (t, r)
        ]
        pending = _column(t, "pending", np.bool_)
        at = np.full(n + m, -1, dtype=np.int64)
        flat: list[NDArray[Any]] = []
        size = 0
        for i, row in enumerate(
            zip(
                t["security_id"].to_pylist(),
                t["origin_date"].to_pylist(),
                t["horizon_sessions"].to_pylist(),
                strict=True,
            )
        ):
            if pending[i]:
                continue
            covered = targets.covered[row]
            at[i] = size
            size += covered.size
            flat.append(covered)
        none = np.full(m, math.nan)
        return TargetFrame._sorted(
            (),
            np.concatenate(key),
            np.concatenate([_column(x, "matured_on", np.int64) for x in (t, r)]),
            np.concatenate([pending, np.zeros(m, dtype=np.bool_)]),
            np.concatenate([_column(t, "realized_log_return", np.float64), none]),
            np.concatenate([_column(t, "realized_variance", np.float64), none]),
            np.concatenate([_column(t, "realized_excess_log_return", np.float64), none]),
            at,
            np.concatenate(flat) if flat else np.zeros(0, dtype=np.bool_),
        )

    def __getitem__(self, key: Key) -> Target:
        entity = int(key[2] or 0)
        if key[0] == LEVEL_AGGREGATE:
            if key[1] not in self.names:
                raise KeyError(key)
            entity = _AGGREGATE_BASE + self.names.index(str(key[1]))
        packed = _pack(
            np.array([entity], dtype=np.int64),
            np.array([_day_number(key[3])], dtype=np.int64),
            np.array([key[4]], dtype=np.int64),
        )
        i = int(np.searchsorted(self.key, packed[0]))
        if i >= self.key.size or self.key[i] != packed[0]:
            raise KeyError(key)

        def value(v: FloatArray) -> float | None:
            return None if math.isnan(v[i]) else float(v[i])

        at = int(self.covered_at[i])
        return Target(
            _date_of(self.matured_on[i]),
            bool(self.pending[i]),
            value(self.log_return),
            value(self.variance),
            None if at < 0 else self.covered[at : at + key[4]],
            value(self.excess_return),
        )


def target_lookup(
    security: Targets | None = None, aggregate: AggregateTargets | None = None
) -> TargetFrame:
    """Every target of a score run by key: scored and pending rows, and the requests
    whose two measures were refused (no row, but a status)."""
    if aggregate is None:
        return TargetFrame.build([]) if security is None else TargetFrame.of_securities(security)
    rows: list[tuple[Key, Target]] = []
    for r in aggregate.table.to_pylist():
        h = int(r["horizon_sessions"])
        rows.append(
            (
                (LEVEL_AGGREGATE, r["entity_code"], None, r["origin_date"], h),
                Target(
                    r["matured_on"],
                    bool(r["pending"]),
                    r["realized_log_return"],
                    r["realized_variance"],
                    None
                    if r["pending"]
                    else aggregate.covered[(r["aggregate"], r["origin_date"], h)],
                    r["realized_excess_log_return"],
                ),
            )
        )
    for r in aggregate.refusals.to_pylist():
        rows.append(
            (
                (
                    LEVEL_AGGREGATE,
                    r["entity_code"],
                    None,
                    r["origin_date"],
                    int(r["horizon_sessions"]),
                ),
                Target(r["matured_on"], False, None, None, None),
            )
        )
    built = TargetFrame.build(rows)
    if security is None:
        return built
    s = TargetFrame.of_securities(security)
    shifted = np.where(built.covered_at < 0, -1, built.covered_at + s.covered.size)
    return TargetFrame._sorted(
        built.names,
        np.concatenate([s.key, built.key]),
        np.concatenate([s.matured_on, built.matured_on]),
        np.concatenate([s.pending, built.pending]),
        np.concatenate([s.log_return, built.log_return]),
        np.concatenate([s.variance, built.variance]),
        np.concatenate([s.excess_return, built.excess_return]),
        np.concatenate([s.covered_at, shifted]),
        np.concatenate([s.covered, built.covered]),
    )


#: What the functions below take for targets: a frame, or a plain mapping by key.
Lookup = TargetFrame | Mapping[Key, Target]


def _frame(lookup: Lookup) -> TargetFrame:
    return lookup if isinstance(lookup, TargetFrame) else TargetFrame.build(list(lookup.items()))


# ---------------------------------------------------------------------------------------
# Pairs
# ---------------------------------------------------------------------------------------

_IS_SCORED, _IS_PENDING, _IS_REFUSED = 0, 1, 2


class Labels(Protocol):
    """The slices of an origin and an entity that no forecast row carries
    (:class:`norn.slices.OriginSlices`). ``dimensions``: each dimension's name and its
    slices'; :meth:`codes`: per dimension, each row's place among its slices, −1 where
    the dimension has none for the row."""

    @property
    def dimensions(self) -> Mapping[str, tuple[str, ...]]: ...

    def codes(
        self, security: BoolArray, entity: IntArray, origin: IntArray
    ) -> dict[str, NDArray[np.int8]]: ...


@dataclass(frozen=True)
class _Rows:
    """What a variance forecast and a VaR forecast have in common, one row each, joined
    to its target: columns, so that a month of every security fits the memory cap."""

    series: tuple[str, ...]
    names: tuple[str, ...]
    dimensions: Mapping[str, tuple[str, ...]]
    s: IntArray  # the series' place in ``series``
    horizon: IntArray
    entity: IntArray  # as in a packed key
    origin: IntArray
    provenance: NDArray[np.int8]
    status: NDArray[np.int8]
    matured_on: IntArray
    input_dq: BoolArray
    fallback: BoolArray
    codes: Mapping[str, NDArray[np.int8]]

    @property
    def size(self) -> int:
        return int(self.s.size)

    def key(self) -> IntArray:
        return _pack(self.entity, self.origin, self.horizon)

    def entities_by_origin(self) -> dict[date, int]:
        """How many entities have a forecast at each origin."""
        both = np.unique((self.entity << _ORIGIN_BITS) | self.origin)
        origin, n = np.unique(both & ((1 << _ORIGIN_BITS) - 1), return_counts=True)
        return {_date_of(o): int(c) for o, c in zip(origin.tolist(), n.tolist(), strict=True)}

    def describe(self, i: int) -> str:
        """Row ``i``'s series and key, for a refusal."""
        e = int(self.entity[i])
        who = self.names[e - _AGGREGATE_BASE] if e >= _AGGREGATE_BASE else f"security {e}"
        return (
            f"{self.series[int(self.s[i])]} for {who} at {_date_of(self.origin[i])} over "
            f"{int(self.horizon[i])} session(s)"
        )


@dataclass(frozen=True)
class VariancePairs(_Rows):
    """Variance forecasts joined to their targets: V^c, RV and L_Q′ (NaN unless scored)."""

    forecast: FloatArray
    realized: FloatArray
    loss: FloatArray


@dataclass(frozen=True)
class Hits(_Rows):
    """VaR and ES forecasts joined to their targets: the tail's place in :data:`TAILS`,
    the origin's place among the sessions, the hit (False unless scored), what the hit
    adds to Z2's sum, x/ES (0 without one), VaR/ES, and the standardized law the two
    were made from (ν infinite: the Normal)."""

    tail: NDArray[np.int8]
    position: IntArray
    hit: BoolArray
    excess_share: FloatArray
    var_share: FloatArray
    nu: FloatArray
    skew: FloatArray

    @cached_property
    def _laws(self) -> tuple[IntArray, list[FloatArray]]:
        """Each row's law, and per tail a the curve of each: x/(a ES) for a return at
        a·v of the law's probability, v over ``_TAIL_SHARES``. With VaR = −q_a σ it is
        F⁻¹(a v)/(−q_a) · VaR/ES/a."""
        from norn.volatility.garch import standardized_quantiles

        both, law = np.unique(self.nu + 1j * self.skew, return_inverse=True)
        curves = []
        for k, a in enumerate(TAILS):
            q = standardized_quantiles(a * _TAIL_SHARES, both.real, both.imag)
            share = np.zeros(both.size)
            i = np.flatnonzero(self.tail == k)
            share[law[i]] = self.var_share[i]
            curves.append(-q / q[:, -1:] * share[:, None] / a)
        return law.astype(np.int64), curves


def concat[R: _Rows](parts: Sequence[R]) -> R:
    """Batches of pairs as one. The aggregates are renumbered over their union."""
    if not parts:
        raise InputError("no pairs")
    if len(parts) == 1:
        return parts[0]
    series = tuple(dict.fromkeys(c for p in parts for c in p.series))
    names = tuple(sorted({n for p in parts for n in p.names}))
    dimensions = parts[0].dimensions
    if any(dict(p.dimensions) != dict(dimensions) for p in parts):
        raise InputError("batches of pairs carry different slices")
    columns: dict[str, Any] = {}
    for f in fields(parts[0]):
        if f.name in ("series", "names", "dimensions"):
            continue
        if f.name == "codes":
            columns[f.name] = {
                d: np.concatenate([p.codes[d] for p in parts]) for d in parts[0].codes
            }
            continue
        columns[f.name] = np.concatenate([getattr(p, f.name) for p in parts])
    columns["s"] = np.concatenate(
        [np.array([series.index(c) for c in p.series], dtype=np.int64)[p.s] for p in parts]
    )
    if names:
        moved = []
        for p in parts:
            place = np.array([names.index(n) for n in p.names], dtype=np.int64)
            e = p.entity.copy()
            agg = e >= _AGGREGATE_BASE
            e[agg] = _AGGREGATE_BASE + place[e[agg] - _AGGREGATE_BASE]
            moved.append(e)
        columns["entity"] = np.concatenate(moved)
    out = type(parts[0])(series=series, names=names, dimensions=dimensions, **columns)
    return out


def _join(
    forecasts: pa.Table, horizon: IntArray, targets: TargetFrame, labels: Labels | None
) -> tuple[dict[str, Any], IntArray]:
    """The columns :class:`_Rows` holds but ``status``, and each row's target."""
    n = forecasts.num_rows
    level = pc.dictionary_encode(forecasts["level"].combine_chunks())
    levels = level.dictionary.to_pylist()
    for lv in levels:
        if lv not in (LEVEL_SECURITY, LEVEL_AGGREGATE):
            raise InputError(f"a forecast's level is security or aggregate, got {lv!r}")
    is_security = np.array([lv == LEVEL_SECURITY for lv in levels], dtype=np.bool_)[
        level.indices.to_numpy(zero_copy_only=False)
    ]
    sid = forecasts["security_id"].combine_chunks()
    code = forecasts["entity_code"].combine_chunks()
    has_sid = np.asarray(pc.is_valid(sid).to_numpy(zero_copy_only=False), dtype=np.bool_)
    has_code = np.asarray(pc.is_valid(code).to_numpy(zero_copy_only=False), dtype=np.bool_)
    if np.any(is_security & (~has_sid | has_code)):
        raise InputError("a security forecast names its security_id and no entity_code")
    if np.any(~is_security & (has_sid | ~has_code)):
        raise InputError("an aggregate forecast names its entity_code and no security_id")
    entity = np.zeros(n, dtype=np.int64)
    if is_security.any():
        entity[is_security] = pc.fill_null(sid.cast(pa.int64()), 0).to_numpy()[is_security]
    names = targets.names
    if not is_security.all():
        place = {c: _AGGREGATE_BASE + i for i, c in enumerate(names)}
        for i in np.flatnonzero(~is_security).tolist():
            c = code[i].as_py()
            if c not in place:
                raise InputError(f"no target for a forecast of {c}: the score run must ask for it")
            entity[i] = place[c]
    origin = _column(forecasts, "origin_date", np.int64)
    given = pc.dictionary_encode(forecasts["provenance"].combine_chunks())
    provenance = np.array(
        [PROVENANCES.index(_check_provenance(p)) for p in given.dictionary.to_pylist()],
        dtype=np.int8,
    )[given.indices.to_numpy(zero_copy_only=False)]
    series = pc.dictionary_encode(forecasts["series_code"].combine_chunks())
    rows: dict[str, Any] = {
        "series": tuple(series.dictionary.to_pylist()),
        "names": names,
        "dimensions": {} if labels is None else dict(labels.dimensions),
        "s": series.indices.to_numpy(zero_copy_only=False).astype(np.int64),
        "horizon": horizon,
        "entity": entity,
        "origin": origin,
        "provenance": provenance,
        "input_dq": _column(forecasts, "input_dq", np.bool_),
        "fallback": _column(forecasts, "fallback", np.bool_),
        "codes": {} if labels is None else labels.codes(is_security, entity, origin),
    }
    key = _pack(entity, origin, horizon)
    at = np.searchsorted(targets.key, key)
    found = np.zeros(n, dtype=np.bool_)
    inside = at < targets.key.size
    found[inside] = targets.key[at[inside]] == key[inside]
    if not found.all():
        i = int(np.flatnonzero(~found)[0])
        e = int(entity[i])
        who = f"security {e}" if e < _AGGREGATE_BASE else names[e - _AGGREGATE_BASE]
        raise InputError(
            f"no target for the forecast of {who} at {_date_of(origin[i])} over "
            f"{int(horizon[i])} session(s): the score run must ask for it"
        )
    rows["matured_on"] = targets.matured_on[at]
    return rows, at


def _status(pending: BoolArray, value: FloatArray) -> NDArray[np.int8]:
    return np.where(
        pending, _IS_PENDING, np.where(np.isnan(value), _IS_REFUSED, _IS_SCORED)
    ).astype(np.int8)


def requests(tables: Sequence[pa.Table]) -> list[tuple[int, date, int]]:
    """The security targets the forecast tables need, once each, in order."""
    names = ("security_id", "origin_date", "horizon_sessions")
    keys = [_pack(*(_column(t, c, np.int64) for c in names)) for t in tables]
    packed = np.unique(np.concatenate(keys)) if keys else np.zeros(0, dtype=np.int64)
    sid = packed >> (_ORIGIN_BITS + _HORIZON_BITS)
    origin = (packed >> _HORIZON_BITS) & ((1 << _ORIGIN_BITS) - 1)
    days = {o: _date_of(o) for o in np.unique(origin).tolist()}
    h = packed & ((1 << _HORIZON_BITS) - 1)
    return [
        (s, days[o], k) for s, o, k in zip(sid.tolist(), origin.tolist(), h.tolist(), strict=True)
    ]


def pair_variance(
    forecasts: pa.Table, lookup: Lookup, labels: Labels | None = None
) -> VariancePairs:
    """Variance forecasts (:func:`variance_accuracy`'s table) joined to their targets."""
    targets = _frame(lookup)
    horizon = _column(forecasts, "horizon_sessions", np.int64)
    rows, at = _join(forecasts, horizon, targets, labels)
    status = _status(targets.pending[at], targets.variance[at])
    lists = forecasts["session_variance"].combine_chunks()
    offsets = lists.offsets.to_numpy().astype(np.int64)
    values = lists.values.to_numpy(zero_copy_only=False).astype(np.float64)
    ends = np.arange(offsets[0], offsets[-1]) if offsets.size else np.zeros(0, dtype=np.int64)
    good = values[ends]
    if (
        lists.null_count
        or np.any(np.diff(offsets) != horizon)
        or not np.all(np.isfinite(good))
        or np.any(good <= 0.0)
    ):
        raise InputError(
            "a forecast's session variances must be as many positive finite values as its horizon"
        )
    n = forecasts.num_rows
    forecast = np.full(n, math.nan)
    scored = status == _IS_SCORED
    for h in np.unique(horizon[scored]).tolist():
        i = np.flatnonzero(scored & (horizon == h))
        step = np.arange(h)
        sv = values[offsets[i][:, None] + step]
        covered = targets.covered[targets.covered_at[at[i]][:, None] + step]
        forecast[i] = np.where(covered, sv, 0.0).sum(axis=1)
    realized = np.where(scored, targets.variance[at], math.nan)
    loss = np.full(n, math.nan)
    if scored.any():
        loss[scored] = G.qlike_comparison(realized[scored], forecast[scored])
    return VariancePairs(**rows, status=status, forecast=forecast, realized=realized, loss=loss)


def pair_var(
    forecasts: pa.Table, lookup: Lookup, *, sessions: Sequence[date], labels: Labels | None = None
) -> Hits:
    """VaR and ES forecasts (:func:`var_accuracy`'s table) joined to their targets."""
    targets = _frame(lookup)
    n = forecasts.num_rows
    tail = _column(forecasts, "tail", np.float64)
    place = np.full(n, -1, dtype=np.int8)
    for i, a in enumerate(TAILS):
        place[tail == a] = i
    if np.any(place < 0):
        raise InputError(f"a VaR tail probability is 0.05 or 0.01, got {tail[place < 0][0]}")
    var = _column(forecasts, "var", np.float64)
    es = _column(forecasts, "es", np.float64)
    if not np.all(np.isfinite(var) & (var > 0.0) & np.isfinite(es) & (es >= var)):
        raise InputError("VaR must be a positive finite loss, and ES at least VaR")
    rows, at = _join(forecasts, _column(forecasts, "horizon_sessions", np.int64), targets, labels)
    excess = targets.excess_return[at]
    status = _status(targets.pending[at], excess)
    days = np.array([_day_number(d) for d in sessions], dtype=np.int64)
    position = np.searchsorted(days, rows["origin"])
    if np.any(position >= days.size) or np.any(days[position] != rows["origin"]):
        raise InputError("an origin of a VaR forecast is not an XNYS session given")
    hit = (status == _IS_SCORED) & (np.nan_to_num(excess) < -var)
    nu, skew = (_column(forecasts, c, np.float64) for c in ("nu", "skew_lambda"))
    return Hits(
        **rows,
        status=status,
        tail=place,
        position=position,
        hit=hit,
        excess_share=np.where(hit, np.nan_to_num(excess) / es, 0.0),
        var_share=var / es,
        nu=np.where(np.isnan(nu), math.inf, nu),
        skew=np.nan_to_num(skew),
    )


def _ordered(rows: _Rows, *extra: NDArray[Any]) -> IntArray:
    """The rows in one order (series, then key), refusing two forecasts of one key."""
    key = rows.key()
    order = np.lexsort((*extra, key, rows.s))
    same = (np.diff(key[order]) == 0) & (np.diff(rows.s[order]) == 0)
    for x in extra:
        same &= np.diff(x[order]) == 0
    if same.any():
        raise InputError(f"two forecasts of {rows.describe(int(order[int(np.argmax(same))]))}")
    return order


def _check_provenance(value: str) -> str:
    if value not in PROVENANCES:
        raise InputError(f"a forecast's provenance is live or backfilled, got {value!r}")
    return value


# ---------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------

#: A cell: (series_code, horizon, level, entity_code, slice, origin_month, provenance).
Cell = tuple[str, int, str, str | None, str, date, str]
#: A group: a cell without its slice (and month, where the caller pools the months).
_Group = tuple[str, int, str, str | None, date, str]


def _groups(rows: _Rows, order: IntArray, months: bool = True) -> Iterator[tuple[_Group, IntArray]]:
    """The rows of each series × horizon × level × aggregate × month of origin ×
    provenance, securities pooled; every month together without ``months``."""
    if order.size == 0:
        return
    entity = rows.entity[order]
    aggregate = np.where(entity >= _AGGREGATE_BASE, entity - _AGGREGATE_BASE + 1, 0)
    month = rows.origin[order].astype("datetime64[D]").astype("datetime64[M]").astype(np.int64)
    if not months:
        month = np.zeros_like(month)
    g = rows.s[order]
    for part, bits in (
        (rows.horizon[order], _HORIZON_BITS),
        (aggregate, 12),
        (month, 12),
        (rows.provenance[order].astype(np.int64), 1),
    ):
        g = (g << bits) | part
    by = np.argsort(g, kind="stable")
    for part in np.split(order[by], np.flatnonzero(np.diff(g[by])) + 1):
        i = int(part[0])
        e = int(rows.entity[i])
        aggregated = e >= _AGGREGATE_BASE
        first = _date_of(rows.origin[i]).replace(day=1)
        yield (
            (
                rows.series[int(rows.s[i])],
                int(rows.horizon[i]),
                LEVEL_AGGREGATE if aggregated else LEVEL_SECURITY,
                rows.names[e - _AGGREGATE_BASE] if aggregated else None,
                first,
                PROVENANCES[int(rows.provenance[i])],
            ),
            part,
        )


def _in_slices(
    rows: _Rows, group: IntArray, crossed: tuple[str, str] | None = None
) -> Iterator[tuple[str, IntArray]]:
    """A group's rows in each slice that holds any: ``all``, the input and fallback
    slices, then each of the labels' dimensions; with ``crossed``, the cells of two of
    the dimensions too, named ``<slice>/<slice>``."""
    yield "all", group
    dq, fb = rows.input_dq[group], rows.fallback[group]
    for name, mask in (
        ("input_clean", ~dq),
        ("input_flagged", dq),
        ("fallback_without", ~fb),
        ("fallback_with", fb),
    ):
        if mask.any():
            yield name, group[mask]
    for dimension, names in rows.dimensions.items():
        codes = rows.codes[dimension][group]
        for i, name in enumerate(names):
            mask = codes == i
            if mask.any():
                yield name, group[mask]
    if crossed is None or any(d not in rows.dimensions for d in crossed):
        return
    one, two = (rows.codes[d][group] for d in crossed)
    for i, a in enumerate(rows.dimensions[crossed[0]]):
        for j, b in enumerate(rows.dimensions[crossed[1]]):
            mask = (one == i) & (two == j)
            if mask.any():
                yield f"{a}/{b}", group[mask]


@dataclass
class _Tally:
    """One cell's forecasts: counts by status and the latest maturity."""

    n_pending: int = 0
    n_refused: int = 0
    complete_through: date | None = None

    @staticmethod
    def of(rows: _Rows, members: IntArray) -> _Tally:
        status = rows.status[members]
        return _Tally(
            int(np.count_nonzero(status == _IS_PENDING)),
            int(np.count_nonzero(status == _IS_REFUSED)),
            _date_of(int(rows.matured_on[members].max())),
        )


@dataclass
class _Table:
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


def _mean(values: NDArray[Any]) -> float | None:
    return float(np.mean(values)) if values.size else None


# ---------------------------------------------------------------------------------------
# Variance
# ---------------------------------------------------------------------------------------


def variance_accuracy(
    forecasts: pa.Table,
    lookup: Lookup,
    *,
    benchmark_of: Mapping[str, str],
    cadence: Cadence,
    labels: Labels | None = None,
    track_record: Collection[tuple[str, int]] = (),
) -> pa.Table:
    """Accuracy aggregates of variance forecasts (module docstring; §9.1, §9.3).

    ``forecasts``: one row per series and (level, entity or security, origin, horizon),
    with ``series_code``, ``level``, ``entity_code``, ``security_id``, ``origin_date``,
    ``horizon_sessions``, ``provenance``, ``input_dq``, ``fallback`` and
    ``session_variance``, the list σ²_{t+k|t}, k = 1 … h. ``benchmark_of`` maps each
    challenger's code to its benchmark's; a benchmark is not in it. ``cadence`` is the
    origins' (daily or month-end), which sets the HAC lag floor. ``labels`` give the
    regime, size and liquidity slices. ``track_record`` are the (series, horizon) pairs
    reported without a significance claim (§9.6): no Diebold–Mariano rows.
    """
    return variance_rows(
        pair_variance(forecasts, lookup, labels),
        benchmark_of=benchmark_of,
        cadence=cadence,
        track_record=track_record,
    )


def variance_rows(
    pairs: VariancePairs,
    *,
    benchmark_of: Mapping[str, str],
    cadence: Cadence,
    track_record: Collection[tuple[str, int]] = (),
) -> pa.Table:
    """:func:`variance_accuracy` over pairs already made: a month's, whole."""
    p = pairs
    order = _ordered(p)
    theirs = _benchmark_values(p, order, benchmark_of, p.loss)
    out = _Table()
    for (series, h, level, entity, month, provenance), group in _groups(p, order):
        for slice_, members in _in_slices(p, group):
            cell: Cell = (series, h, level, entity, slice_, month, provenance)
            tally = _Tally.of(p, members)
            i = members[p.status[members] == _IS_SCORED]
            f, rv, dq = p.forecast[i], p.realized[i], p.input_dq[i]
            n, flagged = int(i.size), int(np.count_nonzero(dq))
            pos = rv > 0
            out.add(
                cell,
                tally,
                "qlike",
                _mean(G.qlike(rv[pos], f[pos])) if pos.any() else None,
                int(np.count_nonzero(pos)),
                int(np.count_nonzero(dq & pos)),
            )
            out.add(cell, tally, "qlike_prime", _mean(p.loss[i]), n, flagged)
            out.add(cell, tally, "mse_var", _mean(G.mse(rv, f)) if n else None, n, flagged)
            for name, value in zip(("mz_alpha", "mz_beta", "mz_r2"), _mz(rv, f), strict=True):
                exists = value is not None
                out.add(cell, tally, name, value, n if exists else 0, flagged if exists else 0)
            if series in benchmark_of and (series, h) not in track_record:
                i = i[~np.isnan(theirs[i])]
                _, d, _, _ = _by_origin(p, i, theirs)
                stat, p_less, _lags = _dm(d, h, cadence)
                n, flagged = int(i.size), int(np.count_nonzero(p.input_dq[i]))
                out.add(cell, tally, "dm_stat_vs_benchmark", stat, n, flagged)
                out.add(cell, tally, "dm_p_vs_benchmark", p_less, n, flagged)
    return out.table()


def _mz(rv: np.ndarray, f: np.ndarray) -> tuple[float | None, float | None, float | None]:
    """The Mincer–Zarnowitz coefficients in levels, pooled; None where they do not exist
    (fewer than three pairs, or a realized or forecast value that does not vary)."""
    if rv.size < 3 or np.ptp(rv) == 0.0 or np.ptp(f) == 0.0:
        return None, None, None
    mz = G.mincer_zarnowitz(rv, f, form="levels", lags=0)
    return mz.intercept, mz.slope, mz.r_squared


def _benchmark_values(
    pairs: _Rows, order: IntArray, benchmark_of: Mapping[str, str], values: FloatArray
) -> FloatArray:
    """For each scored forecast of a challenger, its benchmark's one of ``values`` for the
    same key and provenance; NaN where the benchmark has none scored."""
    out = np.full(pairs.size, math.nan)
    scored = order[pairs.status[order] == _IS_SCORED]
    key = pairs.key() * 2 + pairs.provenance
    place = {c: i for i, c in enumerate(pairs.series)}
    for challenger, bench in benchmark_of.items():
        if challenger not in place or bench not in place:
            continue
        mine = scored[pairs.s[scored] == place[challenger]]
        theirs = scored[pairs.s[scored] == place[bench]]  # sorted by key: ``order`` is
        if not (mine.size and theirs.size):
            continue
        at = np.minimum(np.searchsorted(key[theirs], key[mine]), theirs.size - 1)
        both = key[theirs[at]] == key[mine]
        out[mine[both]] = values[theirs[at[both]]]
    return out


def _by_origin(
    pairs: VariancePairs, members: IntArray, theirs: FloatArray
) -> tuple[IntArray, FloatArray, FloatArray, FloatArray]:
    """Over the ``members`` both forecasts scored: the origins, d̄_t at each (the mean
    over the cross-section of L_Q′(challenger) − L_Q′(benchmark)), and the sums of the
    two losses there."""
    origins, at, count = np.unique(pairs.origin[members], return_inverse=True, return_counts=True)
    ours = np.bincount(at, weights=pairs.loss[members], minlength=origins.size)
    bench = np.bincount(at, weights=theirs[members], minlength=origins.size)
    d = np.bincount(at, weights=pairs.loss[members] - theirs[members], minlength=origins.size)
    return origins, d / count, ours, bench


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
    scored, pending and refused; per challenger cell, for each origin, d̄_t, the sums of
    the challenger's and the benchmark's QLIKE′ over the pairs both scored, and their
    count."""

    benchmark_of: dict[str, str]
    counts: dict[PeriodCell, list[int]] = field(default_factory=dict)
    paired: dict[PeriodCell, list[_Origins]] = field(default_factory=dict)

    def merge(self, other: PeriodLosses) -> None:
        if other.benchmark_of != self.benchmark_of:
            raise InputError("a period's months must compare the same series")
        for cell, c in other.counts.items():
            mine = self.counts.setdefault(cell, [0, 0, 0])
            for i, v in enumerate(c):
                mine[i] += v
        for cell, parts in other.paired.items():
            into = self.paired.setdefault(cell, [])
            for new in parts:
                for old in into:
                    twice = np.intersect1d(old.origin, new.origin)
                    if twice.size:
                        raise InputError(f"{cell}: origin {_date_of(twice[0])} is in two months")
                into.append(new)


@dataclass(frozen=True)
class _Origins:
    """A cell's origins of one month: d̄_t, the two sums of L_Q′ and the pairs."""

    origin: IntArray
    difference: FloatArray
    challenger: FloatArray
    benchmark: FloatArray
    pairs: int

    @staticmethod
    def join(parts: Sequence[_Origins]) -> _Origins:
        origin = np.concatenate([p.origin for p in parts] or [np.zeros(0, dtype=np.int64)])
        by = np.argsort(origin)

        def column(name: str) -> FloatArray:
            return np.concatenate([getattr(p, name) for p in parts] or [np.zeros(0)])[by]

        return _Origins(
            origin[by],
            column("difference"),
            column("challenger"),
            column("benchmark"),
            sum(p.pairs for p in parts),
        )


def period_losses(
    forecasts: pa.Table,
    lookup: Lookup,
    *,
    benchmark_of: Mapping[str, str],
    labels: Labels | None = None,
) -> PeriodLosses:
    """The losses of one batch of origins (a month) for :func:`comparisons`, from the
    forecasts and targets :func:`variance_accuracy` takes. A challenger's pair is the
    forecast of each key both it and its benchmark scored, in the challenger's slice."""
    return period_of(pair_variance(forecasts, lookup, labels), benchmark_of=benchmark_of)


#: The two dimensions whose cells the promotion rule's conditions (3) and (4) read.
PROMOTION_CELLS = ("regime", "size")


def period_of(pairs: VariancePairs, *, benchmark_of: Mapping[str, str]) -> PeriodLosses:
    """:func:`period_losses` over pairs already made: a month's, whole."""
    p = pairs
    order = _ordered(p)
    theirs = _benchmark_values(p, order, benchmark_of, p.loss)
    out = PeriodLosses(dict(benchmark_of))
    for (series, h, level, entity, _month, provenance), group in _groups(p, order, months=False):
        for slice_, members in _in_slices(p, group, PROMOTION_CELLS):
            cell: PeriodCell = (series, h, level, entity, slice_, provenance)
            tally = _Tally.of(p, members)
            i = members[p.status[members] == _IS_SCORED]
            out.counts[cell] = [int(i.size), tally.n_pending, tally.n_refused]
            i = i[~np.isnan(theirs[i])]
            if series in benchmark_of and i.size:
                origins, d, ours, bench = _by_origin(p, i, theirs)
                out.paired[cell] = [_Origins(origins, d, ours, bench, int(i.size))]
    return out


#: A comparison's verdict: the challenger's QLIKE′ is significantly less than its
#: benchmark's at the report's level (``beats``), it is not (``does_not_beat``),
#: the test does not exist (``not_testable``), or none is made (``not_tested``: a track
#: record without a significance claim, §9.6).
VERDICTS = ("beats", "does_not_beat", "not_testable", "not_tested")


def comparisons(
    losses: PeriodLosses,
    *,
    cadence: Cadence,
    alpha: float,
    track_record: Collection[tuple[str, int]] = (),
) -> list[dict[str, Any]]:
    """Each challenger against its benchmark over the period, per horizon, level,
    entity, slice and provenance (ADR 0003 decision 6, ADR 0007): the mean QLIKE′ of each
    over the pairs both scored, the Diebold–Mariano statistic on the per-origin mean
    differences with HAC lags of at least ℓ_min, its one-sided p, and the verdict at
    ``alpha``: ``beats`` when the challenger's mean is lower and p < ``alpha``
    (methodology §9.8, conditions 1 and 2). Live and backfilled are never pooled;
    ``fallback_with`` and ``fallback_without`` are the rows with and without a fallback.
    Counts are the challenger's: forecasts scored, pending and refused; ``n_months``,
    the calendar months of the origins compared. A (series, horizon) pair in
    ``track_record`` has its means and no test."""
    if not 0.0 < alpha < 0.5:
        raise InputError(f"a report's significance level is in (0, 0.5), got {alpha}")
    rows = []
    for cell in sorted(losses.counts, key=lambda c: (c[0], c[1], c[2], c[3] or "", c[4], c[5])):
        series, h, level, entity, slice_, provenance = cell
        bench = losses.benchmark_of.get(series)
        if bench is None:
            continue
        scored, pending, refused = losses.counts[cell]
        o = _Origins.join(losses.paired.get(cell, []))
        mine, theirs, d = float(o.challenger.sum()), float(o.benchmark.sum()), o.difference
        untested = (series, h) in track_record
        stat, p, lags = (None, None, None) if untested else _dm(d, h, cadence)
        if untested:
            verdict = "not_tested"
        elif stat is None or p is None:
            verdict = "not_testable"
        else:
            verdict = "beats" if p < alpha and mine < theirs else "does_not_beat"
        months = np.unique(o.origin.astype("datetime64[D]").astype("datetime64[M]"))
        rows.append(
            {
                "challenger": series,
                "benchmark": bench,
                "horizon_sessions": h,
                "level": level,
                "entity_code": entity,
                "slice": slice_,
                "provenance": provenance,
                "n_origins": int(o.origin.size),
                "n_months": int(months.size),
                "n_pairs": o.pairs,
                "n_scored": int(scored),
                "n_pending": int(pending),
                "n_refused": int(refused),
                "qlike_prime_challenger": mine / o.pairs if o.pairs else None,
                "qlike_prime_benchmark": theirs / o.pairs if o.pairs else None,
                "mean_difference": float(np.mean(d)) if d.size else None,
                "hac_lags": lags,
                "dm_stat": stat,
                "dm_p_less": p,
                "verdict": verdict,
            }
        )
    return rows


@dataclass(frozen=True)
class PromotionConfig:
    """The promotion rule's numbers (methodology §9.8): evaluation configuration, outside
    every model hash. ``alpha`` is ``promote_alpha``."""

    alpha: float = 0.05
    slice_share: float = 0.70
    slice_min_months: int = 24


MEETS, DOES_NOT_MEET, NOT_EVALUATED = "meets", "does_not_meet", "not_evaluated"


def promotion(
    rows: Sequence[Mapping[str, Any]],
    config: PromotionConfig,
    dimensions: Mapping[str, tuple[str, ...]],
    *,
    loss: str = "qlike_prime",
    test: str = "dm_p_less",
) -> list[dict[str, Any]]:
    """§9.8's four conditions for each challenger, horizon, level, entity and provenance,
    as served (slice ``all``), from :func:`comparisons`' rows over the period.

    (1) its mean QLIKE′ is lower; (2) the one-sided test rejects at ``alpha``; (3) its
    mean is lower in at least ``slice_share`` of the cells with at least
    ``slice_min_months`` months of origin; (4) in none of those cells is it worse with a
    one-sided p below ``alpha``. The cells are crisis and calm by size bucket for
    securities, crisis and calm for aggregates (``dimensions``, the labels'): an origin
    unclassified or a security without a bucket is in no cell, and a cell with fewer
    months does not vote. A condition is None where it cannot be judged: no test, no
    regimes, no cell with the months. The ``result`` is ``does_not_meet`` when any
    condition fails, else ``not_evaluated`` when any is None, else ``meets``. ``loss`` and
    ``test`` name the rows' columns of the mean loss and of (2)'s p: a return model's
    are the squared error's and its baseline's test's; (4) is always Diebold and
    Mariano's on the loss."""
    by_cell = {
        (r["challenger"], r["benchmark"], r["horizon_sessions"], r["level"], r["entity_code"],
         r["provenance"], r["slice"]): r
        for r in rows
    }  # fmt: skip
    regimes = [r for r in dimensions.get("regime", ()) if not r.endswith("unclassified")]
    sizes = [s for s in dimensions.get("size", ()) if s.startswith("size_")]
    out = []
    for r in rows:
        if r["slice"] != "all":
            continue
        key = (r["challenger"], r["benchmark"], r["horizon_sessions"], r["level"],
               r["entity_code"], r["provenance"])  # fmt: skip
        names = (
            list(regimes)
            if r["level"] == LEVEL_AGGREGATE
            else [f"{a}/{b}" for a in regimes for b in sizes]
        )
        cells = []
        for name in names:
            c = by_cell.get((*key, name))
            months = 0 if c is None else int(c["n_months"])
            votes = c is not None and months >= config.slice_min_months
            cell: dict[str, Any] = {"cell": name, "n_months": months, "votes": votes}
            if c is not None and votes:
                p = c["dm_p_less"]
                cell["lower"] = c[f"{loss}_challenger"] < c[f"{loss}_benchmark"]
                cell["worse"] = p is not None and not cell["lower"] and 1.0 - p < config.alpha
                cell["dm_p_less"] = p
            cells.append(cell)
        voting = [c for c in cells if c["votes"]]
        lower = sum(1 for c in voting if c["lower"])
        share = lower / len(voting) if voting else None
        mine, theirs = r[f"{loss}_challenger"], r[f"{loss}_benchmark"]
        p = r[test]
        conditions = {
            "lower_mean": None if mine is None or theirs is None else mine < theirs,
            "test_rejects": None if p is None else p < config.alpha,
            "lower_in_enough_cells": None if share is None else share >= config.slice_share,
            "worse_in_no_cell": None if not voting else not any(c["worse"] for c in voting),
        }
        judged = list(conditions.values())
        out.append(
            {
                "challenger": r["challenger"],
                "benchmark": r["benchmark"],
                "horizon_sessions": r["horizon_sessions"],
                "level": r["level"],
                "entity_code": r["entity_code"],
                "provenance": r["provenance"],
                "conditions": conditions,
                "cells_voting": len(voting),
                "cells_lower": lower,
                "cells_share": share,
                "cells": cells,
                "result": DOES_NOT_MEET
                if any(c is False for c in judged)
                else (NOT_EVALUATED if any(c is None for c in judged) else MEETS),
            }
        )
    return out


# ---------------------------------------------------------------------------------------
# VaR
# ---------------------------------------------------------------------------------------


def var_accuracy(
    forecasts: pa.Table, lookup: Lookup, *, sessions: Sequence[date], labels: Labels | None = None
) -> pa.Table:
    """Accuracy aggregates of VaR and ES (module docstring; §9.4).

    ``forecasts``: one row per series, (level, entity or security, origin), horizon and
    tail probability, with ``series_code``, ``level``, ``entity_code``, ``security_id``,
    ``origin_date``, ``horizon_sessions``, ``provenance``, ``input_dq``, ``fallback``,
    ``tail`` (a, 0.05 or 0.01), ``var`` and ``es``, the losses about the risk-free return,
    −q_a √V_t(h) and e_a √V_t(h) (positive), and ``nu`` and ``skew_lambda``, the
    standardized law's (``nu`` null for the Normal, ``skew_lambda`` null for no skew). A
    horizon above one session is given on origins h sessions apart, so that no two
    windows overlap. The hit is the excess return below −``var``. ``sessions`` are the
    XNYS sessions: only hits h sessions apart make a transition.
    """
    return var_rows(pair_var(forecasts, lookup, sessions=sessions, labels=labels))


def var_rows(hits: Hits) -> pa.Table:
    """:func:`var_accuracy` over hits already made: a month's, whole."""
    v = hits
    order = _ordered(v, v.tail.astype(np.int64))
    out = _Table()
    for (series, h, level, entity, month, provenance), group in _groups(v, order):
        for slice_, both in _in_slices(v, group):
            cell: Cell = (series, h, level, entity, slice_, month, provenance)
            for k, tail in enumerate(TAILS):
                members = both[v.tail[both] == k]
                if not members.size:
                    continue
                tally = _Tally.of(v, members)
                i = members[v.status[members] == _IS_SCORED]
                flagged = int(np.count_nonzero(v.input_dq[i]))
                tests = _var_tests(v.entity[i], v.position[i], v.hit[i], tail, h)
                es = _Z2.of(v, i, k)
                for name, value in {**tests, **es.statistics(tail)}.items():
                    out.add(cell, tally, name, value, int(i.size), flagged)
    return out.table()


@lru_cache(maxsize=1024)
def _uniforms(origin: int, horizon: int) -> tuple[IntArray, FloatArray]:
    """An origin's :data:`ES_DRAWS` uniform draws, one a simulated history: those in the
    widest tail, by the history's number. Seeded by the origin, so a history is the same
    in every cell, series and run."""
    u = np.random.default_rng([ES_SEED, horizon, origin]).random(ES_DRAWS)
    inside = np.flatnonzero(u < max(TAILS))
    return inside, np.maximum(u[inside], 1e-300)


@dataclass
class _Z2:
    """What the ES backtest of some hits at one tail rests on, additive over origins:
    their number T, ∑ x I/(a ES) as observed, and the same sum in each simulated history
    (§9.4). In a history one uniform draw is each origin's, for every entity there: the
    cross-section moves together, so its dependence never makes the test look surer than
    it is, and for one entity it is the textbook simulation."""

    n: int
    observed: float
    drawn: FloatArray

    @staticmethod
    def of(hits: Hits, members: IntArray, k: int) -> _Z2:
        """Of the scored ``members``, all of one horizon and of tail ``k``."""
        a = TAILS[k]
        drawn = np.zeros(ES_DRAWS)
        n = int(members.size)
        if n == 0:
            return _Z2(0, 0.0, drawn)
        law, curves = hits._laws
        origins, at = np.unique(hits.origin[members], return_inverse=True)
        count = sparse.csr_matrix(
            (np.ones(n), (at, law[members])), shape=(origins.size, curves[k].shape[0])
        )
        there = count @ curves[k]
        h = int(hits.horizon[members[0]])
        shares = np.log(_TAIL_SHARES)
        for t, origin in enumerate(origins.tolist()):
            history, u = _uniforms(origin, h)
            hit = u < a
            drawn[history[hit]] += np.interp(np.log(u[hit] / a), shares, there[t])
        return _Z2(n, float(hits.excess_share[members].sum()) / a, drawn)

    def add(self, other: _Z2) -> None:
        self.n += other.n
        self.observed += other.observed
        self.drawn += other.drawn

    def statistics(self, tail: float) -> dict[str, float | None]:
        """Z2 = 1 + ∑ x I/(T a ES), and the share of the histories with one no greater."""
        name = _TAIL_NAMES[tail]
        if self.n == 0:
            return {f"es_z2_{name}": None, f"es_z2_p_{name}": None}
        return {
            f"es_z2_{name}": 1.0 + self.observed / self.n,
            f"es_z2_p_{name}": float(np.mean(self.drawn <= self.observed)),
        }


def _var_tests(
    entity: IntArray, position: IntArray, hit: BoolArray, tail: float, horizon: int
) -> dict[str, float | None]:
    """The hit rate, Kupiec's p and Christoffersen's conditional coverage p of hits, by
    their measures' names; None where they do not exist."""
    name, n, total = _TAIL_NAMES[tail], int(hit.size), int(np.count_nonzero(hit))
    counts = _transitions(entity, position, hit, horizon)
    return {
        f"var_hit_rate_{name}": total / n if n else None,
        f"kupiec_p_{name}": G.kupiec(hit.astype(np.int64), alpha=tail).p_value if n else None,
        f"christoffersen_p_{name}": G.christoffersen_counts(
            *counts, n=n, hits=total, alpha=tail
        ).conditional_coverage_p
        if sum(counts) >= 1
        else None,
    }


def _transitions(
    entity: IntArray, position: IntArray, hit: BoolArray, horizon: int
) -> tuple[int, int, int, int]:
    """n₀₀, n₀₁, n₁₀, n₁₁ pooled over entities, a pair only on origins ``horizon``
    sessions apart, whose windows follow one another."""
    by = np.lexsort((position, entity))
    e, k, x = entity[by], position[by], hit[by].astype(np.int64)
    follows = (np.diff(e) == 0) & (np.diff(k) == horizon)
    n = np.bincount((2 * x[:-1] + x[1:])[follows], minlength=4)
    return int(n[0]), int(n[1]), int(n[2]), int(n[3])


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


_VAR_STATISTICS = ("var_", "kupiec_", "christoffersen_", "es_")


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
    lookup: Lookup,
    *,
    sessions: Sequence[date],
) -> pa.Table:
    """:class:`RunStatistics` over one batch: ``variance`` and ``var`` are
    :func:`variance_accuracy`'s and :func:`var_accuracy`'s forecast tables."""
    out = RunStatistics()
    out.add(pair_variance(variance, lookup), None if var is None else pair_var(
        var, lookup, sessions=sessions))  # fmt: skip
    return out.table()


@dataclass
class RunStatistics:
    """A score run's whole-run statistics (ADR 0007 decision 8's first thresholds), rows
    of the ``diagnostic`` dataset with scope ``evaluation`` and no date, per series ×
    level × horizon × provenance, pooled over every forecast of the run (slice ``all``):

    - ``n_forecasts``; ``pending_share`` and ``refused_share``, of the forecasts, for the
      variance measure; ``qlike`` (mean L_Q over the scored pairs with RV > 0);
      ``mz_beta`` and ``mz_beta_gap`` = |β − 1| (levels, pooled);
    - at one session and ten, per tail (``95``, ``99``), from the hits: ``var_hit_rate``,
      ``kupiec_p`` and ``christoffersen_p`` over every scored hit, transitions between
      windows of one entity that follow one another; ``es_z2`` and ``es_z2_p``.

    Accumulated month by month (:meth:`add`), keeping of each scored forecast only what
    the pooled statistics need. A statistic that does not exist is null."""

    counts: dict[tuple[str, str, int, str], list[int]] = field(default_factory=dict)
    pairs: dict[tuple[str, str, int, str], list[tuple[FloatArray, FloatArray]]] = field(
        default_factory=dict
    )
    hits: dict[tuple[str, str, str, int, int], list[tuple[NDArray[Any], ...]]] = field(
        default_factory=dict
    )
    es: dict[tuple[str, str, str, int, int], _Z2] = field(default_factory=dict)

    def add(self, pairs: VariancePairs, hits: Hits | None) -> None:
        for (series, h, level, _entity, _, prov), group in _groups(pairs, _ordered(pairs), False):
            key = (series, level, h, prov)
            status = pairs.status[group]
            counts = self.counts.setdefault(key, [0, 0, 0])
            counts[0] += int(group.size)
            counts[1] += int(np.count_nonzero(status == _IS_PENDING))
            counts[2] += int(np.count_nonzero(status == _IS_REFUSED))
            i = group[status == _IS_SCORED]
            self.pairs.setdefault(key, []).append((pairs.forecast[i], pairs.realized[i]))
        if hits is not None:
            self._add_hits(hits)

    def _add_hits(self, hits: Hits) -> None:
        order = _ordered(hits, hits.tail.astype(np.int64))
        for (series, h, level, _entity, _, prov), group in _groups(hits, order, False):
            for k in range(len(TAILS)):
                i = group[hits.tail[group] == k]
                if i.size:
                    i = i[hits.status[i] == _IS_SCORED]
                    of = (series, level, prov, h, k)
                    self.hits.setdefault(of, []).append(
                        (hits.entity[i], hits.position[i].astype(np.int32), hits.hit[i])
                    )
                    z2 = _Z2.of(hits, i, k)
                    if of in self.es:
                        self.es[of].add(z2)
                    else:
                        self.es[of] = z2

    def table(self) -> pa.Table:
        rows: list[dict[str, Any]] = []
        for (series, level, h, prov), (n, n_pending, n_refused) in sorted(self.counts.items()):
            parts = self.pairs[(series, level, h, prov)]
            f = np.concatenate([p[0] for p in parts])
            rv = np.concatenate([p[1] for p in parts])
            pos = rv > 0
            _, beta, _ = _mz(rv, f)
            for base, value in (
                ("n_forecasts", float(n)),
                ("pending_share", n_pending / n),
                ("refused_share", n_refused / n),
                ("qlike", float(np.mean(G.qlike(rv[pos], f[pos]))) if pos.any() else None),
                ("mz_beta", beta),
                ("mz_beta_gap", None if beta is None else abs(beta - 1.0)),
            ):
                rows.append(_evaluation_row(series, level, evaluation_name(base, h, prov), value))
        for of in sorted(self.hits):
            series, level, prov, h, k = of
            kept = self.hits[of]
            entity, position, hit = (np.concatenate([p[j] for p in kept]) for j in range(3))
            tests = _var_tests(entity, position.astype(np.int64), hit, TAILS[k], h)
            for base, value in {**tests, **self.es[of].statistics(TAILS[k])}.items():
                rows.append(_evaluation_row(series, level, evaluation_name(base, h, prov), value))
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
        """The threshold that judges a statistic, or None. An evaluation row is judged
        up to 63 sessions, and a VaR or ES one at one session: the ten-day figures are a
        stated approximation (§6.11) and a longer horizon a track record without
        significance claims (§9.6)."""
        base = base_name(scope, name)
        if scope == "evaluation":
            m = _EVALUATION_NAME.match(name)
            assert m is not None  # base_name refused any other
            if int(m.group("h")) > (1 if base.startswith(_VAR_STATISTICS) else 63):
                return None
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
