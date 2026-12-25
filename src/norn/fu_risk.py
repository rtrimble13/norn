"""fu's one-day risk forecasts against norn's benchmark (A8-6, norn#88; ADR 0007
decision 5 and its amendment; methodology §9.9). Read, never produced: ``norn report`` of
a volatility model states them beside its own comparisons.

At the close of t fu's model gives, for each security it covers, a daily specific risk s
and exposures x, and a daily covariance F of its factors. Two forecasts of session t + 1:

- **the total variance**, x′F x + s² (:data:`TOTAL`), as fu composes it, scored as a
  volatility series is: L_Q′ against the squared excess log return, beside the model's EWMA on
  the same origins and securities, with a one-sided Diebold–Mariano test;
- **the specific variance** s² (:data:`SPECIFIC`), against the square of fu's own specific
  return on t + 1, the part of the return it forecasts. It has no benchmark: norn's EWMA
  forecasts the whole return. Its calibration is stated instead.

x is 1 on the market, 1 on the security's industry and the final style exposures, in the
covariance's order. A security-origin with a matured one-session EWMA forecast and no fu
forecast is **counted by its reason** (:data:`EXCLUDED`), never scored as zero, and a
period without any fu run says so (``status``).

One version of fu's model is read: the one in production, or the one named. fu's rows are
each session's current run. duk does not say when a run was made, so ``live`` and
``backfilled`` are the provenance of norn's forecast, not of fu's.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from norn.artifacts.registry import canonical_json
from norn.data import Source
from norn.errors import InputError
from norn.evaluation import model as M

TOTAL = "fu_total_risk"
SPECIFIC = "fu_specific_risk"

#: Why a security-origin has no fu forecast, in the order they are asked.
EXCLUDED = (
    "no_fu_row",  # fu's current run of that session has no row for it, or no run
    "not_covered",  # it left fu's coverage at that close
    "no_specific_risk",
    "no_exposures",  # no industry, or a style without a value
    "no_covariance",  # none was made at that close (a new model's first 252 sessions)
)
#: Why a forecast specific variance has no realized counterpart.
UNREALIZED = ("next_session_not_loaded", "no_specific_return")

#: The states of a report's ``fu_risk`` block; but for ``scored``, what a reader is told.
STATUSES = {
    "scored": "",
    "absent": "Not scored: fu has no run at any origin of this period. Nothing is taken as zero.",
    "no_production_model": "Not scored: no version of fu's model is in production, and none "
    "was named (--fu-model).",
    "not_applicable": "Not applicable: scored for a volatility model with a one-session EWMA.",
}

STATEMENT = (
    "fu's one-day forecasts, read and not produced by norn. The total variance, factor and "
    "specific, is scored on the squared excess return beside the model's EWMA; the specific "
    "variance on the square of fu's own specific return, without a benchmark. A security "
    "and origin without a fu forecast is counted, never scored as zero. Evidence only: no "
    "promotion rule applies here. live and backfilled are norn's forecast's; whether fu's "
    "row was made on its night is not known here."
)

_EPOCH = date(1970, 1, 1)
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class FuModel:
    """One version of fu's model, with its factors in the covariance's order."""

    name: str
    version: str
    status: str
    config_hash: str
    factors: tuple[tuple[str, str], ...]  # (code, role)

    @property
    def spec(self) -> str:
        return f"{self.name}@{self.version}"

    def of_role(self, role: str) -> dict[str, int]:
        return {code: i for i, (code, r) in enumerate(self.factors) if r == role}

    def as_dict(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "status": self.status,
            "config_hash": self.config_hash,
        }


def choose_model(registry: pa.Table, wanted: str | None) -> FuModel | None:
    """The version ``wanted`` (NAME@VERSION) of fu's registry, or the one in production;
    None when none is. Two in production, or a name that is not there, is refused."""
    versions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in registry.to_pylist():
        versions[f"{r['model_name']}@{r['model_version']}"].append(r)
    if wanted is None:
        chosen = sorted(k for k, v in versions.items() if v[0]["model_status"] == "production")
        if not chosen:
            return None
        if len(chosen) > 1:
            raise InputError(
                f"several versions of fu's model are in production ({', '.join(chosen)}): name "
                "one with --fu-model"
            )
        wanted = chosen[0]
    elif wanted not in versions:
        known = ", ".join(sorted(versions)) or "none is registered"
        raise InputError(f"no fu model {wanted!r} (NAME@VERSION; known: {known})")
    rows = sorted(versions[wanted], key=lambda r: r["position"])
    model = FuModel(
        rows[0]["model_name"],
        rows[0]["model_version"],
        rows[0]["model_status"],
        rows[0]["config_hash"],
        tuple((r["factor_code"], r["role"]) for r in rows),
    )
    unknown = {role for _, role in model.factors} - {"market", "industry", "style"}
    if unknown or len(model.of_role("market")) != 1:
        raise InputError(f"{model.spec}: one market factor, industries and styles are expected")
    return model


FORECAST_SCHEMA = pa.schema(
    [
        ("security_id", pa.int64()),
        ("origin", pa.date32()),
        ("excluded", pa.string()),  # null: a forecast
        ("total_variance", pa.float64()),
        ("specific_variance", pa.float64()),
        ("structural", pa.bool_()),
    ]
)


@dataclass(frozen=True)
class FuForecasts:
    """fu's forecasts at some origins, one row per security and origin asked for, and the
    specific returns of the sessions read."""

    table: pa.Table  # FORECAST_SCHEMA, sorted by security and origin
    risk: pa.Table  # the factor_risk read
    lineage: list[dict[str, Any]]


def forecasts(
    source: Source,
    model: FuModel,
    security_ids: Sequence[int],
    origins: Sequence[date],
    through: date | None = None,
) -> FuForecasts:
    """fu's total and specific variance at each of ``origins`` for each of
    ``security_ids``, from the rows dated that origin alone. ``through`` extends the read
    of specific returns to a later session, which no forecast uses."""
    ids = np.array(sorted(set(security_ids)), dtype=np.int64)
    days = sorted(set(origins))
    read = source.factor_risk(ids.tolist(), days[0], through or days[-1], model.spec)
    risk = read.table
    dates = risk["date"].combine_chunks()
    parts = []
    lineage = [read.lineage]
    exposures: list[dict[str, Any]] = []
    covariances: list[dict[str, Any]] = []
    for day in days:
        rows = risk.filter(pc.equal(dates, pa.scalar(day, pa.date32())))
        made = _Day.empty(ids)
        if rows.num_rows:
            crossed = source.factor_exposures(day, model.spec)
            matrix = source.factor_covariance(day, model.spec)
            exposures.append(crossed.lineage)
            covariances.append(matrix.lineage)
            f = None
            if matrix.lineage.get("as_of") == day.isoformat():
                f = _covariance(model, matrix.table, day)
            _one_run(day, rows, crossed.table, matrix.lineage if f is not None else None)
            made.fill(model, rows, crossed.table, f, day)
        parts.append(made.table(day))
    table = pa.concat_tables(parts) if parts else FORECAST_SCHEMA.empty_table()
    table = table.sort_by([("security_id", "ascending"), ("origin", "ascending")])
    lineage += [_merged(blocks) for blocks in (exposures, covariances) if blocks]
    return FuForecasts(table, risk, lineage)


def _one_run(
    day: date, rows: pa.Table, exposures: pa.Table, covariance: Mapping[str, Any] | None
) -> None:
    """A session's risk, exposures and covariance are of one fu run: a run loaded between
    the reads would mix two."""
    runs = set(rows["run_id"].to_pylist()) | set(exposures["run_id"].to_pylist())
    if covariance is not None:
        runs |= set(covariance.get("run_ids") or [])
    if len(runs) > 1:
        raise InputError(f"fu's rows of {day} are of several runs ({', '.join(sorted(runs))})")


def _covariance(model: FuModel, table: pa.Table, day: date) -> FloatArray:
    codes = [code for code, _ in model.factors]
    if table["factor"].to_pylist() != codes or not set(codes) <= set(table.column_names):
        raise InputError(f"the covariance of {day} is not of {model.spec}'s factors in order")
    f = np.column_stack([_floats(table, c) for c in codes])
    if not np.isfinite(f).all():
        raise InputError(f"the covariance of {day} has a missing value")
    return f


def _floats(table: pa.Table, column: str) -> FloatArray:
    if not pa.types.is_floating(table.schema.field(column).type):
        raise InputError(f"fu's {column} is {table.schema.field(column).type}, expected double")
    values = pc.fill_null(table[column].combine_chunks().cast(pa.float64()), float("nan"))
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.float64)


def _flags(table: pa.Table, column: str) -> NDArray[np.bool_]:
    values = pc.fill_null(table[column].combine_chunks(), False)
    return np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.bool_)


@dataclass
class _Day:
    """One origin's rows as they are filled: a reason's place in EXCLUDED, −1 for none."""

    ids: IntArray
    excluded: IntArray
    total: FloatArray
    specific: FloatArray
    structural: NDArray[np.bool_]

    @staticmethod
    def empty(ids: IntArray) -> _Day:
        n = ids.size
        return _Day(ids, np.zeros(n, np.int64), np.full(n, np.nan), np.full(n, np.nan),
                    np.zeros(n, np.bool_))  # fmt: skip

    def _place(self, table: pa.Table, day: date, read: str) -> tuple[IntArray, IntArray]:
        """The rows of ``table`` of a security asked for: its place here, and theirs."""
        theirs = np.asarray(table["security_id"].to_numpy(), dtype=np.int64)
        if np.unique(theirs).size != theirs.size:
            raise InputError(f"fu's {read} of {day} has a security twice")
        at = np.minimum(np.searchsorted(self.ids, theirs), self.ids.size - 1)
        mine = np.flatnonzero(self.ids[at] == theirs)
        return at[mine], mine

    def fill(
        self, model: FuModel, risk: pa.Table, exposures: pa.Table, f: FloatArray | None, day: date
    ) -> None:
        at, i = self._place(risk, day, "specific risk")
        s = np.full(self.ids.size, np.nan)
        s[at] = _floats(risk, "specific_risk")[i]
        self.excluded[at] = np.where(_flags(risk, "covered")[i], 2, 1)
        self.structural[at] = _flags(risk, "specific_risk_structural")[i]
        held = self.excluded == 2  # covered: the next reason, unless it has a risk
        if np.any(s[held] <= 0.0):
            raise InputError(f"fu's specific risk of {day} is not positive")
        self.excluded[held & np.isfinite(s)] = 3
        x = np.full((self.ids.size, len(model.factors)), np.nan)
        at, i = self._place(exposures, day, "exposures")
        x[at] = self._exposures(model, exposures)[i]
        held = (self.excluded == 3) & np.isfinite(x).all(axis=1)
        self.excluded[held] = 4
        if f is None:
            return
        total = np.einsum("ij,jk,ik->i", x[held], f, x[held]) + s[held] ** 2
        if not np.all(np.isfinite(total) & (total > 0.0)):
            raise InputError(f"fu's total variance of {day} is not positive")
        self.total[held], self.specific[held] = total, s[held] ** 2
        self.excluded[held] = -1

    @staticmethod
    def _exposures(model: FuModel, table: pa.Table) -> FloatArray:
        """x per row, in the covariance's order; NaN without an industry of the model."""
        industries, styles = model.of_role("industry"), model.of_role("style")
        missing = set(styles) - set(table.column_names)
        if missing:
            raise InputError(f"fu's exposures lack the styles {', '.join(sorted(missing))}")
        x = np.zeros((table.num_rows, len(model.factors)))
        x[:, next(iter(model.of_role("market").values()))] = 1.0
        for code, j in styles.items():
            x[:, j] = _floats(table, code)
        for i, code in enumerate(table["industry_code"].to_pylist()):
            if code in industries:
                x[i, industries[code]] = 1.0
            else:
                x[i, :] = np.nan
        return x

    def table(self, day: date) -> pa.Table:
        none = self.excluded >= 0
        reasons = [EXCLUDED[k] if k >= 0 else None for k in self.excluded.tolist()]
        return pa.table(
            [
                pa.array(self.ids),
                pa.array([day] * self.ids.size, pa.date32()),
                pa.array(reasons, pa.string()),
                pa.array(self.total, mask=none),
                pa.array(self.specific, mask=none),
                pa.array(self.structural),
            ],
            schema=FORECAST_SCHEMA,
        )


def _merged(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """One lineage block for a read made a session at a time: the sessions, and every
    run, source and note of theirs."""
    out = dict(blocks[0])
    args = dict(out.get("args") or {})
    args.pop("date", None)
    out["args"] = {**args, "dates": [str((b.get("args") or {}).get("date")) for b in blocks]}
    for key in ("start_date", "end_date"):
        out.pop(key, None)
    if "as_of" in out:
        out["as_of"] = [b.get("as_of") for b in blocks]
    for key in ("run_ids", "sources", "relations", "notes"):
        if any(key in b for b in blocks):
            each = {canonical_json(x): x for b in blocks for x in b.get(key) or []}
            out[key] = [each[k] for k in sorted(each)]
    return out


# ---------------------------------------------------------------------------------------
# A period's evidence
# ---------------------------------------------------------------------------------------


@dataclass
class _Calibration:
    """What the specific variance's figures rest on, additive over months."""

    origins: set[int] = field(default_factory=set)
    n: int = 0
    forecast: float = 0.0
    realized: float = 0.0
    standardized: float = 0.0
    loss: float = 0.0
    unrealized: Counter[str] = field(default_factory=Counter)

    def add(self, origin: IntArray, f: FloatArray, e: FloatArray) -> None:
        self.origins |= set(np.unique(origin).tolist())
        self.n += int(f.size)
        self.forecast += math.fsum(f)
        self.realized += math.fsum(e**2)
        self.standardized += math.fsum(e**2 / f)
        self.loss += math.fsum(np.log(f) + e**2 / f)

    def row(self) -> dict[str, Any]:
        def mean(total: float) -> float | None:
            return total / self.n if self.n else None

        bias = mean(self.standardized)
        return {
            "n_origins": len(self.origins),
            "n_scored": self.n,
            "unrealized": {k: self.unrealized.get(k, 0) for k in UNREALIZED},
            "mean_forecast_variance": mean(self.forecast),
            "mean_realized_variance": mean(self.realized),
            "variance_ratio": self.realized / self.forecast if self.n else None,
            "bias_statistic": None if bias is None else math.sqrt(bias),
            "qlike_prime": mean(self.loss),
        }


@dataclass
class FuEvidence:
    """The scoring of one fu model version over a report's months. A month is
    :meth:`begin`, :meth:`add` per batch of securities, :meth:`end`
    (:func:`norn.scoring.scored_months`)."""

    model: FuModel
    benchmark: str  # the EWMA series of the volatility model reported on
    losses: M.PeriodLosses = field(init=False)
    counts: dict[str, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    calibration: dict[tuple[str, str], _Calibration] = field(
        default_factory=lambda: defaultdict(_Calibration)
    )
    lineage: list[dict[str, Any]] = field(default_factory=list)
    origins: set[date] = field(default_factory=set)
    origins_with_run: set[date] = field(default_factory=set)
    _month: _Month | None = None
    _pairs: list[M.VariancePairs] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.losses = M.PeriodLosses({TOTAL: self.benchmark})

    def begin(
        self, source: Source, ids: Sequence[int], origins: Sequence[date], sessions: Sequence[date],
        as_of: date,
    ) -> None:  # fmt: skip
        """Read fu's month: the ``origins`` whose next session has closed by ``as_of``."""
        position = {d: i for i, d in enumerate(sessions)}
        last = position[as_of]
        matured = sorted(o for o in origins if position[o] < last)
        self._pairs, self._month = [], None
        if not matured or not ids:
            return
        following = {_number(o): _number(sessions[position[o] + 1]) for o in matured}
        made = forecasts(source, self.model, ids, matured, sessions[position[matured[-1]] + 1])
        self._month = _Month(made, following)
        self.lineage += made.lineage
        self.origins |= set(matured)
        self.origins_with_run |= set(pc.unique(made.risk["date"]).to_pylist()) & set(matured)

    def add(self, variance: pa.Table, lookup: M.Lookup, labels: M.Labels | None) -> None:
        """fu's forecasts beside a batch of the model's: one for each matured one-session
        forecast of the benchmark, on the benchmark's target."""
        mine = variance.filter(
            pc.and_(
                pc.equal(variance["series_code"], self.benchmark),
                pc.equal(variance["horizon_sessions"], 1),
            )
        ).combine_chunks()
        if mine.num_rows == 0 or self._month is None:
            return
        at = self._month.find(mine)
        excluded = self._month.excluded[at]
        provenance = np.array(mine["provenance"].to_pylist(), dtype=object)
        for p in sorted(set(provenance.tolist())):
            here = provenance == p
            self.counts[p]["asked"] += int(np.count_nonzero(here))
            for k, reason in enumerate(EXCLUDED):
                self.counts[p][reason] += int(np.count_nonzero(here & (excluded == k)))
        keep = np.flatnonzero(excluded < 0)
        if keep.size == 0:
            return
        at, ours = at[keep], mine.take(pa.array(keep))
        n = ours.num_rows
        columns = {name: ours[name] for name in ours.column_names}
        columns["series_code"] = pa.array([TOTAL] * n)
        columns["fallback"] = pa.array(self._month.structural[at])
        columns["session_variance"] = pa.array(
            [[v] for v in self._month.total[at].tolist()], pa.list_(pa.float64())
        )
        fu = pa.table(columns, schema=ours.schema)
        self._pairs.append(M.pair_variance(pa.concat_tables([ours, fu]), lookup, labels))
        self._calibrate(at, provenance[keep])

    def _calibrate(self, at: IntArray, provenance: NDArray[Any]) -> None:
        month = self._month
        assert month is not None
        e, loaded = month.realized(at)
        kinds = {"all": np.ones(at.size, np.bool_), "structural": month.structural[at]}
        kinds["own_history"] = ~kinds["structural"]
        for p in sorted(set(provenance.tolist())):
            for kind, chosen in kinds.items():
                i = np.flatnonzero((provenance == p) & chosen)
                if i.size == 0:
                    continue
                c = self.calibration[(p, kind)]
                scored = i[np.isfinite(e[i])]
                c.add(month.origin[at[scored]], month.specific[at[scored]], e[scored])
                c.unrealized["next_session_not_loaded"] += int(np.count_nonzero(~loaded[i]))
                c.unrealized["no_specific_return"] += int(
                    np.count_nonzero(loaded[i] & ~np.isfinite(e[i]))
                )

    def end(self) -> None:
        """Take the month's pairs into the period's losses."""
        if self._pairs:
            pairs = M.concat(self._pairs)
            self.losses.merge(M.period_of(pairs, benchmark_of=self.losses.benchmark_of))
        self._pairs, self._month = [], None

    def document(self, *, cadence: M.Cadence, alpha: float) -> dict[str, Any]:
        """The report's ``fu_risk`` block."""
        rows = M.comparisons(self.losses, cadence=cadence, alpha=alpha)
        return _document(
            "scored" if self.origins_with_run else "absent",
            self.model,
            origins={
                "asked": len(self.origins),
                "with_fu_run": len(self.origins_with_run),
            },
            counts={
                p: {
                    "asked": c["asked"],
                    "forecasts": c["asked"] - sum(c[r] for r in EXCLUDED),
                    "excluded": {r: c[r] for r in EXCLUDED},
                }
                for p, c in sorted(self.counts.items())
            },
            total=rows,
            specific=[
                {"series": SPECIFIC, "provenance": p, "slice": kind, **c.row()}
                for (p, kind), c in sorted(self.calibration.items())
            ],
        )


class _Month:
    """A month's forecasts as arrays, found by security and origin, and the specific
    return of each following session."""

    def __init__(self, made: FuForecasts, following: Mapping[int, int]) -> None:
        """``following``: each origin's next session, as day numbers."""
        t, risk = made.table, made.risk
        self.following = following
        self.origin = _days(t["origin"])
        self.ids = np.asarray(t["security_id"].to_numpy(), dtype=np.int64)
        self.key = _key(self.ids, self.origin)
        self.total = _floats(t, "total_variance")
        self.specific = _floats(t, "specific_variance")
        self.structural = _flags(t, "structural")
        codes: dict[str | None, int] = {r: k for k, r in enumerate(EXCLUDED)}
        codes[None] = -1
        self.excluded = np.array([codes[r] for r in t["excluded"].to_pylist()], np.int64)
        days = _days(risk["date"])
        key = _key(np.asarray(risk["security_id"].to_numpy(), np.int64), days)
        order = np.argsort(key)
        self.risk_key = key[order]
        self.returned = _floats(risk, "specific_return")[order]
        self.loaded_days = np.unique(days)

    def find(self, rows: pa.Table) -> IntArray:
        key = _key(np.asarray(rows["security_id"].to_numpy(), np.int64), _days(rows["origin_date"]))
        at = np.minimum(np.searchsorted(self.key, key), self.key.size - 1)
        if not np.array_equal(self.key[at], key):
            raise InputError("a benchmark forecast is at an origin fu was not asked for")
        return np.asarray(at, dtype=np.int64)

    def realized(self, at: IntArray) -> tuple[FloatArray, NDArray[np.bool_]]:
        """The specific return of the session after each row's origin (NaN: none), and
        whether fu has any row of that session."""
        after = np.array([self.following[o] for o in self.origin[at].tolist()], dtype=np.int64)
        key = _key(self.ids[at], after)
        place = np.minimum(np.searchsorted(self.risk_key, key), self.risk_key.size - 1)
        e = np.full(at.size, np.nan)
        hit = self.risk_key[place] == key
        e[hit] = self.returned[place[hit]]
        return e, np.isin(after, self.loaded_days)


def _number(day: date) -> int:
    return (day - _EPOCH).days


def _days(column: pa.ChunkedArray) -> IntArray:
    return np.asarray(pc.cast(column, pa.int32()).to_numpy(), dtype=np.int64)


def _key(ids: IntArray, days: IntArray) -> IntArray:
    return np.asarray(ids * (1 << 20) + days, dtype=np.int64)


def _document(status: str, model: FuModel | None, **figures: Any) -> dict[str, Any]:
    nothing: dict[str, Any] = {"origins": None, "counts": {}, "total": [], "specific": []}
    return {
        "status": status,
        "statement": STATEMENT,
        "model": None if model is None else model.as_dict(),
        **(nothing | figures),
    }


def without(status: str) -> dict[str, Any]:
    """The ``fu_risk`` block of a report that scores none of fu's forecasts, saying why."""
    return _document(status, None)
