"""The track record of the CMAs and the 3–10-year volatilities (A8-6, norn#88; ADR 0003
decision 7, ADR 0007; methodology §9.6): errors over rolling month-end vintages, without a
claim of significance.

**A vintage** is one forecast of Y years made at a month-end: an annualized log return or
an annualized volatility, of an asset class or an aggregate, beside what was realized over
the 12·Y months after it (:class:`Vintage`). Its error is realized − forecast. A pending
target is neither scored nor dropped; a refused one is counted.

**Vintages overlap.** Two month-end origins j months apart share 12·Y − j months of their
windows, so a ten-year figure from 2001 has about two independent observations by 2026.
The mean error is given with two standard errors that allow for it, both at lag 12·Y − 1:
Newey and West's and Hansen and Hodrick's (:mod:`norn.evaluation.generic`). They describe
the record; there is no test, no p-value and no verdict here. A standard error that does
not exist (no more vintages than lags, or a long-run variance that is not positive) is
null.

**Against the benchmark**, the class's trailing figure over the Y years before the origin,
on the origins at which both were scored: each root mean squared error, and the mean
difference of the squared errors with the same two standard errors.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

import numpy as np
import pyarrow as pa

from norn.errors import InputError
from norn.evaluation import generic as G
from norn.evaluation import model as M
from norn.evaluation.model import FloatArray

Quantity = Literal["return", "volatility"]
SESSIONS_PER_YEAR = 252
MONTHS_PER_YEAR = 12


def months_of(horizon: int) -> int:
    """12·Y, the months of a horizon of 252·Y sessions."""
    years, rest = divmod(horizon, SESSIONS_PER_YEAR)
    if years < 1 or rest:
        raise InputError(f"a track record's horizon is whole years of 252 sessions: {horizon}")
    return MONTHS_PER_YEAR * years


@dataclass(frozen=True)
class Vintage:
    """One forecast and what was realized. ``realized`` is None while the target is
    ``pending``, and when it was refused. ``input_dq`` and ``fallback`` are None for a
    figure whose dataset carries neither (``cma``)."""

    series: str
    level: str
    entity: str
    origin: date
    horizon: int
    quantity: Quantity
    forecast: float
    provenance: str
    matured_on: date
    realized: float | None
    pending: bool = False
    input_dq: bool | None = None
    fallback: bool | None = None

    @property
    def error(self) -> float:
        assert self.realized is not None
        return self.realized - self.forecast

    @property
    def slices(self) -> tuple[str, ...]:
        out = ["all"]
        if self.input_dq is not None:
            out.append("input_flagged" if self.input_dq else "input_clean")
        if self.fallback is not None:
            out.append("fallback_with" if self.fallback else "fallback_without")
        return tuple(out)


#: What a vintage is of, but its origin and series.
_Of = tuple[str, str, int, str, str]
#: A series' whole record: series, level, entity, horizon, quantity, provenance.
_Series = tuple[str, str, str, int, str, str]


def _of(v: Vintage) -> _Of:
    return (v.level, v.entity, v.horizon, v.quantity, v.provenance)


def _rmse(errors: FloatArray) -> float:
    return math.sqrt(float(np.mean(errors**2)))


def _standard_errors(values: FloatArray, lags: int) -> tuple[float | None, float | None]:
    """Newey and West's and Hansen and Hodrick's standard errors of the mean at ``lags``,
    each None where it does not exist."""
    n = values.size
    if lags >= n or np.ptp(values) == 0.0:
        return None, None
    out = [
        math.sqrt(omega / n) if omega > 0.0 else None
        for omega in (G.newey_west(values, lags=lags), G.hansen_hodrick(values, lags=lags))
    ]
    return out[0], out[1]


@dataclass
class TrackRecord:
    """The vintages of one model's series. ``benchmark_of`` maps a series to its
    benchmark's; one with none is reported alone."""

    benchmark_of: Mapping[str, str]
    vintages: dict[_Series, dict[date, Vintage]] = field(default_factory=dict)

    def add(self, vintages: Iterable[Vintage]) -> None:
        for v in vintages:
            months_of(v.horizon)
            M._check_provenance(v.provenance)
            if not math.isfinite(v.forecast) or (
                v.realized is not None and not math.isfinite(v.realized)
            ):
                raise InputError(f"a vintage is not finite: {v}")
            if v.pending and v.realized is not None:
                raise InputError(f"a pending target has no value: {v}")
            level, entity, horizon, quantity, provenance = _of(v)
            by = self.vintages.setdefault(
                (v.series, level, entity, horizon, quantity, provenance), {}
            )
            if v.origin in by:
                raise InputError(
                    f"two forecasts of {v.series} for {v.entity} at {v.origin} over "
                    f"{v.horizon} sessions"
                )
            by[v.origin] = v

    def entities_by_origin(self) -> dict[date, int]:
        """How many classes and aggregates have a vintage at each origin."""
        seen: dict[date, set[tuple[str, str]]] = defaultdict(set)
        for (_, level, entity, *_), by in self.vintages.items():
            for origin in by:
                seen[origin].add((level, entity))
        return {o: len(seen[o]) for o in sorted(seen)}

    def _theirs(self, key: _Series) -> dict[date, Vintage]:
        bench = self.benchmark_of.get(key[0])
        return {} if bench is None else self.vintages.get((bench, *key[1:]), {})

    def rows(self) -> pa.Table:
        """The accuracy rows: per month of origin, series, entity and horizon, and slice,
        ``<quantity>_error``, ``<quantity>_realized`` and, for a series with a benchmark,
        ``<quantity>_sq_error_vs_benchmark``, its squared error less the benchmark's. A
        month has one origin, so each is that vintage's own; a record's mean error and
        RMSE are pooled from them."""
        out = M._Table()
        for key, by in self.vintages.items():
            series, level, entity, h, quantity, provenance = key
            theirs = self._theirs(key)
            for origin, v in by.items():
                scored = v.realized is not None
                tally = M._Tally(int(v.pending), int(not scored and not v.pending), v.matured_on)
                values = {
                    f"{quantity}_error": v.error if scored else None,
                    f"{quantity}_realized": v.realized,
                }
                if series in self.benchmark_of:
                    b = theirs.get(origin)
                    both = scored and b is not None and b.realized is not None
                    values[f"{quantity}_sq_error_vs_benchmark"] = (
                        v.error**2 - b.error**2 if both and b is not None else None
                    )
                for slice_ in v.slices:
                    cell = (series, h, level, entity, slice_, origin.replace(day=1), provenance)
                    for name, value in values.items():
                        n = int(value is not None)
                        out.add(cell, tally, name, value, n, int(bool(v.input_dq)) * n)
        return out.table()

    def record(self) -> list[dict[str, Any]]:
        """Each series' record over the whole period, slice ``all`` (module docstring).
        ``n_windows`` is how many windows that do not overlap the origins hold: about the
        independent observations."""
        rows = []
        for key in sorted(self.vintages):
            series, level, entity, h, quantity, provenance = key
            by = self.vintages[key]
            months = months_of(h)
            lags = months - 1
            scored = [by[o] for o in sorted(by) if by[o].realized is not None]
            row: dict[str, Any] = {
                "series_code": series,
                "benchmark": self.benchmark_of.get(series),
                "level": level,
                "entity_code": entity,
                "horizon_sessions": h,
                "quantity": quantity,
                "provenance": provenance,
                "n_origins": len(scored),
                "n_windows": math.ceil(len(scored) / months),
                "n_pending": sum(v.pending for v in by.values()),
                "n_refused": sum(v.realized is None and not v.pending for v in by.values()),
                "first_origin": scored[0].origin.isoformat() if scored else None,
                "last_origin": scored[-1].origin.isoformat() if scored else None,
                "hac_lags": lags,
                **_errors(scored, lags),
            }
            theirs = self._theirs(key)
            both = [v for v in scored if v.origin in theirs
                    and theirs[v.origin].realized is not None]  # fmt: skip
            row |= _against(both, [theirs[v.origin] for v in both], lags)
            rows.append(row)
        return rows

    def counts(self) -> dict[str, dict[str, int]]:
        """Per provenance, the vintages scored, pending and refused."""
        out: dict[str, dict[str, int]] = {}
        for r in self.record():
            c = out.setdefault(r["provenance"], {"forecasts_scored": 0, "forecasts_pending": 0,
                                                 "forecasts_refused": 0})  # fmt: skip
            c["forecasts_scored"] += r["n_origins"]
            c["forecasts_pending"] += r["n_pending"]
            c["forecasts_refused"] += r["n_refused"]
        return dict(sorted(out.items()))

    def table(self) -> pa.Table:
        """A score run's whole-run statistics, pooled over the entities of a series: how
        many forecasts of each quantity, and the shares pending and refused. An error
        pooled over a Treasury bucket and US equity says nothing, so none is given."""
        by: dict[tuple[str, str, int, str, str], list[int]] = {}
        for r in self.record():
            key = (r["series_code"], r["level"], r["horizon_sessions"], r["quantity"],
                   r["provenance"])  # fmt: skip
            counts = by.setdefault(key, [0, 0, 0])
            for k, name in enumerate(("n_origins", "n_pending", "n_refused")):
                counts[k] += r[name]
        rows = []
        for (series, level, h, quantity, prov), (scored, pending, refused) in sorted(by.items()):
            n = scored + pending + refused
            for base, value in (
                ("n_forecasts", float(n)),
                ("pending_share", pending / n),
                ("refused_share", refused / n),
            ):
                name = M.evaluation_name(f"{quantity}_{base}", h, prov)
                rows.append(M._evaluation_row(series, level, name, value))
        return M._diagnostic_table(rows)


def _errors(scored: Sequence[Vintage], lags: int) -> dict[str, float | None]:
    if not scored:
        return dict.fromkeys(("mean_forecast", "mean_realized", "mean_error",
                              "mean_error_nw_se", "mean_error_hh_se", "rmse"))  # fmt: skip
    errors = np.array([v.error for v in scored], dtype=np.float64)
    nw, hh = _standard_errors(errors, lags)
    return {
        "mean_forecast": float(np.mean([v.forecast for v in scored])),
        "mean_realized": float(np.mean([v.realized for v in scored if v.realized is not None])),
        "mean_error": float(errors.mean()),
        "mean_error_nw_se": nw,
        "mean_error_hh_se": hh,
        "rmse": _rmse(errors),
    }


def _against(ours: Sequence[Vintage], theirs: Sequence[Vintage], lags: int) -> dict[str, Any]:
    """The comparison with the benchmark over the origins both scored."""
    if not ours:
        return {"n_common": 0} | dict.fromkeys(
            ("rmse_common", "benchmark_rmse", "sq_error_difference",
             "sq_error_difference_nw_se", "sq_error_difference_hh_se"))  # fmt: skip
    a, b = (np.array([v.error for v in vs], dtype=np.float64) for vs in (ours, theirs))
    d = a**2 - b**2
    nw, hh = _standard_errors(d, lags)
    return {
        "n_common": len(ours),
        "rmse_common": _rmse(a),
        "benchmark_rmse": _rmse(b),
        "sq_error_difference": float(d.mean()),
        "sq_error_difference_nw_se": nw,
        "sq_error_difference_hh_se": hh,
    }
