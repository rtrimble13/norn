"""Return forecasts against their realized returns (A8-6, norn#88; ADR 0007; methodology
§9.5): what :mod:`norn.evaluation.model` is for variance, for the return benchmarks.

**Pairs.** A forecast M̂ of the cumulative log total return over h sessions, made at a
month-end, with its predictive standard deviation and F(h), the risk-free log return of
the horizon known at its origin, is paired with the realized cumulative log total return y
of the same security, origin and horizon (:func:`pair_returns`), under the same pending
rule. The excess of either is about F(h).

**Baselines.** Every series is compared with zero excess, F(h) itself, which each
benchmark nests; a CAPM-implied return with the James–Stein mean too, which it does not
nest. R²_OS = 1 − ∑(y − M̂)²/∑(y − M̂_base)² over the pairs both have.

**Tests are over origins.** A test's observation is an origin's mean over its securities,
which absorbs their correlation, as Diebold–Mariano's is for variance (§9.3): of
f = (y − M̂_base)² − [(y − M̂)² − (M̂_base − M̂)²] for Clark and West's (a nested
baseline), of the difference of squared errors for Diebold and Mariano's. HAC lags are
at least ⌈h/21⌉ − 1, the month-end origins over which windows overlap.

**Per series:** the mean squared and absolute error, the information coefficient (the
cross-sectional correlation of forecast and realized return at an origin, Pearson's and
Spearman's) averaged over origins, the share of securities whose excess had the forecast's
sign, and the coverage of M̂ ± z·sd at z = 1 and 1.96, against 0.683 and 0.95.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from scipy import stats

from norn.errors import InputError
from norn.evaluation import generic as G
from norn.evaluation import model as M
from norn.evaluation.model import FloatArray, IntArray, PeriodCell

#: The baseline every return forecast has: the risk-free return, zero expected excess.
ZERO_EXCESS = "zero_excess"
CADENCE: M.Cadence = "month_end"
#: The intervals whose coverage is measured, by their names' suffix.
_INTERVALS = {"68": 1.0, "95": 1.96}

Columns = dict[str, NDArray[Any]]


@dataclass(frozen=True)
class ReturnPairs(M._Rows):
    """Return forecasts joined to their targets. ``realized`` is NaN unless scored."""

    forecast: FloatArray
    sd: FloatArray
    zero: FloatArray
    realized: FloatArray


def pair_returns(
    forecasts: pa.Table, lookup: M.Lookup, labels: M.Labels | None = None
) -> ReturnPairs:
    """Return forecasts joined to their targets.

    ``forecasts``: one row per series, (level, entity or security, origin) and horizon,
    with ``series_code``, ``level``, ``entity_code``, ``security_id``, ``origin_date``,
    ``horizon_sessions``, ``provenance``, ``input_dq``, ``fallback``, ``expected`` (M̂),
    ``sd`` and ``zero`` (F(h))."""
    targets = M._frame(lookup)
    horizon = M._column(forecasts, "horizon_sessions", np.int64)
    rows, at = M._join(forecasts, horizon, targets, labels)
    m, sd, zero = (M._column(forecasts, c, np.float64) for c in ("expected", "sd", "zero"))
    if not np.all(np.isfinite(m) & np.isfinite(zero) & np.isfinite(sd) & (sd > 0.0)):
        raise InputError("a return forecast has a finite mean, risk-free part and positive sd")
    realized = targets.log_return[at]
    return ReturnPairs(
        **rows,
        status=M._status(targets.pending[at], realized),
        forecast=m,
        sd=sd,
        zero=zero,
        realized=realized,
    )


def _correlation(a: FloatArray, b: FloatArray) -> float:
    """Pearson's, NaN with fewer than three pairs or a side that does not vary."""
    if a.size < 3 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _skill(p: ReturnPairs, i: IntArray) -> Columns:
    """What the per-series measures rest on, a row an origin, over the scored ``i``."""
    origins, at, n = np.unique(p.origin[i], return_inverse=True, return_counts=True)
    y, m, zero, sd = p.realized[i], p.forecast[i], p.zero[i], p.sd[i]

    def total(values: NDArray[Any]) -> FloatArray:
        return np.bincount(at, weights=values, minlength=origins.size)

    error = y - m
    ic, rank_ic = np.empty(origins.size), np.empty(origins.size)
    order = np.argsort(at, kind="stable")
    for k, one in enumerate(np.split(order, np.cumsum(n)[:-1])):
        ic[k] = _correlation(m[one] - zero[one], y[one] - zero[one])
        ranks = (stats.rankdata(v) for v in (m[one] - zero[one], y[one] - zero[one]))
        rank_ic[k] = _correlation(*ranks)
    return {
        "origin": origins,
        "n": n.astype(np.float64),
        "flagged": total(p.input_dq[i]),
        "squared": total(error**2),
        "absolute": total(np.abs(error)),
        "hits": total(np.sign(m - zero) == np.sign(y - zero)),
        "ic": ic,
        "rank_ic": rank_ic,
        **{f"inside_{k}": total(np.abs(error) <= z * sd) for k, z in _INTERVALS.items()},
    }


def _against(p: ReturnPairs, i: IntArray, baseline: FloatArray) -> Columns:
    """The comparison with a baseline, a row an origin, over the scored ``i`` that have
    one: the sums of both squared errors, the mean of their difference and of f."""
    origins, at, n = np.unique(p.origin[i], return_inverse=True, return_counts=True)
    y, m, b = p.realized[i], p.forecast[i], baseline[i]
    ours, theirs = (y - m) ** 2, (y - b) ** 2

    def total(values: FloatArray) -> FloatArray:
        return np.bincount(at, weights=values, minlength=origins.size)

    return {
        "origin": origins,
        "n": n.astype(np.float64),
        "flagged": total(p.input_dq[i].astype(np.float64)),
        "challenger": total(ours),
        "benchmark": total(theirs),
        "difference": total(ours - theirs) / n,
        "adjusted": total(theirs - (ours - (b - m) ** 2)) / n,
    }


def _joined(parts: Sequence[Columns]) -> Columns:
    """A cell's months as one, in order of origin, each origin once."""
    out = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    by = np.argsort(out["origin"], kind="stable")
    out = {c: v[by] for c, v in out.items()}
    if np.any(np.diff(out["origin"]) == 0):
        raise InputError("an origin of a return comparison is in two months")
    return out


def _r2(c: Columns) -> float | None:
    """R²_OS over the cell's pairs; None without a baseline error to compare with."""
    theirs = float(c["benchmark"].sum())
    return 1.0 - float(c["challenger"].sum()) / theirs if theirs > 0.0 else None


def _measures(c: Columns) -> dict[str, float | None]:
    """The per-series measures over a cell's origins, by their names."""
    n = float(c["n"].sum())
    out: dict[str, float | None] = {
        "msfe": float(c["squared"].sum()) / n,
        "mae": float(c["absolute"].sum()) / n,
        "hit_rate": float(c["hits"].sum()) / n,
    }
    for name in ("ic", "rank_ic"):
        there = c[name][~np.isnan(c[name])]
        out[name] = float(there.mean()) if there.size else None
    for k in _INTERVALS:
        out[f"interval_coverage_{k}"] = float(c[f"inside_{k}"].sum()) / n
    return out


_NO_MEASURES = (
    "msfe",
    "mae",
    "hit_rate",
    "ic",
    "rank_ic",
    *(f"interval_coverage_{k}" for k in _INTERVALS),
)


def _t(values: FloatArray, h: int) -> float | None:
    """The HAC t-statistic of a mean over month-end origins."""
    n = values.size
    if n < 2 or np.ptp(values) == 0.0:
        return None
    lags = G.newey_west_lag(n, lag_floor=M.hac_lag_floor(h, CADENCE))
    if lags >= n:
        return None
    omega = G.newey_west(values, lags=lags)
    return float(values.mean()) / math.sqrt(omega / n) if omega > 0.0 else None


def _clark_west(f: FloatArray, h: int) -> tuple[float | None, float | None]:
    """Clark and West's statistic and one-sided p on the per-origin means of f; None
    where the test does not exist."""
    n = f.size
    if n < 2 or np.ptp(f) == 0.0:
        return None, None
    lags = G.newey_west_lag(n, lag_floor=M.hac_lag_floor(h, CADENCE))
    if lags >= n:
        return None, None
    try:
        cw = G.clark_west_adjusted(f, lags=lags)
    except ValueError:
        return None, None
    return cw.statistic, cw.p_value


def _baselines(
    p: ReturnPairs, order: IntArray, baselines: Mapping[str, Sequence[str]]
) -> dict[str, FloatArray]:
    """Per baseline, each row's value of it: NaN where the row's series is not compared
    with it, or it has none scored."""
    out: dict[str, FloatArray] = {}
    for name in sorted({b for given in baselines.values() for b in given}):
        challengers = {c: name for c, given in baselines.items() if name in given}
        if name == ZERO_EXCESS:
            mine = np.isin(p.s, [i for i, c in enumerate(p.series) if c in challengers])
            out[name] = np.where(mine, p.zero, math.nan)
        else:
            out[name] = M._benchmark_values(p, order, challengers, p.forecast)
    return out


def _cells(
    p: ReturnPairs, order: IntArray, months: bool
) -> Iterator[tuple[M.Cell, M._Tally, IntArray]]:
    crossed = None if months else M.PROMOTION_CELLS
    for (series, h, level, entity, month, prov), group in M._groups(p, order, months):
        for slice_, members in M._in_slices(p, group, crossed):
            i = members[p.status[members] == M._IS_SCORED]
            yield (series, h, level, entity, slice_, month, prov), M._Tally.of(p, members), i


def return_rows(pairs: ReturnPairs, *, baselines: Mapping[str, Sequence[str]]) -> pa.Table:
    """The accuracy rows of a month's return forecasts (module docstring): each measure,
    and ``oos_r2_vs_<baseline>``. A month has one origin or a few, so no test."""
    order = M._ordered(pairs)
    theirs = _baselines(pairs, order, baselines)
    out = M._Table()
    for cell, tally, i in _cells(pairs, order, True):
        n, flagged = int(i.size), int(np.count_nonzero(pairs.input_dq[i]))
        values = _measures(_skill(pairs, i)) if n else dict.fromkeys(_NO_MEASURES)
        for name, value in values.items():
            out.add(cell, tally, name, value, n, flagged)
        for name in baselines.get(cell[0], ()):
            j = i[~np.isnan(theirs[name][i])]
            r2 = _r2(_against(pairs, j, theirs[name])) if j.size else None
            flagged = int(np.count_nonzero(pairs.input_dq[j]))
            out.add(cell, tally, f"oos_r2_vs_{name}", r2, int(j.size), flagged)
    return out.table()


@dataclass
class ReturnLosses:
    """What a period's comparisons of return forecasts rest on, accumulated month by
    month: per series cell, the forecasts scored, pending and refused and the measures'
    sums an origin; per challenger cell and baseline, the comparison's."""

    baselines: Mapping[str, Sequence[str]]
    counts: dict[PeriodCell, list[int]] = field(default_factory=dict)
    skill: dict[PeriodCell, list[Columns]] = field(default_factory=dict)
    paired: dict[tuple[PeriodCell, str], list[Columns]] = field(default_factory=dict)

    def add(self, pairs: ReturnPairs) -> None:
        """A month's pairs, whole."""
        order = M._ordered(pairs)
        theirs = _baselines(pairs, order, self.baselines)
        for (series, h, level, entity, slice_, _, prov), tally, i in _cells(pairs, order, False):
            cell: PeriodCell = (series, h, level, entity, slice_, prov)
            counts = self.counts.setdefault(cell, [0, 0, 0])
            for k, n in enumerate((int(i.size), tally.n_pending, tally.n_refused)):
                counts[k] += n
            if i.size:
                self.skill.setdefault(cell, []).append(_skill(pairs, i))
            for name in self.baselines.get(series, ()):
                j = i[~np.isnan(theirs[name][i])]
                if j.size:
                    self.paired.setdefault((cell, name), []).append(
                        _against(pairs, j, theirs[name])
                    )

    def _sorted(self) -> list[PeriodCell]:
        return sorted(self.counts, key=lambda c: (c[0], c[1], c[2], c[3] or "", c[4], c[5]))

    def comparisons(self, alpha: float) -> list[dict[str, Any]]:
        """Each series against each of its baselines over the period (§9.8): R²_OS, both
        tests, and the verdict at ``alpha``: ``beats`` when R²_OS > 0 and the baseline's
        test rejects, Clark and West's against zero excess, which every series nests, and
        Diebold and Mariano's one-sided test against another series."""
        if not 0.0 < alpha < 0.5:
            raise InputError(f"a report's significance level is in (0, 0.5), got {alpha}")
        rows = []
        for cell in self._sorted():
            series, h, level, entity, slice_, provenance = cell
            scored, pending, refused = self.counts[cell]
            for name in self.baselines.get(series, ()):
                parts = self.paired.get((cell, name))
                c = None if parts is None else _joined(parts)
                r2 = None if c is None else _r2(c)
                nested = name == ZERO_EXCESS
                cw: tuple[float | None, float | None] = (None, None)
                dm: tuple[float | None, float | None, int | None] = (None, None, None)
                pairs = 0
                if c is not None:
                    pairs = int(c["n"].sum())
                    dm = M._dm(c["difference"], h, CADENCE)
                    if nested:
                        cw = _clark_west(c["adjusted"], h)
                p = cw[1] if nested else dm[1]
                if r2 is None or p is None:
                    verdict = "not_testable"
                else:
                    verdict = "beats" if r2 > 0.0 and p < alpha else "does_not_beat"
                rows.append(
                    {
                        "challenger": series,
                        "benchmark": name,
                        "horizon_sessions": h,
                        "level": level,
                        "entity_code": entity,
                        "slice": slice_,
                        "provenance": provenance,
                        "n_origins": 0 if c is None else int(c["origin"].size),
                        "n_months": 0 if c is None else _months(c["origin"]),
                        "n_pairs": pairs,
                        "n_scored": scored,
                        "n_pending": pending,
                        "n_refused": refused,
                        "msfe_challenger": None
                        if c is None
                        else float(c["challenger"].sum()) / pairs,
                        "msfe_benchmark": None
                        if c is None
                        else float(c["benchmark"].sum()) / pairs,
                        "oos_r2": r2,
                        "mean_difference": None if c is None else float(c["difference"].mean()),
                        "hac_lags": dm[2],
                        "test": "clark_west" if nested else "diebold_mariano",
                        "statistic": cw[0] if nested else dm[0],
                        "p": p,
                        "dm_stat": dm[0],
                        "dm_p_less": dm[1],
                        "verdict": verdict,
                    }
                )
        return rows

    def skills(self) -> list[dict[str, Any]]:
        """Each series' measures over the period, the information coefficients with their
        HAC t-statistics over origins. The regime × size cells are left out."""
        rows = []
        for cell in self._sorted():
            if "/" in cell[4] or cell not in self.skill:
                continue
            c = _joined(self.skill[cell])
            row: dict[str, Any] = {
                "series_code": cell[0],
                "horizon_sessions": cell[1],
                "level": cell[2],
                "entity_code": cell[3],
                "slice": cell[4],
                "provenance": cell[5],
                "n_origins": int(c["origin"].size),
                "n_scored": int(c["n"].sum()),
                **_measures(c),
            }
            for name in ("ic", "rank_ic"):
                row[f"{name}_t"] = _t(c[name][~np.isnan(c[name])], cell[1])
            rows.append(row)
        return rows

    def table(self) -> pa.Table:
        """A score run's whole-run statistics (:class:`norn.evaluation.model.RunStatistics`'
        layout), slice ``all``: the counts, each measure, and per baseline R²_OS with
        the test's one-sided p."""
        rows = []
        tested = {
            (r["challenger"], r["horizon_sessions"], r["level"], r["entity_code"],
             r["provenance"], r["benchmark"]): r
            for r in self.comparisons(0.05)
            if r["slice"] == "all"
        }  # fmt: skip
        for cell in self._sorted():
            series, h, level, entity, slice_, prov = cell
            if slice_ != "all":
                continue
            scored, pending, refused = self.counts[cell]
            n = scored + pending + refused
            values: dict[str, float | None] = {
                "n_forecasts": float(n),
                "pending_share": pending / n,
                "refused_share": refused / n,
                **(
                    _measures(_joined(self.skill[cell]))
                    if cell in self.skill
                    else dict.fromkeys(_NO_MEASURES)
                ),
            }
            for name in self.baselines.get(series, ()):
                r = tested[(series, h, level, entity, prov, name)]
                values[f"oos_r2_vs_{name}"] = r["oos_r2"]
                values[f"{r['test']}_p_vs_{name}"] = r["p"]
            for base, value in values.items():
                name = M.evaluation_name(base, h, prov)
                rows.append(M._evaluation_row(series, level, name, value))
        return M._diagnostic_table(rows)


def _months(origins: IntArray) -> int:
    return int(np.unique(origins.astype("datetime64[D]").astype("datetime64[M]")).size)
