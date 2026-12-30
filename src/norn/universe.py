"""The coverage universe and its history requirements (ADR 0004; methodology §3.2, §4.1).

**Covered** at origin t: a security that has a bar on t and whose instrument type on t
is common stock, an ETF or a fund. It enters on its first bar and leaves after its
last; it is never dropped because it later died, and nothing dated after t decides
anything here: a security with no bar on t is simply not a candidate on t, and the
only lifecycle date read is its first bar, which precedes any bar it has.

**Instrument type** on t is read from the attribute snapshot row in force on t
(fafnir ADR 0030); before a security's first snapshot it is the ``*_current``
attribute, today's value. That is a known look-ahead, stated as the limitation
:data:`LIMITATION_TYPE_CURRENT` and marked on every row it decided
(``type_source = "current"``). An ETF is a security flagged ``is_etf``; a fund one
flagged ``is_fund`` and not ``is_etf``; common stock one whose vendor category is in
:attr:`~norn.model.UniverseConfig.common_stock_categories` and that is flagged
neither. Anything else is out of scope, and counted.

**History requirements** (ADR 0004 decision 2), from the security's first bar
(``panel_universe.first_trade_date``):

- a realized estimate over n sessions needs n sessions since the first bar (its
  ``min_valid_fraction`` is the estimator's, A4-4);
- a trailing return over m months needs the first bar on or before its anchor, the
  last session on or before t's date minus m calendar months (§5.1; the day is
  clamped to the month's length);
- EWMA and HAR need 63 valid one-session returns, and GARCH-t and GJR-skew-t 504 in
  the fit window, both counted over the ``history_window`` sessions ending at t (the
  fit window): a security whose first bar precedes that window is credited only with
  the valid returns inside it;
- a security-return benchmark needs 252 sessions since the first bar (its 12 monthly
  returns are counted with the benchmarks, VM-A5).

A valid one-session return (§3.2): a bar with a non-null ``total_return``, one session
spanned, −1 < R ≤ ``return_screen_upper``, not the reversal of a screened print (the
next bar's return, :func:`screen_pairs`), and a non-null ``rf_return`` that session.
A covered security short of a requirement gets no value for that output, and the
shortfall is counted by reason (``short_history_<requirement>``) on every origin.

Reads are checked against each other: a bar on a day that is not a session, or
before the security's first bar, is refused (exit 3) rather than guessed around.
"""

from __future__ import annotations

import calendar as _calendar
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cached_property
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from norn.data import READ_BATCH_SIZE, Source, batches
from norn.errors import InputError
from norn.model import UNIVERSE_V1, UniverseConfig

COMMON_STOCK = "common_stock"
ETF = "etf"
FUND = "fund"
#: The instrument types in the coverage universe.
COVERED_TYPES = (COMMON_STOCK, ETF, FUND)

#: Exclusion reasons for a security with a bar on the origin that is not covered.
TYPE_EXCLUDED = "type_excluded"
TYPE_UNKNOWN = "type_unknown"

#: The limitation every output covered through ``*_current`` attributes carries
#: (ADR 0004 decision 4; methodology §11.4), in the manifest's limitations shape.
LIMITATION_TYPE_CURRENT: dict[str, str] = {
    "code": "instrument_type_current",
    "text": (
        "Before a security's first attribute snapshot (fafnir ADR 0030), its instrument "
        "type, fund flags, currency and exchange are today's values (*_current), not "
        "those in force on the origin: coverage read them as of today."
    ),
}


def requirements(config: UniverseConfig) -> tuple[str, ...]:
    """The history requirements' codes, in a fixed order."""
    return (
        *(f"realized_{n}" for n in config.realized_windows),
        *(f"trailing_{m}m" for m in config.trailing_return_months),
        "ewma_har",
        "garch",
        "benchmark",
    )


def reasons(config: UniverseConfig) -> tuple[str, ...]:
    """Every reason :attr:`Coverage.counts` reports, in a fixed order."""
    return (TYPE_EXCLUDED, TYPE_UNKNOWN, *(f"short_history_{r}" for r in requirements(config)))


@dataclass
class Coverage:
    """Who is covered on each origin, and every shortfall, counted.

    ``covered`` has one row per origin and covered security, sorted by origin then
    ``security_id``: its ``instrument_type``, ``type_source`` (``snapshot`` or
    ``current``), ``sessions_since_first``, ``valid_returns`` (in the history
    window) and one ``eligible_<requirement>`` column per requirement. ``counts`` has
    one row per origin and reason (:func:`reasons`), zero included.
    """

    origins: list[date]
    covered: pa.Table
    counts: pa.Table
    limitations: list[dict[str, str]]
    lineage: list[dict[str, Any]] = field(default_factory=list)

    def members(self, origin: date) -> list[int]:
        """The covered securities on ``origin``, in order."""
        rows = self.covered.filter(pc.equal(self.covered["origin"], pa.scalar(origin, pa.date32())))
        return [int(s) for s in rows["security_id"].to_pylist()]

    @cached_property
    def _count_index(self) -> dict[tuple[date, str], int]:
        return {
            (d, reason): int(c)
            for d, reason, c in zip(
                self.counts["origin"].to_pylist(),
                self.counts["reason"].to_pylist(),
                self.counts["count"].to_pylist(),
                strict=True,
            )
        }

    def count(self, origin: date, reason: str) -> int:
        """How many securities ``reason`` applied to on ``origin``."""
        return self._count_index[(origin, reason)]

    def totals(self) -> dict[str, int]:
        """Each reason's count summed over the origins."""
        out: dict[str, int] = {}
        for r in self.counts.to_pylist():
            out[r["reason"]] = out.get(r["reason"], 0) + int(r["count"])
        return out


def minus_months(day: date, months: int) -> date:
    """``day`` minus ``months`` calendar months, the day clamped to the month's length."""
    y, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    month = m + 1
    return date(y, month, min(day.day, _calendar.monthrange(y, month)[1]))


def instrument_type(
    category: str | None, is_etf: bool | None, is_fund: bool | None, config: UniverseConfig
) -> str:
    """An instrument's type from its attributes: ``etf``, ``fund``, ``common_stock``,
    ``other`` or ``unknown`` (no category and no flag)."""
    if is_etf:
        return ETF
    if is_fund:
        return FUND
    if category in config.common_stock_categories:
        return COMMON_STOCK
    if category is None:
        return "unknown"
    return "other"


def coverage(
    source: Source,
    start: date,
    end: date,
    config: UniverseConfig = UNIVERSE_V1,
    *,
    batch_size: int = READ_BATCH_SIZE,
) -> Coverage:
    """The coverage universe on every session from ``start`` to ``end``.

    Reads the calendar, the universe and the rates, then the prices over the history
    window before ``start`` and the attribute snapshots ``batch_size`` securities at a
    time (the performance budgets), and merges: nothing here depends on another
    security, so the result is the one a single read gives (:func:`merge_coverage`).
    Every read's lineage block is kept on the result.
    """
    plan = plan_reads(source, start, end, config)
    rates = source.rates(plan.lookback, end)
    lineage = [*plan.lineage, rates.lineage]
    parts = []
    for batch in batches(plan.ids, batch_size):
        prices = source.prices(plan.lookback, end, batch)
        snapshots = source.attribute_snapshots(start, end, batch)
        parts.append(
            compute_coverage(
                sessions=plan.sessions,
                universe=plan.universe_of(batch),
                prices=prices.table,
                rates=rates.table,
                snapshots=snapshots.table,
                start=start,
                end=end,
                config=config,
            )
        )
        lineage += [prices.lineage, snapshots.lineage]
    result = merge_coverage(parts)
    result.lineage = lineage
    return result


@dataclass(frozen=True)
class CoverageReads:
    """What coverage reads once for every batch, and the range its prices need.

    ``sessions`` are the XNYS sessions from the first bar of any security in ``universe``
    (or the history window, if earlier) to the end; ``lookback`` the first session whose
    prices the coverage of the first origin needs; ``ids`` the securities, in order.
    """

    sessions: tuple[date, ...]
    lookback: date
    ids: tuple[int, ...]
    universe: pa.Table
    lineage: tuple[dict[str, Any], ...]

    def universe_of(self, ids: Sequence[int]) -> pa.Table:
        """The ``panel_universe`` rows of ``ids``."""
        wanted = pa.array(list(ids), pa.int64())
        return self.universe.filter(pc.is_in(self.universe["security_id"], value_set=wanted))


def plan_reads(
    source: Source, start: date, end: date, config: UniverseConfig = UNIVERSE_V1
) -> CoverageReads:
    """The universe and the calendar for coverage from ``start`` to ``end``."""
    if end < start:
        raise InputError(f"coverage: end date {end} precedes start date {start}")
    universe = source.universe(start, end)
    firsts = [d for d in universe.table["first_trade_date"].to_pylist() if d is not None]
    # Enough calendar days for the history window's sessions, and back to every
    # first bar, so sessions since it are counted on the calendar itself.
    back = start - timedelta(days=int(config.history_window * 7 / 5 * 1.1) + 31)
    calendar = source.calendar(min([back, *firsts]), end)
    sessions = _sessions(calendar.table)
    # One session more than the window, so that the window's first return can be
    # recognised as the reversal of a screened print on the session before it (§3.2).
    lookback = _lookback_start(sessions, start, config.history_window + 1)
    ids = sorted(int(s) for s in universe.table["security_id"].to_pylist())
    if not ids:
        raise InputError(f"coverage: no security has a bar from {start} to {end}")
    return CoverageReads(
        tuple(sessions), lookback, tuple(ids), universe.table, (calendar.lineage, universe.lineage)
    )


def merge_coverage(parts: Sequence[Coverage]) -> Coverage:
    """One coverage from computations over disjoint batches of securities on the same
    origins: ``covered`` re-sorted by origin then ``security_id``, ``counts`` summed per
    origin and reason, a limitation kept if any batch has it."""
    if not parts:
        raise ValueError("nothing to merge")
    first = parts[0]
    if any(p.origins != first.origins for p in parts):
        raise ValueError("only coverages over the same origins merge")
    if len(parts) == 1:
        return first
    covered = (
        pa.concat_tables([p.covered for p in parts])
        .sort_by([("origin", "ascending"), ("security_id", "ascending")])
        .combine_chunks()
    )
    keys = list(
        zip(first.counts["origin"].to_pylist(), first.counts["reason"].to_pylist(), strict=True)
    )
    total = np.zeros(len(keys), dtype=np.int64)
    for p in parts:
        got = list(zip(p.counts["origin"].to_pylist(), p.counts["reason"].to_pylist(), strict=True))
        if got != keys:
            raise ValueError("only coverages counting the same reasons merge")
        total += np.asarray(p.counts["count"].to_numpy(), dtype=np.int64)
    counts = first.counts.set_column(
        first.counts.schema.get_field_index("count"), "count", pa.array(total, pa.int64())
    )
    limitations: list[dict[str, str]] = []
    for p in parts:
        for item in p.limitations:
            if item not in limitations:
                limitations.append(item)
    return Coverage(first.origins, covered, counts, limitations)


def _sessions(calendar: pa.Table) -> list[date]:
    days = [
        d
        for d, is_open in zip(
            calendar["date"].to_pylist(), calendar["is_open"].to_pylist(), strict=True
        )
        if is_open
    ]
    return sorted(set(days))


def screen_pairs(total_return: np.ndarray, upper: float) -> tuple[np.ndarray, np.ndarray]:
    """The return screen of methodology §3.2 on one security's bars, in session order.

    Returns ``(printed, reversal)``: ``printed`` marks a return above ``upper``, a bad
    print; ``reversal`` marks the next bar's return, computed from the same bad close,
    unless it is NULL or itself screened. Both are excluded and counted under the
    screen (norn#51). A reversal does not invalidate the bar after it: the close it
    ends on is a good one. ``total_return`` is NaN where NULL. This is the one place
    the screen is applied: the coverage count and :func:`norn.realized.classify` both
    call it.
    """
    ret = np.asarray(total_return, dtype=np.float64)
    has = ~np.isnan(ret)
    printed = has & (ret > upper)
    reversal = np.zeros(ret.size, dtype=bool)
    reversal[1:] = printed[:-1] & has[1:] & ~printed[1:]
    return printed, reversal


def _lookback_start(sessions: Sequence[date], start: date, window: int) -> date:
    """The first session of the history window ending at the first origin."""
    first = int(np.searchsorted(np.array(sessions, dtype="datetime64[D]"), np.datetime64(start)))
    return sessions[max(0, first - (window - 1))] if sessions else start


def compute_coverage(
    *,
    sessions: Sequence[date],
    universe: pa.Table,
    prices: pa.Table,
    rates: pa.Table,
    snapshots: pa.Table,
    start: date,
    end: date,
    config: UniverseConfig = UNIVERSE_V1,
) -> Coverage:
    """:func:`coverage` on tables already read.

    ``sessions`` are the open XNYS sessions, from at least every first bar and the
    history window before ``start`` to ``end``; ``prices`` and ``rates`` cover the
    window.
    """
    cal = np.array(sorted(sessions), dtype="datetime64[D]")
    position = {d: i for i, d in enumerate(sorted(sessions))}
    lo, hi = np.datetime64(start), np.datetime64(end)
    origin_idx = np.flatnonzero((cal >= lo) & (cal <= hi))
    if origin_idx.size == 0:
        raise InputError(f"coverage: no XNYS session from {start} to {end}")
    origins = [d.item() for d in cal[origin_idx]]
    n = len(cal)
    window = config.history_window
    reqs = requirements(config)

    # The risk-free return each session: a valid return needs one.
    rf_ok = np.zeros(n, bool)
    for day, rf in zip(rates["date"].to_pylist(), rates["rf_return"].to_pylist(), strict=True):
        i = position.get(day)
        if i is not None and rf is not None:
            rf_ok[i] = True

    # Trailing anchors per origin: the last session on or before t minus m months.
    anchors: dict[int, np.ndarray] = {}
    for m in config.trailing_return_months:
        targets = np.array([minus_months(d, m) for d in origins], dtype="datetime64[D]")
        k = np.searchsorted(cal, targets, side="right") - 1
        anchors[m] = k  # -1: before the calendar, so no bar can be on or before it

    by_security = _rows_by_security(prices, position)
    snaps = _snapshots_by_security(snapshots)
    meta = {int(r["security_id"]): r for r in universe.to_pylist()}

    columns: dict[str, list[np.ndarray]] = {
        "origin": [],
        "security_id": [],
        "instrument_type": [],
        "type_source": [],
        "sessions_since_first": [],
        "valid_returns": [],
        **{f"eligible_{r}": [] for r in reqs},
    }
    counts = {reason: np.zeros(len(origins), np.int64) for reason in reasons(config)}
    used_current = False

    for sid in sorted(by_security):
        if sid not in meta:
            raise InputError(f"security {sid} has bars but no panel_universe row")
        row = meta[sid]
        idx, total_return, spanned = by_security[sid]
        has_bar = np.zeros(n, bool)
        has_bar[idx] = True
        first = row["first_trade_date"]
        if first is None or first not in position:
            raise InputError(
                f"security {sid}: first_trade_date {first} is not an XNYS session",
                security_id=sid,
            )
        first_i = position[first]
        if idx.size and idx.min() < first_i:
            raise InputError(
                f"security {sid} has a bar before its first_trade_date {first}",
                security_id=sid,
            )
        valid = np.zeros(n, bool)
        printed, reversal = screen_pairs(total_return, config.return_screen_upper)
        ok = ~np.isnan(total_return) & (spanned == 1) & (total_return > -1.0) & ~printed & ~reversal
        valid[idx[ok]] = True
        valid &= rf_ok
        cum = np.concatenate([[0], np.cumsum(valid)])

        on = origin_idx[has_bar[origin_idx]]
        if on.size == 0:
            continue
        pos = np.searchsorted(origin_idx, on)
        kinds, sources = _types_on(on, cal, snaps.get(sid), row, config)
        used_current |= bool(np.any(sources == "current"))
        in_scope = np.isin(kinds, COVERED_TYPES)
        np.add.at(counts[TYPE_EXCLUDED], pos[kinds == "other"], 1)
        np.add.at(counts[TYPE_UNKNOWN], pos[kinds == "unknown"], 1)
        on, pos, kinds, sources = on[in_scope], pos[in_scope], kinds[in_scope], sources[in_scope]
        if on.size == 0:
            continue

        since_first = on - first_i
        valid_in_window = cum[on + 1] - cum[np.maximum(on + 1 - window, 0)]
        eligible: dict[str, np.ndarray] = {}
        for w in config.realized_windows:
            eligible[f"realized_{w}"] = since_first >= w
        for m in config.trailing_return_months:
            eligible[f"trailing_{m}m"] = anchors[m][pos] >= first_i
        eligible["ewma_har"] = valid_in_window >= config.history_min_ewma_har
        eligible["garch"] = valid_in_window >= config.history_min_garch
        eligible["benchmark"] = since_first >= config.history_min_returns
        for r in reqs:
            np.add.at(counts[f"short_history_{r}"], pos[~eligible[r]], 1)

        columns["origin"].append(cal[on])
        columns["security_id"].append(np.full(on.size, sid, np.int64))
        columns["instrument_type"].append(kinds)
        columns["type_source"].append(sources)
        columns["sessions_since_first"].append(since_first.astype(np.int32))
        columns["valid_returns"].append(valid_in_window.astype(np.int32))
        for r in reqs:
            columns[f"eligible_{r}"].append(eligible[r])

    covered = _covered_table(columns, reqs)
    count_rows = [
        {"origin": d, "reason": reason, "count": int(counts[reason][k])}
        for k, d in enumerate(origins)
        for reason in reasons(config)
    ]
    count_table = pa.Table.from_pylist(
        count_rows,
        schema=pa.schema([("origin", pa.date32()), ("reason", pa.string()), ("count", pa.int64())]),
    )
    limitations = [dict(LIMITATION_TYPE_CURRENT)] if used_current else []
    return Coverage(origins, covered, count_table, limitations)


def _rows_by_security(
    prices: pa.Table, position: dict[date, int]
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per security: its bars' session positions, total returns (NaN for null) and
    sessions spanned (0 for null), in session order."""
    sid = prices["security_id"].to_numpy()
    days = prices["trade_date"].to_pylist()
    total = np.array(
        [np.nan if v is None else v for v in prices["total_return"].to_pylist()], float
    )
    spanned = np.array([0 if v is None else v for v in prices["sessions_spanned"].to_pylist()])
    idx = np.empty(len(days), np.int64)
    for k, d in enumerate(days):
        i = position.get(d)
        if i is None:
            raise InputError(
                f"security {int(sid[k])} has a bar on {d}, which is not an XNYS session",
                security_id=int(sid[k]),
            )
        idx[k] = i
    out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    order = np.lexsort((idx, sid))
    sid, idx, total, spanned = sid[order], idx[order], total[order], spanned[order]
    bounds = np.flatnonzero(np.diff(sid)) + 1
    for part in np.split(np.arange(len(sid)), bounds):
        if part.size:
            if np.any(np.diff(idx[part]) == 0):
                raise InputError(f"security {int(sid[part[0]])} has two bars on one session")
            out[int(sid[part[0]])] = (idx[part], total[part], spanned[part])
    return out


def _snapshots_by_security(snapshots: pa.Table) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = {}
    for r in sorted(snapshots.to_pylist(), key=lambda r: (r["security_id"], r["snapshot_date"])):
        out.setdefault(int(r["security_id"]), []).append(r)
    return out


def _types_on(
    on: np.ndarray,
    cal: np.ndarray,
    snaps: list[dict[str, Any]] | None,
    row: dict[str, Any],
    config: UniverseConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """The instrument type on each origin session ``on``, and where it came from."""
    current = instrument_type(
        row["vendor_category_current"], row["is_etf_current"], row["is_fund_current"], config
    )
    kinds = np.full(on.size, current, dtype=object)
    sources = np.full(on.size, "current", dtype=object)
    if snaps:
        dates = np.array([s["snapshot_date"] for s in snaps], dtype="datetime64[D]")
        k = np.searchsorted(dates, cal[on], side="right") - 1
        for j in np.flatnonzero(k >= 0):
            s = snaps[int(k[j])]
            kinds[j] = instrument_type(s["vendor_category"], s["is_etf"], s["is_fund"], config)
            sources[j] = "snapshot"
    return kinds.astype(str), sources.astype(str)


def types_by_session(
    sessions: Sequence[date],
    universe: pa.Table,
    snapshots: pa.Table,
    config: UniverseConfig = UNIVERSE_V1,
) -> dict[int, np.ndarray]:
    """Each security's instrument type on every session of ``sessions``, by the rule
    :func:`compute_coverage` applies on an origin: the attribute snapshot in force,
    else today's ``*_current`` attributes (ADR 0004 decision 4). The walk-forward reads
    it on a refit's session, which need not be an origin of the run (HAR's proxy is
    chosen by the type on the refit origin, methodology §6.8)."""
    cal = np.array(sorted(sessions), dtype="datetime64[D]")
    every = np.arange(cal.size)
    snaps = _snapshots_by_security(snapshots)
    out: dict[int, np.ndarray] = {}
    for row in sorted(universe.to_pylist(), key=lambda r: int(r["security_id"])):
        sid = int(row["security_id"])
        kinds, _ = _types_on(every, cal, snaps.get(sid), row, config)
        out[sid] = kinds
    return out


def _covered_table(columns: dict[str, list[np.ndarray]], reqs: Sequence[str]) -> pa.Table:
    def cat(name: str, dtype: Any) -> np.ndarray:
        parts = columns[name]
        return np.concatenate(parts) if parts else np.array([], dtype=dtype)

    origin = cat("origin", "datetime64[D]")
    security = cat("security_id", np.int64)
    order = np.lexsort((security, origin))
    fields: dict[str, pa.Array] = {
        "origin": pa.array(origin[order].astype("datetime64[D]"), pa.date32()),
        "security_id": pa.array(security[order], pa.int64()),
        "instrument_type": pa.array(cat("instrument_type", str)[order].tolist(), pa.string()),
        "type_source": pa.array(cat("type_source", str)[order].tolist(), pa.string()),
        "sessions_since_first": pa.array(cat("sessions_since_first", np.int32)[order], pa.int32()),
        "valid_returns": pa.array(cat("valid_returns", np.int32)[order], pa.int32()),
    }
    for r in reqs:
        fields[f"eligible_{r}"] = pa.array(cat(f"eligible_{r}", bool)[order], pa.bool_())
    return pa.table(fields)


@dataclass(frozen=True)
class Delisting:
    """A security's delisting as a scoring run knows it (methodology §9.1; ADR 0003
    decisions 10 and 11; fafnir ADR 0040 §8).

    ``last_bar`` is ``panel_universe.last_trade_date``; ``instrument_type`` the type on
    that bar, by the rule coverage applies (the snapshot in force, else ``*_current``).
    ``imputed_*`` is fu's imputed delisting return, the first ``return_imputed`` row
    dated after the last bar, when the read holds one, and ``fu_run_id`` the fu run it
    came from (the target's lineage).
    """

    security_id: int
    last_bar: date
    delisted_date: date
    instrument_type: str
    imputed_date: date | None
    imputed_return: float | None
    fu_run_id: str | None

    @property
    def fu_covers(self) -> bool:
        """Whether fu imputes its delisting return: common stock (fafnir ADR 0040 §8)."""
        return self.instrument_type == COMMON_STOCK

    @property
    def closes_at_nav(self) -> bool:
        """A fund or ETF that closes: zero after its last bar (ADR 0003 decision 11)."""
        return self.instrument_type in (ETF, FUND)

    @property
    def pending(self) -> bool:
        """Common stock whose imputed return is not loaded (ADR 0003 decision 10)."""
        return self.fu_covers and self.imputed_return is None


def pending_inputs(
    universe: pa.Table,
    snapshots: pa.Table,
    delisting_returns: pa.Table,
    config: UniverseConfig = UNIVERSE_V1,
) -> dict[int, Delisting]:
    """Each delisted security's :class:`Delisting`: what a target whose window holds its
    last bar waits on (methodology §9.1).

    A security is delisted when ``panel_universe`` records a ``delisted_date`` and a
    last bar. ``delisting_returns`` is the ``delisting_returns`` read (``duk factor
    specific``, the rows fu flags ``return_imputed``) as the scoring run makes it; a
    row dated on or before the last bar is not a delisting return and is ignored. A
    security with no delisting recorded is not here: a window it does not trade to the
    end of is refused, not pending (``no_bar_at_maturity``).
    """
    snaps = _snapshots_by_security(snapshots)
    imputed: dict[int, list[dict[str, Any]]] = {}
    for r in sorted(delisting_returns.to_pylist(), key=lambda r: (r["security_id"], r["date"])):
        if r["return_imputed"] and r["total_return"] is not None:
            imputed.setdefault(int(r["security_id"]), []).append(r)
    out: dict[int, Delisting] = {}
    for row in sorted(universe.to_pylist(), key=lambda r: int(r["security_id"])):
        sid = int(row["security_id"])
        last, delisted = row["last_trade_date"], row["delisted_date"]
        if delisted is None or last is None:
            continue
        on = np.array([0])
        cal = np.array([last], dtype="datetime64[D]")
        kinds, _ = _types_on(on, cal, snaps.get(sid), row, config)
        hit = next((r for r in imputed.get(sid, []) if r["date"] > last), None)
        out[sid] = Delisting(
            security_id=sid,
            last_bar=last,
            delisted_date=delisted,
            instrument_type=str(kinds[0]),
            imputed_date=None if hit is None else hit["date"],
            imputed_return=None if hit is None else float(hit["total_return"]),
            fu_run_id=None if hit is None else str(hit["run_id"]),
        )
    return out
