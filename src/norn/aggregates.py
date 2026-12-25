"""The market and the size buckets, point in time; sectors gated on fafnir ADR 0028
(ADR 0004 decisions 5–7; methodology §3.3, §4.2–§4.4).

**Members** (§4.2). A security is a member for session s when, at the close of s − 1,
it is covered common stock (:mod:`norn.universe`, the only place coverage is decided)
with ``share_class_role`` = ``own`` (the class that carries the issuer's whole cap), a
bar traded in USD (``panel_prices.currency``) and a point-in-time market cap > 0
(``mcap_known_from`` ≤ the bar's date: a read that serves a cap before it was known is
refused, exit 3). A secondary class (no cap of its own: the golden fixture's 1015) is
not a member: excluded and counted (``share_class_role``), never given a cap.

**Weights and returns** (§4.3). w_{i,s} = MC_{i,s−1} / ∑_j MC_{j,s−1} and
R_{A,s} = ∑_i w_{i,s} R_{i,s}, the members' total returns (fafnir's one definition):

- a **halted** member (no bar on s) keeps its weight at its last cap, its last price
  carried (a zero return), and its gap return enters in full on the session it
  reopens, with the weight it carried: the index's own buy-and-hold return. It is
  carried for at most ``halt_carry_max_days`` after its last bar, then dropped
  (``carry_expired``);
- a member that **delists** gives its last bar as its last return; on the first
  session without a bar on which its delisting is known (``delist_event_date``, or
  ``delisted_date`` when no event date is recorded, on or before that session, §3.5)
  it leaves and its weight is redistributed. Until its delisting is known it is a
  halted member: nothing later is read. This is the **input** aggregate (§4.3);
- a member's **screened** or NULL return on s (§3.2–§3.3, by the one validity rule in
  :class:`norn.realized.Returns`) is excluded from that session's sum and the other
  members' weights renormalized, counted (``screened``, ``missing``), never zero. A
  close whose return was screened is a bad print: its cap is not used, so the member
  is not a member on the next session (``screened_close``), and the print's reversal
  never enters the aggregate.

**Size buckets** (§4.3). At each month-end review t_m, the members for session
t_m + 1 (as known at the close of t_m: halted members included, at their carried
caps) are ranked by market cap, ties by ``security_id``, and the member of rank k
(0-based) of N goes to bucket ⌊``size_buckets`` · k / N⌋ + 1, bucket 1 the smallest:
count quantiles whose sizes differ by at most one. The buckets hold from t_m + 1 to
the next month-end; within each, the members on s that are in the bucket are
cap-weighted as the market is. A security that joins after the review waits for the
next one.

**Aggregates have no range** (§4.3): :func:`norn.realized.aggregate_returns` gives an
aggregate's :class:`~norn.realized.Returns` with no range on any session, its range
estimators are refused ``no_range`` (:func:`norn.realized.aggregate_estimates`), and
HAR's measure is the squared return (:class:`norn.volatility.har.Subject`).

**Delistings and the pending target** (ADR 0003 decision 11, ADR 0004 decision 7).
Every member that leaves an aggregate by delisting is listed with its carried cap
(:attr:`Aggregates.delistings`). :func:`pending_delistings` joins them with fu's
imputed returns as a scoring run reads them: one without it is a **pending input**,
and a target aggregate whose window holds it is pending. The target aggregate itself
is VM-A8's (:func:`target_aggregate`).

**Sectors** wait on fafnir ADR 0028 (§4.4): a configuration asking for them is refused
(exit 3) before anything is read, and today's classification is never used.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from norn.data import READ_BATCH_SIZE, Source
from norn.errors import InputError, PendingReason, ReadGated, TargetRefusal
from norn.model import (
    AGGREGATES_V1,
    REALIZED_V1,
    TARGETS_V1,
    UNIVERSE_V1,
    AggregatesConfig,
    RealizedConfig,
    TargetConfig,
    UniverseConfig,
)
from norn.realized import Returns, aggregate_returns, classify, maturity, session_inputs
from norn.universe import COMMON_STOCK, Coverage, coverage

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

MARKET = "market"

#: A member's contribution on a session (:attr:`Aggregates.weights`' ``status``).
RETURN, HALTED, SCREENED, MISSING = "return", "halted", "screened", "missing"

#: Why covered common stock with a bar on s − 1 is not a member on s, and why a member
#: left: :attr:`Aggregates.counts`' reasons, in a fixed order.
EXCLUSION_REASONS = (
    "share_class_role",  # not the class that carries the issuer's cap (§4.2)
    "currency",  # the bar is not traded in the member currency (§4.2)
    "no_market_cap",  # no point-in-time market cap, or not above zero (§4.2)
    "screened_close",  # the bar's return was screened: its close and cap are a bad print
    "carry_expired",  # a halted member carried for halt_carry_max_days, dropped
    "delisted",  # a member whose delisting is known left; its weight redistributed
)

#: The limitation the aggregates carry: ``share_class_role`` is panel_universe's
#: current value, not one in force on the session (methodology §11.4).
LIMITATION_SHARE_CLASS_CURRENT: dict[str, str] = {
    "code": "share_class_role_current",
    "text": (
        "Aggregate membership reads each security's share_class_role as panel_universe "
        "serves it today, not as of the session: a class that changed role is treated "
        "by its current one throughout."
    ),
}


def bucket_name(bucket: int) -> str:
    """The aggregate name of size bucket ``bucket`` (1 is the smallest)."""
    return f"size_{bucket}"


def aggregate_code(name: str) -> str:
    """fafnir's code of norn's aggregate ``name`` (``forecast.aggregate_def.code``):
    ``us_market``, ``us_size_1`` … ``us_size_5``."""
    return f"us_{name}"


def names(config: AggregatesConfig = AGGREGATES_V1) -> tuple[str, ...]:
    """Every aggregate built, in a fixed order: the market, then the size buckets."""
    return (MARKET, *(bucket_name(b) for b in range(1, config.size_buckets + 1)))


def refuse_sectors(config: AggregatesConfig) -> None:
    """Refuse a configuration that asks for sector aggregates (ADR 0004 decision 6)."""
    if config.sectors:
        raise ReadGated(
            "sector aggregates are gated on fafnir ADR 0028: its point-in-time SIC history "
            "must be loaded and reviewed, and the ADR that adds sectors must decide its "
            "carried_back intervals, before norn builds them (ADR 0004 decision 6; "
            "methodology §4.4). Today's classification is never used.",
            read="classification",
            gate="fafnir ADR 0028",
        )


@dataclass
class Aggregates:
    """The aggregates on every session from ``start`` to ``end``.

    ``returns``: one row per aggregate and session, with ``total_return`` (null when no
    member contributes), the member counts and caps. ``weights``: one row per
    aggregate, session and member, with the carried ``market_cap``, its ``weight``
    (null when excluded that session), its ``total_return`` (0 when halted) and
    ``status``. ``buckets``: one row per review and member. ``counts``: one row per
    session and :data:`EXCLUSION_REASONS` reason, zero included. ``delistings``: one
    row per member that left by delisting. ``rho`` is ln(1 + ``rf_return``) on each
    session (NaN where NULL). ``coverage``, when it was asked for, is who was covered
    on every session read, ETFs and funds included.
    """

    sessions: list[date]
    rho: FloatArray
    returns: pa.Table
    weights: pa.Table
    buckets: pa.Table
    counts: pa.Table
    delistings: pa.Table
    limitations: list[dict[str, str]]
    lineage: list[dict[str, Any]] = field(default_factory=list)
    coverage: Coverage | None = None

    def total_returns(self, name: str) -> FloatArray:
        """Aggregate ``name``'s simple total return on each session, NaN where none."""
        t = self.returns.filter(pc.equal(self.returns["aggregate"], name))
        if t.num_rows != len(self.sessions):
            raise KeyError(name)
        values = t["total_return"].to_pylist()
        return np.array([np.nan if v is None else v for v in values], dtype=np.float64)

    def series(self, name: str, config: RealizedConfig = REALIZED_V1) -> Returns:
        """Aggregate ``name``'s :class:`~norn.realized.Returns` on the sessions: what its
        realized estimates, EWMA, GARCH and HAR take (§4.3: no range)."""
        return aggregate_returns(self.total_returns(name), self.rho, config)

    def count(self, session: date, reason: str) -> int:
        t = self.counts
        mask = pc.and_(
            pc.equal(t["session"], pa.scalar(session, pa.date32())), pc.equal(t["reason"], reason)
        )
        rows = t.filter(mask)["count"].to_pylist()
        if len(rows) != 1:
            raise KeyError((session, reason))
        return int(rows[0])


def aggregates(
    source: Source,
    start: date,
    end: date,
    config: AggregatesConfig = AGGREGATES_V1,
    realized: RealizedConfig = REALIZED_V1,
    universe: UniverseConfig = UNIVERSE_V1,
    *,
    final_review: bool = False,
    batch_size: int = READ_BATCH_SIZE,
    keep_coverage: bool = False,
) -> Aggregates:
    """The market and the size buckets on every session from ``start`` to ``end``.

    Reads from far enough back to know every member a session can have: the latest
    month-end review before ``start`` and every halted member's last bar
    (``halt_carry_max_days`` before it), so that a run in chunks gives the same
    aggregates as one run. Every read's lineage block is kept.

    With ``final_review``, the review at the last session read is kept too when that
    session is a month-end, so that its buckets (those holding on the session after
    it, as known at its close) are in ``buckets``: V̄ at that month-end needs them
    (§6.10). The calendar is read ahead to the next session, which the published
    XNYS schedule knows; nothing else is read past ``end``. ``keep_coverage`` keeps the
    coverage read for the members in the result (§9.7's liquidity ranks it).
    """
    refuse_sectors(config)
    if end < start:
        raise InputError(f"aggregates: end date {end} precedes start date {start}")
    back = start - timedelta(days=config.halt_carry_max_days + 62)
    calendar = source.calendar(back, end + timedelta(days=_AHEAD_DAYS) if final_review else end)
    every = sorted(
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
    days = [d for d in every if d <= end]
    following: date | None = None
    if final_review:
        after = [d for d in every if d > end]
        if not after:
            raise InputError(
                f"aggregates: the calendar read has no session in the {_AHEAD_DAYS} days "
                f"after {end}, so whether {end} closes a month is not known"
            )
        following = after[0]
    cal = np.array(days, dtype="datetime64[D]")
    first = int(np.searchsorted(cal, np.datetime64(start)))
    if first >= len(days) or days[first] > end:
        raise InputError(f"aggregates: no XNYS session from {start} to {end}")
    if first == 0:
        raise InputError(f"aggregates: the calendar read has no session before {start}")
    review = _reviews(days)
    before = [r for r in review if r < first]
    if not before:
        raise InputError(f"aggregates: the calendar read has no month-end before {start}")
    lo_date = min(days[before[-1]], days[first - 1]) - timedelta(days=config.halt_carry_max_days)
    lo = int(np.searchsorted(cal, np.datetime64(lo_date)))
    cov = coverage(source, days[lo], end, universe, batch_size=batch_size)
    ids = sorted(
        {
            int(s)
            for s, kind in zip(
                cov.covered["security_id"].to_pylist(),
                cov.covered["instrument_type"].to_pylist(),
                strict=True,
            )
            if kind == COMMON_STOCK
        }
    )
    if not ids:
        raise InputError(f"aggregates: no common stock is covered from {days[lo]} to {end}")
    meta = source.universe(days[lo], end, ids)
    prices = source.prices(days[lo], end, ids)
    rates = source.rates(days[lo], end)
    result = compute_aggregates(
        sessions=days[lo:],
        coverage=cov,
        universe=meta.table,
        prices=prices.table,
        rates=rates.table,
        start=start,
        end=end,
        config=config,
        realized=realized,
        following=following,
    )
    result.lineage = [*cov.lineage, calendar.lineage, meta.lineage, prices.lineage, rates.lineage]
    if keep_coverage:
        result.coverage = cov
    return result


_AHEAD_DAYS = 14
"""How far past ``end`` the calendar is read for the session after it (an XNYS closure
never runs to a week)."""


def _reviews(sessions: Sequence[date]) -> list[int]:
    """The month-end sessions: each the last XNYS session of its calendar month (the
    last session read is one only if the next month has begun, which it cannot know)."""
    return [
        i
        for i in range(len(sessions) - 1)
        if (sessions[i].year, sessions[i].month) != (sessions[i + 1].year, sessions[i + 1].month)
    ]


@dataclass
class _Security:
    """One security's state on every session (internal)."""

    sid: int
    has_bar: BoolArray
    total_return: FloatArray
    cap: FloatArray  # point-in-time market cap on its bars, NaN where none
    eligible: BoolArray  # a member for the next session, from this bar's close
    reason: NDArray[np.object_]  # why a covered common-stock bar is not eligible
    returns: Returns
    last_bar: IntArray  # the last bar on or before each session, −1 if none
    known: np.datetime64 | None  # the date its delisting is known, if any
    delisted: date | None


def compute_aggregates(
    *,
    sessions: Sequence[date],
    coverage: Coverage,
    universe: pa.Table,
    prices: pa.Table,
    rates: pa.Table,
    start: date,
    end: date,
    config: AggregatesConfig = AGGREGATES_V1,
    realized: RealizedConfig = REALIZED_V1,
    following: date | None = None,
) -> Aggregates:
    """:func:`aggregates` on reads already made.

    ``sessions`` are the open XNYS sessions from the first read to ``end``, reaching
    back past the month-end before ``start`` and ``halt_carry_max_days`` before that;
    ``coverage``, ``prices`` and ``rates`` cover them. ``following``, the session after
    the last one, if given, makes that last session a review when it closes its month
    (``aggregates(final_review=True)``).
    """
    refuse_sectors(config)
    cal = np.array(sessions, dtype="datetime64[D]")
    size = len(sessions)
    position = {d: i for i, d in enumerate(sessions)}
    out = np.flatnonzero((cal >= np.datetime64(start)) & (cal <= np.datetime64(end)))
    if out.size == 0:
        raise InputError(f"aggregates: no session from {start} to {end}")
    reviews = [r for r in _reviews(sessions) if r + 1 <= int(out[-1])]
    if following is not None:
        if following <= sessions[-1]:
            raise InputError(f"aggregates: the session after {sessions[-1]} is {following}")
        last = len(sessions) - 1
        if last == int(out[-1]) and (following.year, following.month) != (
            sessions[-1].year,
            sessions[-1].month,
        ):
            reviews.append(last)
    if not reviews or reviews[0] >= int(out[0]):
        raise InputError(f"aggregates: the sessions read hold no month-end review before {start}")

    rho = np.full(size, np.nan)
    for d, rf in zip(rates["date"].to_pylist(), rates["rf_return"].to_pylist(), strict=True):
        i = position.get(d)
        if i is not None and rf is not None:
            rho[i] = math.log1p(rf)

    covered = coverage.covered
    common: dict[int, BoolArray] = {}
    for s, d, kind in zip(
        covered["security_id"].to_pylist(),
        covered["origin"].to_pylist(),
        covered["instrument_type"].to_pylist(),
        strict=True,
    ):
        i = position.get(d)
        if kind == COMMON_STOCK and i is not None:
            common.setdefault(int(s), np.zeros(size, dtype=bool))[i] = True
    meta = {int(r["security_id"]): r for r in universe.to_pylist()}
    rows = _PriceRows(prices, cal)

    # One security's rows become Python objects only while its state is built: the
    # whole read's would be held at once (A4-17, norn#61).
    states: list[_Security] = []
    for sid in sorted(common):
        if sid not in meta:
            raise InputError(f"aggregates: security {sid} has no panel_universe row")
        if sid not in rows.spans:
            raise InputError(f"aggregates: covered security {sid} has no prices")
        states.append(
            _security_state(
                sid, size, cal, rows.of(sid), common[sid], meta[sid], position, config, realized
            )
        )
    del rows, meta, common

    after = None if following is None else np.datetime64(following, "D")
    return _assemble(states, cal, rho, out, reviews, coverage, config, after)


class _PriceRows:
    """The prices read grouped by security, each security's rows in the order read, with
    each row's session position (internal). Every row is checked on construction: a bar
    on a day that is not a session read, or two bars on one session, is refused."""

    _COLUMNS = (
        "trade_date",
        "total_return",
        "sessions_spanned",
        "close_adj",
        "currency",
        "market_cap",
        "mcap_known_from",
    )

    def __init__(self, prices: pa.Table, cal: NDArray[np.datetime64]) -> None:
        sid = prices["security_id"].to_numpy()
        order = np.argsort(sid, kind="stable")
        self.table = prices.take(pa.array(order)).select(list(self._COLUMNS))
        sid = sid[order]
        days = np.asarray(
            self.table["trade_date"].to_numpy(zero_copy_only=False), dtype="datetime64[D]"
        )
        at = np.searchsorted(cal, days)
        inside = at < cal.size
        on_session = np.zeros(days.size, dtype=bool)
        on_session[inside] = cal[at[inside]] == days[inside]
        self.idx = at.astype(np.int64)
        self.spans: dict[int, tuple[int, int]] = {}
        bounds = np.flatnonzero(np.diff(sid)) + 1
        for a, b in zip([0, *bounds.tolist()], [*bounds.tolist(), sid.size], strict=True):
            if a == b:
                continue
            who = int(sid[a])
            bad = np.flatnonzero(~on_session[a:b])
            if bad.size:
                d = self.table["trade_date"][a + int(bad[0])].as_py()
                raise InputError(
                    f"aggregates: security {who} has a bar on {d}, which is not "
                    "an XNYS session read"
                )
            if np.unique(self.idx[a:b]).size != b - a:
                raise InputError(f"aggregates: security {who} has two bars on a session")
            self.spans[who] = (a, b)

    def of(self, sid: int) -> dict[str, NDArray[Any]]:
        """``sid``'s rows: ``idx`` and each column as an object array."""
        a, b = self.spans[sid]
        part = self.table.slice(a, b - a)
        return {
            "idx": self.idx[a:b],
            **{c: np.array(part[c].to_pylist(), dtype=object) for c in self._COLUMNS},
        }


def _floats(values: NDArray[Any]) -> FloatArray:
    return np.array([np.nan if v is None else v for v in values.tolist()], dtype=np.float64)


def _security_state(
    sid: int,
    size: int,
    cal: NDArray[np.datetime64],
    rows: dict[str, NDArray[Any]],
    common: BoolArray,
    meta: dict[str, Any],
    position: dict[date, int],
    config: AggregatesConfig,
    realized: RealizedConfig,
) -> _Security:
    idx = rows["idx"]
    first = meta["first_trade_date"]
    price_rows = {
        "idx": idx,
        "total_return": rows["total_return"],
        "sessions_spanned": rows["sessions_spanned"],
        "close_adj": rows["close_adj"],
    }
    inputs = session_inputs(sid, size, price_rows, None, position.get(first, -1))
    ret = classify(inputs, np.zeros(size), realized)  # total returns only: ρ is not used

    cap = np.full(size, np.nan)
    caps = _floats(rows["market_cap"])
    for k, (d, known_from) in enumerate(
        zip(rows["trade_date"].tolist(), rows["mcap_known_from"].tolist(), strict=True)
    ):
        if known_from is not None and known_from > d:
            raise InputError(
                f"security {sid}: the market cap served on {d} was known only from "
                f"{known_from}: a point-in-time read never serves it early (§3.5)",
                security_id=sid,
            )
        if known_from is not None:
            cap[idx[k]] = caps[k]
    currency = np.full(size, None, dtype=object)
    currency[idx] = rows["currency"]

    bar = inputs.has_bar & common
    reason = np.full(size, None, dtype=object)
    if meta["share_class_role"] != config.member_share_class_role:
        reason[bar] = "share_class_role"
    else:
        wrong = bar & (currency != config.member_currency)
        reason[wrong] = "currency"
        no_cap = bar & (reason == None) & ~(cap > 0)  # noqa: E711
        reason[no_cap] = "no_market_cap"
        # The print's close is bad; its reversal's close is good, so only the print's is.
        printed = ret.screened & ~ret.reversal
        reason[bar & (reason == None) & printed] = "screened_close"  # noqa: E711
    eligible = bar & (reason == None)  # noqa: E711

    positions = np.where(inputs.has_bar, np.arange(size), -1)
    last_bar = np.maximum.accumulate(positions)
    known_date = meta["delist_event_date"] or meta["delisted_date"]
    known = np.datetime64(known_date, "D") if known_date is not None else None
    return _Security(
        sid=sid,
        has_bar=inputs.has_bar,
        total_return=inputs.total_return,
        cap=cap,
        eligible=eligible,
        reason=reason,
        returns=ret,
        last_bar=last_bar,
        known=known,
        delisted=meta["delisted_date"],
    )


def _membership(
    st: _Security, cal: NDArray[np.datetime64], config: AggregatesConfig
) -> tuple[BoolArray, IntArray, BoolArray, BoolArray]:
    """For each session s: whether the security is a member (from the close of s − 1),
    the bar its weight is carried from, and whether it left on s by an expired carry or
    by a delisting known by s."""
    size = cal.size
    prev = np.full(size, -1, dtype=np.int64)
    prev[1:] = st.last_bar[:-1]
    has_prev = prev >= 0
    candidate = np.zeros(size, dtype=bool)
    candidate[has_prev] = st.eligible[prev[has_prev]]
    elapsed = np.full(size, 0, dtype=np.int64)
    elapsed[has_prev] = (cal[has_prev] - cal[prev[has_prev]]).astype(np.int64)
    within = elapsed <= config.halt_carry_max_days
    gone = np.zeros(size, dtype=bool)
    if st.known is not None:
        gone = ~st.has_bar & (cal >= st.known)
    member = candidate & within & ~gone
    # A departure is counted once: on the first session after the last bar it applies to.
    left = candidate & ~member
    expired = np.zeros(size, dtype=bool)
    delisted = np.zeros(size, dtype=bool)
    for kind, mask in (
        (expired, candidate & ~within & ~gone),
        (delisted, candidate & within & gone),
    ):
        hits = np.flatnonzero(left & mask)
        seen: set[int] = set()
        for i in hits.tolist():
            if int(prev[i]) not in seen:
                seen.add(int(prev[i]))
                kind[i] = True
    return member, prev, expired, delisted


def _review_members(
    st: _Security,
    cal: NDArray[np.datetime64],
    reviews: Sequence[int],
    config: AggregatesConfig,
    following: np.datetime64 | None = None,
) -> tuple[BoolArray, FloatArray]:
    """At each review t_m: whether the security is a member for t_m + 1 as known at the
    close of t_m, and its cap then. Only the date of t_m + 1 is read past t_m (the
    published calendar); ``following`` is it when t_m is the last session read."""
    ok = np.zeros(len(reviews), dtype=bool)
    caps = np.full(len(reviews), np.nan)
    for k, r in enumerate(reviews):
        last = int(st.last_bar[r])
        if last < 0 or not st.eligible[last]:
            continue
        nxt = cal[r + 1] if r + 1 < cal.size else following
        if nxt is None:
            raise InputError(f"aggregates: the session after the review at {cal[r]} is unknown")
        if int((nxt - cal[last]).astype(np.int64)) > config.halt_carry_max_days:
            continue
        if last < r and st.known is not None and cal[r] >= st.known:
            continue
        ok[k] = True
        caps[k] = st.cap[last]
    return ok, caps


def assign_buckets(security_ids: Sequence[int], caps: Sequence[float], buckets: int) -> list[int]:
    """Count-quantile buckets (§4.3): ranked by cap, ties by ``security_id``, rank k of N
    in bucket ⌊buckets · k / N⌋ + 1 (bucket 1 the smallest)."""
    order = sorted(range(len(security_ids)), key=lambda i: (caps[i], security_ids[i]))
    n = len(order)
    out = [0] * n
    for k, i in enumerate(order):
        out[i] = buckets * k // n + 1
    return out


def _assemble(
    states: list[_Security],
    cal: NDArray[np.datetime64],
    rho: FloatArray,
    out: IntArray,
    reviews: list[int],
    coverage: Coverage,
    config: AggregatesConfig,
    following: np.datetime64 | None = None,
) -> Aggregates:
    size = cal.size
    lo, hi = int(out[0]), int(out[-1])
    review_of = np.full(size, -1, dtype=np.int64)  # the review whose buckets hold on s
    for k, r in enumerate(reviews):
        review_of[r + 1 :] = k

    # Buckets at each review.
    review_ids: list[list[int]] = [[] for _ in reviews]
    review_caps: list[list[float]] = [[] for _ in reviews]
    for st in states:
        ok, caps = _review_members(st, cal, reviews, config, following)
        for k in np.flatnonzero(ok).tolist():
            review_ids[k].append(st.sid)
            review_caps[k].append(float(caps[k]))
    bucket_of: list[dict[int, int]] = []
    bucket_rows: dict[str, list[Any]] = {
        "review_date": [],
        "security_id": [],
        "bucket": [],
        "market_cap": [],
    }
    for k, r in enumerate(reviews):
        assigned = assign_buckets(review_ids[k], review_caps[k], config.size_buckets)
        bucket_of.append(dict(zip(review_ids[k], assigned, strict=True)))
        if r > hi or (k + 1 < len(reviews) and reviews[k + 1] < lo):
            continue  # buckets that hold on no output session (or, at hi, the next one)
        for who, b, c in sorted(zip(review_ids[k], assigned, review_caps[k], strict=True)):
            bucket_rows["review_date"].append(cal[r])
            bucket_rows["security_id"].append(who)
            bucket_rows["bucket"].append(b)
            bucket_rows["market_cap"].append(c)

    # Member rows over the output sessions.
    member_rows: dict[str, list[Any]] = {
        k: [] for k in ("session", "security_id", "market_cap", "total_return", "status", "bucket")
    }
    counts = {reason: np.zeros(size, dtype=np.int64) for reason in EXCLUSION_REASONS}
    delisting_rows: dict[str, list[Any]] = {
        k: []
        for k in (
            "security_id",
            "last_bar",
            "dropped_on",
            "delisting_known",
            "delisted_date",
            "market_cap",
            "bucket",
        )
    }
    for st in states:
        member, prev, expired, delisted = _membership(st, cal, config)
        has_prev = prev >= 0
        for reason in EXCLUSION_REASONS[:4]:
            hit = np.zeros(size, dtype=bool)
            hit[has_prev] = st.reason[prev[has_prev]] == reason
            hit &= has_prev & (prev == np.arange(size) - 1)  # a bar on s − 1
            counts[reason] += hit
        counts["carry_expired"] += expired
        counts["delisted"] += delisted
        for i in np.flatnonzero(delisted).tolist():
            if not lo <= i <= hi:
                continue
            k = int(review_of[i])
            delisting_rows["security_id"].append(st.sid)
            delisting_rows["last_bar"].append(cal[prev[i]])
            delisting_rows["dropped_on"].append(cal[i])
            delisting_rows["delisting_known"].append(st.known)
            delisting_rows["delisted_date"].append(st.delisted)
            delisting_rows["market_cap"].append(float(st.cap[prev[i]]))
            delisting_rows["bucket"].append(bucket_of[k].get(st.sid) if k >= 0 else None)
        for i in np.flatnonzero(member[lo : hi + 1]).tolist():
            s = lo + i
            if st.has_bar[s]:
                if st.returns.has_return[s]:
                    code, contribution = RETURN, float(st.total_return[s])
                elif st.returns.screened[s]:
                    code, contribution = SCREENED, math.nan
                elif st.returns.missing[s]:
                    code, contribution = MISSING, math.nan
                else:
                    raise InputError(f"security {st.sid}: an unclassified return on {cal[s]}")
            else:
                code, contribution = HALTED, 0.0
            k = int(review_of[s])
            member_rows["session"].append(s)
            member_rows["security_id"].append(st.sid)
            member_rows["market_cap"].append(float(st.cap[prev[s]]))
            member_rows["total_return"].append(contribution)
            member_rows["status"].append(code)
            member_rows["bucket"].append(bucket_of[k].get(st.sid, 0) if k >= 0 else 0)

    session = np.array(member_rows["session"], dtype=np.int64)
    sid = np.array(member_rows["security_id"], dtype=np.int64)
    order = np.lexsort((sid, session))
    session, sid = session[order], sid[order]
    mcap = np.array(member_rows["market_cap"], dtype=np.float64)[order]
    total = np.array(member_rows["total_return"], dtype=np.float64)[order]
    status = np.array(member_rows["status"], dtype=object)[order]
    bucket = np.array(member_rows["bucket"], dtype=np.int64)[order]

    agg_names = names(config)
    return_rows: dict[str, list[Any]] = {
        k: []
        for k in (
            "aggregate",
            "session",
            "total_return",
            "members",
            "contributing",
            "halted",
            "screened",
            "missing",
            "member_cap",
            "contributing_cap",
        )
    }
    weight_parts: list[dict[str, Any]] = []
    for a, name in enumerate(agg_names):
        in_agg = np.ones(session.size, dtype=bool) if a == 0 else bucket == a
        s_a, sid_a, cap_a = session[in_agg], sid[in_agg], mcap[in_agg]
        tot_a, st_a = total[in_agg], status[in_agg]
        weight = np.full(s_a.size, np.nan)
        starts = np.searchsorted(s_a, np.arange(lo, hi + 1))
        stops = np.searchsorted(s_a, np.arange(lo, hi + 1), side="right")
        for j, s in enumerate(range(lo, hi + 1)):
            part = slice(int(starts[j]), int(stops[j]))
            contrib = np.isin(st_a[part], (RETURN, HALTED))
            caps = cap_a[part]
            denominator = float(np.sum(caps[contrib]))
            value: float | None = None
            if contrib.any():
                w = np.where(contrib, caps / denominator, np.nan)
                weight[part] = w
                value = float(np.sum(w[contrib] * tot_a[part][contrib]))
            return_rows["aggregate"].append(name)
            return_rows["session"].append(cal[s])
            return_rows["total_return"].append(value)
            return_rows["members"].append(int(caps.size))
            return_rows["contributing"].append(int(contrib.sum()))
            return_rows["halted"].append(int(np.sum(st_a[part] == HALTED)))
            return_rows["screened"].append(int(np.sum(st_a[part] == SCREENED)))
            return_rows["missing"].append(int(np.sum(st_a[part] == MISSING)))
            return_rows["member_cap"].append(float(np.sum(caps)))
            return_rows["contributing_cap"].append(denominator if contrib.any() else 0.0)
        weight_parts.append(
            {
                "aggregate": [name] * s_a.size,
                "session": cal[s_a],
                "security_id": sid_a,
                "market_cap": cap_a,
                "weight": weight,
                "total_return": tot_a,
                "status": st_a.tolist(),
            }
        )

    sessions_out = [d.item() for d in cal[lo : hi + 1]]
    limitations = list(coverage.limitations)
    if states:
        limitations.append(dict(LIMITATION_SHARE_CLASS_CURRENT))
    return Aggregates(
        sessions=sessions_out,
        rho=rho[lo : hi + 1].copy(),
        returns=pa.table(
            {
                "aggregate": pa.array(return_rows["aggregate"], pa.string()),
                "session": pa.array(np.array(return_rows["session"], "datetime64[D]"), pa.date32()),
                "total_return": pa.array(return_rows["total_return"], pa.float64()),
                **{
                    k: pa.array(return_rows[k], pa.int32())
                    for k in ("members", "contributing", "halted", "screened", "missing")
                },
                "member_cap": pa.array(return_rows["member_cap"], pa.float64()),
                "contributing_cap": pa.array(return_rows["contributing_cap"], pa.float64()),
            }
        ),
        weights=_weights_table(weight_parts),
        buckets=pa.table(
            {
                "review_date": pa.array(
                    np.array(bucket_rows["review_date"], "datetime64[D]"), pa.date32()
                ),
                "security_id": pa.array(bucket_rows["security_id"], pa.int64()),
                "bucket": pa.array(bucket_rows["bucket"], pa.int32()),
                "market_cap": pa.array(bucket_rows["market_cap"], pa.float64()),
            }
        ),
        counts=pa.Table.from_pylist(
            [
                {"session": cal[s].item(), "reason": reason, "count": int(counts[reason][s])}
                for s in range(lo, hi + 1)
                for reason in EXCLUSION_REASONS
            ],
            schema=pa.schema(
                [("session", pa.date32()), ("reason", pa.string()), ("count", pa.int64())]
            ),
        ),
        delistings=_delistings_table(delisting_rows),
        limitations=limitations,
    )


def _weights_table(parts: list[dict[str, Any]]) -> pa.Table:
    def cat(key: str) -> list[Any]:
        out: list[Any] = []
        for p in parts:
            out.extend(list(p[key]))
        return out

    weight = np.array(cat("weight"), dtype=np.float64)
    total = np.array(cat("total_return"), dtype=np.float64)
    return pa.table(
        {
            "aggregate": pa.array(cat("aggregate"), pa.string()),
            "session": pa.array(np.array(cat("session"), "datetime64[D]"), pa.date32()),
            "security_id": pa.array(cat("security_id"), pa.int64()),
            "market_cap": pa.array(cat("market_cap"), pa.float64()),
            "weight": pa.array(weight, pa.float64(), mask=np.isnan(weight)),
            "total_return": pa.array(total, pa.float64(), mask=np.isnan(total)),
            "status": pa.array(cat("status"), pa.string()),
        }
    )


def _delistings_table(rows: dict[str, list[Any]]) -> pa.Table:
    order = sorted(
        range(len(rows["security_id"])),
        key=lambda i: (rows["dropped_on"][i], rows["security_id"][i]),
    )

    def col(key: str) -> list[Any]:
        return [rows[key][i] for i in order]

    def day(values: list[Any]) -> pa.Array:
        return pa.array(
            [None if v is None else np.datetime64(v, "D").item() for v in values], pa.date32()
        )

    return pa.table(
        {
            "security_id": pa.array(col("security_id"), pa.int64()),
            "last_bar": day(col("last_bar")),
            "dropped_on": day(col("dropped_on")),
            "delisting_known": day(col("delisting_known")),
            "delisted_date": day(col("delisted_date")),
            "market_cap": pa.array(col("market_cap"), pa.float64()),
            "bucket": pa.array(col("bucket"), pa.int32()),
        }
    )


def pending_delistings(delistings: pa.Table, delisting_returns: pa.Table) -> pa.Table:
    """Each member delisting with fu's imputed return, where the read holds one, and
    ``pending`` where it does not: the pending input of a target aggregate (ADR 0003
    decision 11, ADR 0004 decision 7; methodology §4.3).

    ``delisting_returns`` is the ``delisting_returns`` read (``duk factor specific``)
    as a scoring run makes it, at its as-of: a delisting is pending until fu's
    ``return_imputed`` row dated after its last bar is loaded. Such a read is a target
    input only, never a forecast's (§3.1).
    """
    imputed: dict[int, tuple[date, float]] = {}
    for r in sorted(delisting_returns.to_pylist(), key=lambda r: (r["security_id"], r["date"])):
        if r["return_imputed"] and r["total_return"] is not None:
            imputed.setdefault(int(r["security_id"]), (r["date"], float(r["total_return"])))
    dates: list[date | None] = []
    values: list[float | None] = []
    for sid, last in zip(
        delistings["security_id"].to_pylist(), delistings["last_bar"].to_pylist(), strict=True
    ):
        hit = imputed.get(int(sid))
        if hit is not None and hit[0] > last:
            dates.append(hit[0])
            values.append(hit[1])
        else:
            dates.append(None)
            values.append(None)
    return (
        delistings.append_column("imputed_date", pa.array(dates, pa.date32()))
        .append_column("imputed_return", pa.array(values, pa.float64()))
        .append_column("pending", pa.array([v is None for v in values], pa.bool_()))
    )


def _applies(name: str, bucket: int | None) -> bool:
    """Whether a member delisting from bucket ``bucket`` is in aggregate ``name``."""
    return name == MARKET or (bucket is not None and name == bucket_name(int(bucket)))


def target_aggregate(aggs: Aggregates, delistings: pa.Table) -> dict[str, FloatArray]:
    """Each aggregate's **target** simple total return on every session: the input
    aggregate with fu's imputed delisting returns (methodology §4.3, §9.1; ADR 0003
    decision 11).

    ``delistings`` is :func:`pending_delistings`' table. A member's imputed return R
    enters on fu's landing session D with the member's carried weight:

    - still carried on D (a halted member whose delisting is not yet known): its zero
      return is replaced, R_A ← R_A + w R;
    - already left (its weight redistributed on ``dropped_on`` ≤ D): it rejoins on D
      alone at its carried cap MC, R_A ← (S R_A + MC R)/(S + MC), S the contributing cap.

    Several on one session combine in one sum. A pending delisting changes nothing here:
    :func:`aggregate_targets` makes the windows it falls in pending. A landing session
    outside the aggregates' sessions changes nothing either (no window here holds it).
    """
    position = {d: k for k, d in enumerate(aggs.sessions)}
    out = {name: aggs.total_returns(name).copy() for name in _names_of(aggs)}
    caps = {
        name: np.array(
            aggs.returns.filter(pc.equal(aggs.returns["aggregate"], name))[
                "contributing_cap"
            ].to_pylist(),
            dtype=np.float64,
        )
        for name in out
    }
    landed = [r for r in delistings.to_pylist() if not r["pending"]]
    if not landed:
        return out
    wanted = pa.array(sorted({int(r["security_id"]) for r in landed}), pa.int64())
    w = aggs.weights.filter(pc.is_in(aggs.weights["security_id"], value_set=wanted))
    carried: dict[tuple[str, date, int], float] = {}
    for a, d, sid, weight in zip(
        w["aggregate"].to_pylist(),
        w["session"].to_pylist(),
        w["security_id"].to_pylist(),
        w["weight"].to_pylist(),
        strict=True,
    ):
        if weight is not None and not math.isnan(weight):
            carried[(a, d, int(sid))] = float(weight)
    add_w: dict[tuple[str, int], float] = {}  # Σ w R of carried members, per session
    add_cap: dict[tuple[str, int], tuple[float, float]] = {}  # (Σ MC, Σ MC R) of the left
    for r in sorted(landed, key=lambda r: (r["imputed_date"], r["security_id"])):
        k = position.get(r["imputed_date"])
        if k is None:
            continue
        value = float(r["imputed_return"])
        for name in out:
            if not _applies(name, r["bucket"]):
                continue
            weight = carried.get((name, r["imputed_date"], int(r["security_id"])))
            if weight is not None:
                add_w[(name, k)] = add_w.get((name, k), 0.0) + weight * value
            else:
                mc, mcr = add_cap.get((name, k), (0.0, 0.0))
                cap = float(r["market_cap"])
                add_cap[(name, k)] = (mc + cap, mcr + cap * value)
    for (name, k), extra in add_w.items():
        out[name][k] += extra
    for (name, k), (mc, mcr) in add_cap.items():
        base, s = out[name][k], caps[name][k]
        out[name][k] = mcr / mc if math.isnan(base) or s == 0.0 else (s * base + mcr) / (s + mc)
    return out


def _names_of(aggs: Aggregates) -> list[str]:
    seen: dict[str, None] = {}
    for name in aggs.returns["aggregate"].to_pylist():
        seen.setdefault(name, None)
    return list(seen)


@dataclass
class AggregateTargets:
    """Realized targets of aggregates for (aggregate, origin, horizon) requests
    (methodology §9.1).

    ``table``: one row per request that is scored or pending, in the
    ``aggregate_target`` columns (``level`` ``aggregate``, ``entity_code`` fafnir's
    code), then ``aggregate``, ``realized_excess_log_return`` and ``n_covered``, which a
    score run uses and the artifact does not store. A scored row has both values; a
    pending one neither. ``refusals``: one row per request and measure refused, with
    its ``matured_on``; a
    refused request writes no row. ``covered``: per (aggregate, origin, horizon), the
    window's covered sessions.
    """

    table: pa.Table
    refusals: pa.Table
    covered: dict[tuple[str, date, int], BoolArray]
    lineage: list[dict[str, Any]] = field(default_factory=list)

    ARTIFACT_COLUMNS = (
        "level",
        "entity_code",
        "origin_date",
        "horizon_sessions",
        "matured_on",
        "realized_log_return",
        "realized_variance",
        "pending",
        "pending_reason",
        "n_members",
        "n_members_pending",
    )

    def artifact(self) -> pa.Table:
        """The ``aggregate_target`` rows, as the artifact stores them (without run_id)."""
        return self.table.select(list(self.ARTIFACT_COLUMNS))


@dataclass(frozen=True)
class Members:
    """The members that contributed to each aggregate, by name: arrays of security ids
    and the first and last session, by position, of a run of sessions they did on."""

    runs: Mapping[str, tuple[IntArray, IntArray, IntArray]]

    @staticmethod
    def of(aggs: Aggregates, offset: int = 0) -> Members:
        """Those of ``aggs``, its sessions counted from ``offset``."""
        w = aggs.weights
        weight = w["weight"].to_numpy(zero_copy_only=False).astype(np.float64)
        w = w.filter(pa.array(~np.isnan(weight)))
        name = np.array(w["aggregate"].to_pylist(), dtype=object)
        sid = w["security_id"].to_numpy().astype(np.int64)
        days = np.array(aggs.sessions, dtype="datetime64[D]")
        at = np.searchsorted(days, w["session"].to_numpy(zero_copy_only=False))
        out = {}
        for a in _names_of(aggs):
            mine = np.flatnonzero(name == a)
            mine = mine[np.lexsort((at[mine], sid[mine]))]
            s, k = sid[mine], at[mine].astype(np.int64)
            new = np.ones(s.size, dtype=bool)
            new[1:] = (np.diff(s) != 0) | (np.diff(k) != 1)
            starts = np.flatnonzero(new)
            ends = np.append(starts[1:], s.size) - 1 if starts.size else starts
            out[a] = (s[starts], k[starts] + offset, k[ends] + offset)
        return Members(out)

    @staticmethod
    def joined(parts: Sequence[Members]) -> Members:
        return Members(
            {
                a: (
                    np.concatenate([p.runs[a][0] for p in parts]),
                    np.concatenate([p.runs[a][1] for p in parts]),
                    np.concatenate([p.runs[a][2] for p in parts]),
                )
                for a in parts[0].runs
            }
        )

    def count(self, name: str, first: int, last: int) -> int:
        """How many contributed on any session from ``first`` to ``last``."""
        sid, lo, hi = self.runs[name]
        return int(np.unique(sid[(lo <= last) & (hi >= first)]).size)


def target_history(
    source: Source,
    start: date,
    end: date,
    config: AggregatesConfig = AGGREGATES_V1,
    realized: RealizedConfig = REALIZED_V1,
    universe: UniverseConfig = UNIVERSE_V1,
    *,
    batch_size: int = READ_BATCH_SIZE,
) -> tuple[Aggregates, Members]:
    """The aggregates from ``start`` to ``end``, made a calendar year at a time so that a
    target of ten years fits the memory cap, and who contributed to each.

    The result holds what a target needs (:func:`target_aggregate`,
    :func:`aggregate_targets`) and no more: every session's return and contributing cap,
    the delistings, and of ``weights`` only the halted members', the ones a delisting
    return can still find carried. ``buckets``, ``counts`` and ``limitations`` are the
    last year's. Membership takes who is covered, never how long a history they have, so
    the coverage is read without its history window (:mod:`norn.slices`)."""
    parts: list[Aggregates] = []
    members: list[Members] = []
    n = 0
    for year in range(start.year, end.year + 1):
        first, last = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        made = aggregates(
            source,
            first,
            last,
            config,
            realized,
            replace(universe, history_window=1),
            batch_size=batch_size,
        )
        members.append(Members.of(made, n))
        n += len(made.sessions)
        made.weights = made.weights.filter(pc.equal(made.weights["status"], HALTED))
        parts.append(made)
    returns = pa.concat_tables([p.returns for p in parts])
    names_ = _names_of(parts[0])
    whole = Aggregates(
        sessions=[d for p in parts for d in p.sessions],
        rho=np.concatenate([p.rho for p in parts]),
        returns=pa.concat_tables(
            [returns.filter(pc.equal(returns["aggregate"], a)) for a in names_]
        ),
        weights=pa.concat_tables([p.weights for p in parts]),
        buckets=parts[-1].buckets,
        counts=parts[-1].counts,
        delistings=pa.concat_tables([p.delistings for p in parts]),
        limitations=parts[-1].limitations,
        lineage=[b for p in parts for b in p.lineage],
    )
    return whole, Members.joined(members)


def with_delisting_returns(aggs: Aggregates, delisting_returns: pa.Table) -> Aggregates:
    """``aggs`` with each session's return the target aggregate's (:func:`target_aggregate`)."""
    series = target_aggregate(aggs, pending_delistings(aggs.delistings, delisting_returns))
    values = np.concatenate([series[a] for a in _names_of(aggs)])
    i = aggs.returns.schema.get_field_index("total_return")
    column = pa.array(values, pa.float64(), mask=np.isnan(values))
    return replace(aggs, returns=aggs.returns.set_column(i, "total_return", column))


def aggregate_targets(
    aggs: Aggregates,
    delisting_returns: pa.Table,
    requests: Sequence[tuple[str, date, int]],
    as_of: date,
    config: TargetConfig = TARGETS_V1,
    members: Members | None = None,
) -> AggregateTargets:
    """The target aggregates' realized targets over t + 1 … t + h (methodology §4.3, §9.1;
    ADR 0003 decisions 10 and 11).

    ``aggs`` covers every window's sessions; ``delisting_returns`` is the scoring run's
    read of fu's imputed returns for the members that left. From the target aggregate's
    returns (:func:`target_aggregate`):

    - **Return**: ∑ ln(1 + R_A) over the window; a session with no contributing member
      refuses it (``no_members``). **Variance**: ∑ x², x = ln(1 + R_A) − ρ, over the
      sessions with a return and a ρ, those covered; under ⌈``target_min_coverage`` · h⌉
      covered refuses it (``gap_in_window``). A refused measure writes no row (fafnir's
      ``aggregate_target`` holds both values or neither), counted by measure.
    - **Pending** (``member_pending``): a member of the aggregate whose last bar is in
      [t, t + h), the window holding the session after it, is still waiting on fu's
      return; ``n_members_pending`` counts them. A member is common stock, which fu
      covers, so a member is never refused (ADR 0003 decision 11's refused member does
      not arise in Phase A). Once resolved, its return enters on fu's landing session,
      inside the window or not.
    - ``n_members``: the members that contributed on any session of the window, from
      ``members`` when ``aggs`` holds only its halted members' weights
      (:func:`target_history`).
    """
    joined = pending_delistings(aggs.delistings, delisting_returns)
    series = target_aggregate(aggs, joined)
    sessions = list(aggs.sessions)
    pend = [r for r in joined.to_pylist() if r["pending"]]
    contributed = Members.of(aggs) if members is None else members

    rows: dict[str, list[Any]] = {
        k: []
        for k in (
            *AggregateTargets.ARTIFACT_COLUMNS,
            "aggregate",
            "realized_excess_log_return",
            "n_covered",
        )
    }
    refusals: dict[str, list[Any]] = {
        k: []
        for k in (
            "level",
            "entity_code",
            "origin_date",
            "horizon_sessions",
            "matured_on",
            "measure",
            "reason",
        )
    }
    covered_out: dict[tuple[str, date, int], BoolArray] = {}
    if len(set(requests)) != len(requests):
        raise InputError("aggregate targets: an (aggregate, origin, horizon) is requested twice")
    for name, origin, h in sorted(requests):
        if name not in series:
            raise InputError(f"aggregate targets: no aggregate {name!r}")
        m = maturity(sessions, origin, h, as_of)
        i = m - h
        values = series[name][i + 1 : m + 1]
        rho = aggs.rho[i + 1 : m + 1]
        with np.errstate(invalid="ignore"):
            r = np.log1p(values)
        x = r - rho
        covered = ~np.isnan(x)
        reasons: list[tuple[str, TargetRefusal]] = []
        if np.any(np.isnan(values)):
            reasons.append(("return", TargetRefusal.NO_MEMBERS))
        if int(covered.sum()) < math.ceil(config.target_min_coverage * h - 1e-9):
            reasons.append(("variance", TargetRefusal.GAP_IN_WINDOW))
        if reasons:
            for measure, reason in reasons:
                refusals["level"].append("aggregate")
                refusals["entity_code"].append(aggregate_code(name))
                refusals["origin_date"].append(origin)
                refusals["horizon_sessions"].append(h)
                refusals["matured_on"].append(sessions[m])
                refusals["measure"].append(measure)
                refusals["reason"].append(str(reason))
            continue
        n_pending = sum(
            1
            for p in pend
            if _applies(name, p["bucket"]) and sessions[i] <= p["last_bar"] < sessions[m]
        )
        pending = n_pending > 0
        total = float(np.sum(r))
        rows["level"].append("aggregate")
        rows["entity_code"].append(aggregate_code(name))
        rows["origin_date"].append(origin)
        rows["horizon_sessions"].append(h)
        rows["matured_on"].append(sessions[m])
        rows["realized_log_return"].append(None if pending else total)
        rows["realized_variance"].append(None if pending else float(np.sum(x[covered] ** 2)))
        rows["pending"].append(pending)
        rows["pending_reason"].append(str(PendingReason.MEMBER_PENDING) if pending else None)
        rows["n_members"].append(contributed.count(name, i + 1, m))
        rows["n_members_pending"].append(n_pending)
        rows["aggregate"].append(name)
        rows["realized_excess_log_return"].append(None if pending else total - float(np.sum(rho)))
        rows["n_covered"].append(None if pending else int(covered.sum()))
        covered_out[(name, origin, h)] = covered
    types = {
        "origin_date": pa.date32(),
        "matured_on": pa.date32(),
        "horizon_sessions": pa.int32(),
        "realized_log_return": pa.float64(),
        "realized_variance": pa.float64(),
        "pending": pa.bool_(),
        "n_members": pa.int32(),
        "n_members_pending": pa.int32(),
        "realized_excess_log_return": pa.float64(),
        "n_covered": pa.int32(),
    }
    return AggregateTargets(
        table=pa.table({k: pa.array(v, types.get(k, pa.string())) for k, v in rows.items()}),
        refusals=pa.table({k: pa.array(v, types.get(k, pa.string())) for k, v in refusals.items()}),
        covered=covered_out,
    )
