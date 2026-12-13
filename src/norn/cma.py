"""Asset-class proxies, capital market assumptions and their bands, and the
reverse-optimization cross-check (ADR 0003, ADR 0004; methodology §8).

Built: the asset classes' proxy return series and which classes are present on each
origin (A5-2, norn#20). The CMAs and their bands (A5-3, norn#21) and the
reverse-optimization cross-check (A5-5, norn#23) are not: they raise
``NotImplementedError`` naming their milestone and issue.

**One series per class, from its stated proxy, never spliced** (ADR 0004 decisions
8-9). Each is a monthly log total return at each month-end m, made from what is known
at the close of m:

- **US equity:** the input market aggregate's month (§4.3, §7.1).
- **An ETF class:** its proxy's month, by the one rule of §7.1.
- **Cash:** ∑ ρ over the month, the log of ∏(1 + ``rf_return``) (§8.4).
- **A Treasury bucket** of key maturity M (§8.3): a par bond bought at month-end p, the
  month before, with coupon c = y_M as known at p, repriced at m at the yield y for
  maturity M − 1/12 as known at m. Its dirty price, accrued coupon included, is
  ∑_{j=0}^{2M−1} (c/2)·v^{2T−j} + v^{2T}, T = M − 1/12 years, v = 1/(1 + y/2): the
  2M coupons left, the next 5/6 of a period away (after Swinkels 2019). The month's
  return is ln of that price. Yields are linear in maturity between the DGS tenors
  present; outside them there is none.

**The curve as known at t** is, for each tenor, the observation of the latest date on
or before t whose vintage is on or before t (``duk yc --as-of``), so usually t − 1's:
FRED publishes a day late. A curve older than ``curve_max_age_days`` is none.

**A class is present on an origin** when its proxy can serve it there (ADR 0004
decision 9): US equity always; cash when a DTB3 rate is in force; a Treasury bucket when
the curve as known at t gives y_M and y_{M−1}; an ETF class from
``class_warmup_sessions`` sessions after its proxy's first bar until its delisting is
known. Every absent class is listed with its reason (:class:`~norn.errors.ClassAbsence`).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, NoReturn

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from norn._planned import planned
from norn.aggregates import MARKET, aggregates
from norn.data import Source
from norn.errors import ClassAbsence, InputError
from norn.model import (
    AGGREGATES_V1,
    ASSET_CLASSES_V1,
    REALIZED_V1,
    UNIVERSE_V1,
    AggregatesConfig,
    AssetClass,
    AssetClassesConfig,
    RealizedConfig,
    UniverseConfig,
)
from norn.realized import classify, per_security, session_inputs
from norn.returns import monthly_returns
from norn.walkforward import Calendar

FloatArray = NDArray[np.float64]
_MONTHS_PER_YEAR = 12
#: The calendar is read this far past ``end``, so that whether ``end`` closes its month
#: is known from the published XNYS schedule (as :mod:`norn.aggregates` reads it).
_AHEAD_DAYS = 14


# ---------------------------------------------------------------------------------------
# The Treasury curve as known at t, and a par bond's month (§8.3)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Curve:
    """The par curve as known at ``as_of``: each tenor's yield (decimal, bond-
    equivalent) at ``observed``, the latest observation date on or before ``as_of``."""

    as_of: date
    observed: date
    tenors: tuple[tuple[int, float], ...]  # (tenor in months, yield), increasing

    def yield_at(self, years: float) -> float | None:
        """y at maturity ``years``, linear in maturity between the tenors present; None
        outside them."""
        months = years * _MONTHS_PER_YEAR
        grid = [m for m, _ in self.tenors]
        if not grid or months < grid[0] or months > grid[-1]:
            return None
        k = bisect.bisect_left(grid, months)
        if grid[k] == months:
            return self.tenors[k][1]
        (m0, y0), (m1, y1) = self.tenors[k - 1], self.tenors[k]
        return y0 + (y1 - y0) * (months - m0) / (m1 - m0)


def curve_as_of(table: pa.Table, as_of: date, config: AssetClassesConfig) -> Curve | None:
    """The curve as known at ``as_of`` from a ``treasury_curve`` read made as of it
    (each observation at its latest vintage on or before ``as_of``): the latest
    observation date on or before ``as_of``, if it is at most ``curve_max_age_days``
    old. A row with a later vintage is refused (exit 3): the read was not as of t."""
    rows = [r for r in table.to_pylist() if r["date"] <= as_of and r["value"] is not None]
    late = [r for r in rows if r["vintage_date"] > as_of]
    if late:
        raise InputError(
            f"the curve read for {as_of} holds a vintage of {late[0]['vintage_date']}: "
            "it was not read as of the origin",
            as_of=as_of.isoformat(),
        )
    if not rows:
        return None
    observed = max(r["date"] for r in rows)
    if (as_of - observed).days > config.curve_max_age_days:
        return None
    tenors = sorted(
        (int(r["tenor_months"]), float(r["value"]) / 100.0) for r in rows if r["date"] == observed
    )
    if len({m for m, _ in tenors}) != len(tenors):
        raise InputError(f"the curve observed on {observed} has a tenor twice")
    return Curve(as_of, observed, tuple(tenors))


def par_bond_log_return(coupon: float, yield_now: float, maturity_years: int) -> float:
    """ln of the dirty price, one month later, of a par bond of ``maturity_years`` and
    semiannual coupon ``coupon``, repriced at ``yield_now`` for its remaining maturity
    M − 1/12 (§8.3). Both rates are decimal and bond-equivalent."""
    periods = 2.0 * maturity_years - 2.0 / _MONTHS_PER_YEAR  # 2T
    v = 1.0 / (1.0 + yield_now / 2.0)
    flows = [(coupon / 2.0) * v ** (periods - j) for j in range(2 * maturity_years)]
    price = math.fsum([*flows, v**periods])
    if not (math.isfinite(price) and price > 0.0):
        raise InputError(f"a par bond priced at {price!r}: yield {yield_now!r}, coupon {coupon!r}")
    return math.log(price)


# ---------------------------------------------------------------------------------------
# A class's monthly returns
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassReturns:
    """One class's monthly log total returns: ``r`` at each ``month_end`` (NaN where the
    month has none) and ``reason`` why not (None where it has one)."""

    code: str
    month_end: tuple[date, ...]
    r: FloatArray
    reason: tuple[str | None, ...]


def treasury_returns(
    code: str,
    maturity_years: int,
    month_ends: Sequence[date],
    curves: Mapping[date, Curve | None],
) -> ClassReturns:
    """A Treasury bucket's months at ``month_ends`` (consecutive month-ends, the first
    the month before the first return): each month's par bond bought at the previous
    month-end at that curve's y_M, repriced on the month's curve at y_{M − 1/12}."""
    out: list[float] = []
    reasons: list[str | None] = []
    for p, m in zip(month_ends, month_ends[1:], strict=False):
        before, now = curves.get(p), curves.get(m)
        coupon = None if before is None else before.yield_at(maturity_years)
        y = None if now is None else now.yield_at(maturity_years - 1 / _MONTHS_PER_YEAR)
        if coupon is None or y is None:
            out.append(math.nan)
            reasons.append(ClassAbsence.CURVE_MISSING.value)
        else:
            out.append(par_bond_log_return(coupon, y, maturity_years))
            reasons.append(None)
    return ClassReturns(
        code, tuple(month_ends[1:]), np.array(out, dtype=np.float64), tuple(reasons)
    )


# ---------------------------------------------------------------------------------------
# Which classes are present on an origin (ADR 0004 decision 9)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Listing:
    """An ETF proxy's first bar and the day its delisting is known (§4.3: its
    ``delist_event_date``, else its ``delisted_date``), each None when there is none."""

    first_bar: date | None
    delisting_known: date | None


@dataclass(frozen=True)
class ClassState:
    """A class on an origin: present, or absent with its reason."""

    origin: date
    code: str
    reason: ClassAbsence | None
    detail: str

    @property
    def present(self) -> bool:
        return self.reason is None


def class_state(
    asset_class: AssetClass,
    origin: date,
    calendar: Calendar,
    listing: Listing | None,
    curve: Curve | None,
    rate_pct: float | None,
    config: AssetClassesConfig = ASSET_CLASSES_V1,
) -> ClassState:
    """Whether ``asset_class`` is present on ``origin``, from what is known at its close."""
    code = asset_class.code

    def absent(reason: ClassAbsence, detail: str) -> ClassState:
        return ClassState(origin, code, reason, detail)

    if asset_class.proxy == "dtb3":
        if rate_pct is None or not math.isfinite(rate_pct):
            return absent(ClassAbsence.RATE_MISSING, f"no DTB3 rate is in force on {origin}")
    elif asset_class.proxy == "treasury_curve":
        m = asset_class.maturity_years
        assert m is not None
        if curve is None:
            why = f"no curve observed within {config.curve_max_age_days} days of {origin}"
            return absent(ClassAbsence.CURVE_MISSING, why)
        if curve.yield_at(m) is None or curve.yield_at(m - 1) is None:
            why = f"the curve observed on {curve.observed} gives no yield at {m} or {m - 1} years"
            return absent(ClassAbsence.CURVE_MISSING, why)
    elif asset_class.proxy == "etf":
        first = None if listing is None else listing.first_bar
        if first is None or first > origin:
            return absent(ClassAbsence.NOT_LISTED, f"{asset_class.ticker} has no bar by {origin}")
        known = None if listing is None else listing.delisting_known
        if known is not None and known <= origin:
            return absent(ClassAbsence.DELISTED, f"{asset_class.ticker} delisted, known {known}")
        since = calendar.index(origin) - calendar.index(first)
        if since < config.class_warmup_sessions:
            why = (
                f"{since} sessions since {asset_class.ticker}'s first bar on {first}, under "
                f"{config.class_warmup_sessions}"
            )
            return absent(ClassAbsence.WARM_UP, why)
    return ClassState(origin, code, None, "")


# ---------------------------------------------------------------------------------------
# Every class, read through the source
# ---------------------------------------------------------------------------------------


@dataclass
class AssetClassReturns:
    """Every class over the month-ends from ``start`` to ``end``. ``returns``: one row
    per class and month-end, ``log_return`` null where the month has none and
    ``reason`` why. ``presence``: one row per month-end origin and class, ``present``,
    and the ``reason`` and ``detail`` of an absent one."""

    returns: pa.Table
    presence: pa.Table
    lineage: list[dict[str, Any]] = field(default_factory=list)

    def series(self, code: str) -> ClassReturns:
        rows = [r for r in self.returns.to_pylist() if r["asset_class"] == code]
        if not rows:
            raise KeyError(code)
        return ClassReturns(
            code,
            tuple(r["month_end"] for r in rows),
            np.array([math.nan if r["log_return"] is None else r["log_return"] for r in rows]),
            tuple(r["reason"] for r in rows),
        )

    def absent(self, origin: date) -> list[tuple[str, str]]:
        """The classes absent on ``origin``, with their reasons, in class order."""
        return [
            (r["asset_class"], r["reason"])
            for r in self.presence.to_pylist()
            if r["origin"] == origin and not r["present"]
        ]


def _first_of_month_before(day: date, months: int) -> date:
    y, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    return date(y, m + 1, 1)


def asset_class_returns(
    source: Source,
    start: date,
    end: date,
    config: AssetClassesConfig = ASSET_CLASSES_V1,
    *,
    aggregates_config: AggregatesConfig = AGGREGATES_V1,
    realized: RealizedConfig = REALIZED_V1,
    universe: UniverseConfig = UNIVERSE_V1,
) -> AssetClassReturns:
    """Every class's monthly returns at the month-ends from ``start`` to ``end``, and
    which classes are present on each. The input market aggregate is computed from the
    first day of the month two months before ``start``'s, so that every month from
    ``start`` on has a month before it. The curve is read once a month-end, as of it;
    nothing is read past ``end`` except the published calendar.
    """
    if end < start:
        raise InputError(f"asset classes: end date {end} precedes start date {start}")
    lo = _first_of_month_before(start, 2)  # a complete month before the first one
    market = aggregates(source, lo, end, aggregates_config, realized, universe)
    ids = list(config.etf_ids())
    meta = source.universe(lo, end, ids) if ids else None
    firsts = [] if meta is None else [d for d in meta.table["first_trade_date"].to_pylist() if d]
    cal_read = source.calendar(min([lo, *firsts]), end + timedelta(days=_AHEAD_DAYS))
    every = [
        d
        for d, is_open in zip(
            cal_read.table["date"].to_pylist(), cal_read.table["is_open"].to_pylist(), strict=True
        )
        if is_open
    ]
    calendar = Calendar(tuple(every), max(cal_read.table["date"].to_pylist()))
    lo_i = bisect.bisect_left(calendar.sessions, lo)
    window = Calendar(calendar.sessions[lo_i:], calendar.known_through)
    days = window.sessions
    n = len(days)
    position = {d: i for i, d in enumerate(days)}
    last = bisect.bisect_right(days, end)  # sessions at or before end

    rates = source.rates(lo, end)
    rate_pct: dict[date, float | None] = {}
    rho = np.full(n, np.nan)
    for r in rates.table.to_pylist():
        i = position.get(r["date"])
        if i is None or r["date"] > end:
            continue
        rate_pct[r["date"]] = r["rate_pct"]
        if r["rf_return"] is not None:
            rho[i] = math.log1p(r["rf_return"])
    lineage = [cal_read.lineage, rates.lineage]

    # Every month-end the series and the presence need, and the curve as known at each.
    flags = window.month_end
    month_ends = [days[i] for i in range(last) if flags[i] == 1]
    curves: dict[date, Curve | None] = {}
    if config.treasury_key_maturities:
        for m in month_ends:
            read = source.treasury_curve(m - timedelta(days=config.curve_max_age_days), m, m)
            curves[m] = curve_as_of(read.table, m, config)
            lineage.append(read.lineage)

    # The market's and the ETFs' months, by the rule of §7.1; cash's from ρ.
    total = market.total_returns(MARKET)
    at = {d: i for i, d in enumerate(market.sessions)}
    missing = [d for d in days[:last] if d not in at]
    if missing:
        raise InputError(f"the market aggregate does not cover {missing[0]}")
    m_ret = market.series(MARKET, realized)
    market_r = np.full(n, np.nan)
    market_has = np.zeros(n, dtype=bool)
    m_screened = np.zeros(n, dtype=bool)
    for i, d in enumerate(days[:last]):
        market_r[i] = m_ret.r[at[d]]
        market_has[i] = not math.isnan(total[at[d]])
        m_screened[i] = bool(m_ret.screened[at[d]])
    no = np.zeros(n, dtype=bool)
    series: dict[str, tuple[tuple[date, ...], FloatArray, tuple[str | None, ...]]] = {}
    mk = monthly_returns(window, market_r, market_has, m_screened, rho)
    series["market"] = (mk.month_end, mk.r, mk.reason)
    cash = monthly_returns(window, rho, np.ones(n, dtype=bool), no, rho)
    series["cash"] = (cash.month_end, cash.r, cash.reason)

    listings: dict[int, Listing] = {}
    if ids:
        assert meta is not None
        for r in meta.table.to_pylist():
            known = r["delist_event_date"] or r["delisted_date"]
            listings[int(r["security_id"])] = Listing(r["first_trade_date"], known)
        prices = source.prices(lo, end, ids)
        lineage += [meta.lineage, prices.lineage]
        rows = per_security(
            prices.table.filter(pc.less_equal(prices.table["trade_date"], end)),
            ("total_return", "sessions_spanned", "close_adj"),
            position,
            "prices",
        )
        for sid in ids:
            first = listings[sid].first_bar if sid in listings else None
            first_index = position.get(first, -1) if first is not None else -1
            inputs = session_inputs(sid, n, rows.get(sid), None, first_index)
            ret = classify(inputs, rho, realized)
            mo = monthly_returns(window, ret.r, inputs.has_bar, ret.screened, rho)
            series[f"etf:{sid}"] = (mo.month_end, mo.r, mo.reason)

    in_range = [m for m in month_ends if m >= start]
    out_rows: list[dict[str, Any]] = []
    states: list[dict[str, Any]] = []
    for c in config.classes:
        if c.proxy == "treasury_curve":
            assert c.maturity_years is not None
            tr = treasury_returns(c.code, c.maturity_years, month_ends, curves)
            got = (tr.month_end, tr.r, tr.reason)
        elif c.proxy == "market_aggregate":
            got = series["market"]
        elif c.proxy == "dtb3":
            got = series["cash"]
        else:
            got = series[f"etf:{c.security_id}"]
        index = {d: k for k, d in enumerate(got[0])}
        for m in in_range:
            k = index[m]
            value = float(got[1][k])
            reason = got[2][k]
            out_rows.append(
                {
                    "asset_class": c.code,
                    "month_end": m,
                    "log_return": None if math.isnan(value) else value,
                    "reason": reason,
                }
            )
        for m in in_range:
            state = class_state(
                c,
                m,
                calendar,
                listings.get(c.security_id) if c.security_id is not None else None,
                curves.get(m),
                rate_pct.get(m),
                config,
            )
            states.append(
                {
                    "origin": m,
                    "asset_class": c.code,
                    "present": state.present,
                    "reason": None if state.reason is None else state.reason.value,
                    "detail": state.detail or None,
                }
            )
    returns = pa.Table.from_pylist(
        sorted(out_rows, key=lambda r: (r["month_end"], _order(config, r["asset_class"]))),
        schema=pa.schema(
            [
                ("asset_class", pa.string()),
                ("month_end", pa.date32()),
                ("log_return", pa.float64()),
                ("reason", pa.string()),
            ]
        ),
    )
    presence = pa.Table.from_pylist(
        sorted(states, key=lambda r: (r["origin"], _order(config, r["asset_class"]))),
        schema=pa.schema(
            [
                ("origin", pa.date32()),
                ("asset_class", pa.string()),
                ("present", pa.bool_()),
                ("reason", pa.string()),
                ("detail", pa.string()),
            ]
        ),
    )
    return AssetClassReturns(returns, presence, lineage)


def _order(config: AssetClassesConfig, code: str) -> int:
    return [c.code for c in config.classes].index(code)


# ---------------------------------------------------------------------------------------
# Not built yet
# ---------------------------------------------------------------------------------------


def capital_market_assumptions() -> NoReturn:
    """Planned: the CMAs (VM-A5, norn#21)."""
    planned("VM-A5", "The CMAs", 21)


def cma_bands() -> NoReturn:
    """Planned: the CMA bands (VM-A5, norn#21)."""
    planned("VM-A5", "The CMA bands", 21)


def reverse_optimization() -> NoReturn:
    """Planned: the reverse-optimization cross-check (VM-A5, norn#23)."""
    planned("VM-A5", "The reverse-optimization cross-check", 23)
