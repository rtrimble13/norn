"""Asset-class proxies, capital market assumptions and their bands, and the
reverse-optimization cross-check (ADR 0003, ADR 0004; methodology §8).

Built: the asset classes' proxy return series and which classes are present on each
origin (A5-2, norn#20); the CMAs' figures, US equity's blocks from the statements,
their geometric and arithmetic forms and their bands (A5-3, norn#21); long-horizon
volatility and the reverse-optimization cross-check (A5-5, norn#23).

**Long-horizon volatility** (§8.5, as the A5-5 note makes it exact) is s²_Y at each Y,
labelled a track record: for US equity, the aggregates and the ETF classes, 252·V_t(h)/h
from ``us_vol_v1@1``'s served GJR-skew-t state, capped and blended by §6.6 with V̄ over
an expanding window and no peer; for a Treasury bucket and cash, 12 × the sample
variance of the monthly log returns, expanding. **The cross-check** (§8.8) is
Π = δ_RO Σ̂_LW w_ref over the classes the covariance holds, the stated weights
renormalized, reported beside each CMA's A_Y − A_cash and never in its place.

**The CMAs** (§8.2-§8.6, as the A5-3 note makes them exact) are annualized log returns
μ_Y, a rate taken as ln(1 + rate) before it is summed (§2.7): a Treasury bucket's yield
plus roll-down, an approximation; cash's path to its long-run level; US equity's
Grinold-Kroner identity, full and ex-valuation. Their forms are G_Y and A_Y, and their
bands two kinds never merged: outcome bands, lognormal quantiles of the realized
annualized return; and equity's assumption band, over π ± b, g ± b and the valuation
term none or full.

**The ETF classes' CMAs** (§8.11): foreign equity from its fund's payout yield and a
stated growth per share; TIPS from the real curve; US core bonds from the Treasury curve
and a share of the corporate spread; municipal bonds from a stated ratio of the Treasury
curve; commodities from cash. A class the configuration names in none has no CMA.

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
import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from norn.aggregates import MARKET, Aggregates, aggregates
from norn.aggregates import names as agg_names
from norn.covariance import OriginCovariance, annualized
from norn.data import Source
from norn.errors import (
    ClassAbsence,
    CmaRefusal,
    FallbackReason,
    InputError,
    OutputInvariantError,
    ReverseOptimizationRefusal,
    TrailingRefusal,
    TtmExclusion,
)
from norn.model import (
    AGGREGATES_V1,
    ASSET_CLASSES_V1,
    CMA_V1,
    REALIZED_V1,
    UNIVERSE_V1,
    US_CMA_CONFIG_V1,
    AggregatesConfig,
    AssetClass,
    AssetClassesConfig,
    CashExcessCma,
    CmaConfig,
    CreditSpreadCma,
    GarchConfig,
    LongRunConfig,
    PayoutGrowthCma,
    RealizedConfig,
    RealYieldCma,
    UniverseConfig,
    UsCmaConfig,
    WalkForwardConfig,
    YieldRatioCma,
    resolve_model,
)
from norn.realized import Returns, classify, longest_zero_run, per_security, session_inputs
from norn.returns import monthly_returns
from norn.volatility.garch import horizon_variance, persistence_capped
from norn.volatility.longrun import OwnLongRun, own_long_run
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
    #: The sessions from the history's first to ``end`` (a month-end only where the
    #: published schedule says so), and on them each aggregate's (by name: the market
    #: and the size buckets) and each ETF class's (by code) daily returns, from the
    #: first session read: what the long horizons' expanding V̄ and the aggregates'
    #: walk take (§8.5).
    calendar: Calendar | None = None
    daily: dict[str, Returns] = field(default_factory=dict)
    #: At each month-end: the curve as known at its close (None when none is), and the
    #: DTB3 rate in force (percent; None when none is): what §8.3 and §8.4 take.
    curves: dict[date, Curve | None] = field(default_factory=dict)
    rates: dict[date, float | None] = field(default_factory=dict)
    #: Each aggregate's months, by name, as ``returns`` holds the market's; and the last
    #: bar of each ETF class whose delisting is recorded, by code: what a scoring run's
    #: realized figures take (§9.6).
    aggregate_months: dict[str, ClassReturns] = field(default_factory=dict)
    closed: dict[str, date] = field(default_factory=dict)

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


def aggregates_start(start: date) -> date:
    """Where the aggregates of months from ``start`` begin: a complete month before the
    first one."""
    return _first_of_month_before(start, 2)


def asset_class_returns(
    source: Source,
    start: date,
    end: date,
    config: AssetClassesConfig = ASSET_CLASSES_V1,
    *,
    aggregates_config: AggregatesConfig = AGGREGATES_V1,
    realized: RealizedConfig = REALIZED_V1,
    universe: UniverseConfig = UNIVERSE_V1,
    market: Aggregates | None = None,
) -> AssetClassReturns:
    """Every class's monthly returns at the month-ends from ``start`` to ``end``, and
    which classes are present on each. The input market aggregate is computed from the
    first day of the month two months before ``start``'s (:func:`aggregates_start`), so
    that every month from ``start`` on has a month before it. The curve is read once a
    month-end, as of it; nothing is read past ``end`` except the published calendar.
    ``market`` are the aggregates over that span where the caller has them: a scoring
    run's target aggregates (§9.6).
    """
    if end < start:
        raise InputError(f"asset classes: end date {end} precedes start date {start}")
    lo = aggregates_start(start)
    if market is None:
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
    at = {d: i for i, d in enumerate(market.sessions)}
    missing = [d for d in days[:last] if d not in at]
    if missing:
        raise InputError(f"the market aggregate does not cover {missing[0]}")
    daily: dict[str, Returns] = {}
    take = np.array([at[d] for d in days[:last]], dtype=np.int64)
    aggregate_months: dict[str, ClassReturns] = {}
    no = np.zeros(n, dtype=bool)
    for name in agg_names(aggregates_config):
        ret = _slice_returns(market.series(name, realized), take)
        daily[name] = ret
        r_, has, screened = np.full(n, np.nan), no.copy(), no.copy()
        r_[:last] = ret.r
        has[:last] = ~np.isnan(market.total_returns(name)[take])
        screened[:last] = ret.screened
        mk = monthly_returns(window, r_, has, screened, rho)
        aggregate_months[name] = ClassReturns(name, mk.month_end, mk.r, mk.reason)
    series: dict[str, tuple[tuple[date, ...], FloatArray, tuple[str | None, ...]]] = {}
    mkt = aggregate_months[MARKET]
    series["market"] = (mkt.month_end, mkt.r, mkt.reason)
    cash = monthly_returns(window, rho, np.ones(n, dtype=bool), no, rho)
    series["cash"] = (cash.month_end, cash.r, cash.reason)

    listings: dict[int, Listing] = {}
    closed: dict[str, date] = {}
    if ids:
        assert meta is not None
        for r in meta.table.to_pylist():
            known = r["delist_event_date"] or r["delisted_date"]
            listings[int(r["security_id"])] = Listing(r["first_trade_date"], known)
            for c in config.classes:
                if c.security_id == int(r["security_id"]) and r["delisted_date"] is not None:
                    closed[c.code] = r["last_trade_date"]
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
            for c in config.classes:
                if c.security_id == sid:
                    daily[c.code] = _slice_returns(ret, np.arange(last, dtype=np.int64))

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
    # The day before the next session, so that ``end`` is a month-end only if it is one.
    through = days[last] - timedelta(days=1) if last < n else window.known_through
    walked = Calendar(tuple(days[:last]), min(through, window.known_through))
    return AssetClassReturns(
        returns,
        presence,
        lineage,
        walked,
        daily,
        {m: curves.get(m) for m in in_range},
        {m: rate_pct.get(m) for m in in_range},
        aggregate_months,
        closed,
    )


def _slice_returns(ret: Returns, take: NDArray[np.int64]) -> Returns:
    """``ret`` at the sessions ``take``, every per-session array taken alike."""
    cut = {
        f.name: getattr(ret, f.name)[take]
        for f in dataclasses.fields(ret)
        if isinstance(getattr(ret, f.name), np.ndarray)
    }
    return dataclasses.replace(ret, **cut)


def _order(config: AssetClassesConfig, code: str) -> int:
    return [c.code for c in config.classes].index(code)


# ---------------------------------------------------------------------------------------
# The capital market assumptions (§8.2-§8.4) and their forms and bands (§2.7, §8.6)
# ---------------------------------------------------------------------------------------

#: The method behind a figure: its series in fafnir (``ac_cma_building_block``,
#: ``ac_cma_yield_rolldown``, ``ac_cma_cash``), and the ETF
#: classes' five (§8.11).
CmaMethod = Literal[
    "building_block",
    "yield_rolldown",
    "cash",
    "payout_growth",
    "real_yield",
    "credit_spread",
    "yield_ratio",
    "cash_excess",
]
#: Which total a figure is: equity's two (§8.2), or the one a Treasury bucket and cash have.
CmaVariant = Literal["full", "ex_valuation", "total"]
SESSIONS_PER_YEAR = 252


@dataclass(frozen=True)
class CmaFigure:
    """One class's expected annualized **log** return μ_Y at horizon ``years`` (§2.7).

    ``components`` are the parts μ is the sum of, or the inputs it is made from, by
    name, in the order §8 writes them; ``assumptions`` are the fixed numbers it used,
    stated as assumptions, not data, in every table; ``beside`` are figures shown beside
    it and never in its place (a bucket's yield-only figure, cash's matching DGS yield).
    """

    class_code: str
    years: int
    method: CmaMethod
    variant: CmaVariant
    mu: float
    components: tuple[tuple[str, float], ...]
    assumptions: tuple[tuple[str, float], ...] = ()
    beside: tuple[tuple[str, float], ...] = ()
    label: str = ""

    @property
    def horizon_sessions(self) -> int:
        return SESSIONS_PER_YEAR * self.years


def _finite_mu(figure: CmaFigure) -> CmaFigure:
    if not math.isfinite(figure.mu):
        raise OutputInvariantError(
            f"{figure.class_code}'s {figure.years}-year CMA is not finite: {figure.mu!r}"
        )
    return figure


# -- Treasuries (§8.3) -------------------------------------------------------------------


def continuous_yield(y: float) -> float:
    """y_cc = 2 ln(1 + y/2): a bond-equivalent (semiannual) yield as a log rate."""
    if not (math.isfinite(y) and y > -2.0):
        raise InputError(f"a yield of {y!r} has no continuously compounded form")
    return 2.0 * math.log1p(y / 2.0)


def modified_duration(y: float, maturity_years: int) -> float:
    """D_M = (1/y)(1 − (1 + y/2)^(−2M)): a semiannual par bond's modified duration; its
    limit M at y = 0."""
    if maturity_years < 1:
        raise ValueError(f"a par bond's maturity of {maturity_years!r} years is not a bucket")
    if abs(y) < 1e-12:
        return float(maturity_years)
    return -math.expm1(-2.0 * maturity_years * math.log1p(y / 2.0)) / y


#: What a figure read off a static curve is, in every table (§8.3, §8.11).
STATIC_CURVE = "approximation: static curve, no convexity, no change of duration"


def yield_and_rolldown(y_m: float, y_m1: float, maturity_years: int) -> tuple[float, float, float]:
    """(y_cc, D_M, RD_M) of a par bond of ``maturity_years`` at yield ``y_m`` on a curve
    that gives ``y_m1`` a year shorter (§8.3): RD_M = D_M (y_M − y_{M−1})."""
    duration = modified_duration(y_m, maturity_years)
    return continuous_yield(y_m), duration, duration * (y_m - y_m1)


def treasury_cma(
    code: str, maturity_years: int, curve: Curve, config: CmaConfig = CMA_V1
) -> tuple[CmaFigure, ...] | None:
    """A bucket of key maturity M at every horizon, from the curve as known at t
    (§8.3): μ_Y = y_cc + RD_M, RD_M = D_M (y_M − y_{M−1}), the same for every Y.
    **An approximation** (static curve, no convexity, no change of duration), labelled
    so; the yield-only figure y_cc is beside it. None when the curve does not give
    y_M and y_{M−1}: the bucket is absent (``curve_missing``)."""
    y_m = curve.yield_at(maturity_years)
    y_m1 = curve.yield_at(maturity_years - 1)
    if y_m is None or y_m1 is None:
        return None
    y_cc, duration, rolldown = yield_and_rolldown(y_m, y_m1, maturity_years)
    return tuple(
        _finite_mu(
            CmaFigure(
                class_code=code,
                years=years,
                method="yield_rolldown",
                variant="total",
                mu=y_cc + rolldown,
                components=(
                    ("yield_cc", y_cc),
                    ("rolldown", rolldown),
                    ("yield", y_m),
                    ("yield_one_year_shorter", y_m1),
                    ("modified_duration", duration),
                ),
                beside=(("yield_only", y_cc),),
                label=STATIC_CURVE,
            )
        )
        for years in config.cma_horizons
    )


# -- Cash (§8.4) -------------------------------------------------------------------------


def cash_rate(rate_pct: float, config: CmaConfig = CMA_V1) -> float:
    """r₀ = ln(1/P) · 365/91, P = 1 − rate · 91/360: the DTB3 rate in force at t as an
    annual log rate, by the bill rule of §7.1."""
    price = 1.0 - rate_pct / 100.0 * config.bill_days / config.bill_basis_days
    if not (math.isfinite(price) and price > 0.0):
        raise InputError(f"a DTB3 rate of {rate_pct!r}% gives a bill price of {price!r}")
    return math.log(1.0 / price) * 365.0 / config.bill_days


def cash_cma(
    rate_pct: float, curve: Curve | None, config: CmaConfig = CMA_V1, code: str = "cash"
) -> tuple[CmaFigure, ...]:
    """Cash at every horizon (§8.4): r₀ reverting exponentially to r_LR with time
    constant τ_c, μ_Y = r_LR + (r₀ − r_LR)(τ_c/Y)(1 − e^(−Y/τ_c)), r_LR = ln(1 +
    ``cma_cash_long_run``) (§2.7). The matching-maturity DGS yield, as a log rate, is
    beside it when the curve as known at t gives it."""
    r0 = cash_rate(rate_pct, config)
    r_lr = math.log1p(config.cma_cash_long_run)
    tau = config.cma_cash_tau_years
    out = []
    for years in config.cma_horizons:
        weight = (tau / years) * -math.expm1(-years / tau)
        matching = None if curve is None else curve.yield_at(years)
        out.append(
            _finite_mu(
                CmaFigure(
                    class_code=code,
                    years=years,
                    method="cash",
                    variant="total",
                    mu=r_lr + (r0 - r_lr) * weight,
                    components=(
                        ("rate_now", r0),
                        ("rate_long_run", r_lr),
                        ("weight_on_now", weight),
                    ),
                    assumptions=(
                        ("cash_long_run", config.cma_cash_long_run),
                        ("cash_tau_years", tau),
                    ),
                    beside=()
                    if matching is None
                    else ((f"dgs_{years}y_cc", continuous_yield(matching)),),
                )
            )
        )
    return tuple(out)


# -- US equity: the Grinold-Kroner identity (§8.2) ---------------------------------------


@dataclass(frozen=True)
class EquityBlocks:
    """The building blocks at month-end t (§8.2): DY_t and NBY_t, and the valuation
    inputs EY10_t and EY*_t, None when their history is short."""

    dividend_yield: float
    net_buyback_yield: float
    ey10: float | None
    ey_star: float | None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.dividend_yield) and self.dividend_yield > -1.0):
            raise InputError(f"a dividend yield of {self.dividend_yield!r} is not a yield")
        if not (math.isfinite(self.net_buyback_yield) and self.net_buyback_yield < 1.0):
            raise InputError(f"a net buyback yield of {self.net_buyback_yield!r} is not a yield")
        for name in ("ey10", "ey_star"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise InputError(f"{name} of {value!r} is not a positive earnings yield")


def valuation_term(ey10: float, ey_star: float, years: int, config: CmaConfig = CMA_V1) -> float:
    """v_Y = (min(1, Y/T_rev)/Y) ln(EY10_t / EY*_t): negative when the market is
    expensive (§8.2)."""
    share = min(1.0, years / config.ey_reversion_years)
    return share / years * math.log(ey10 / ey_star)


def _gk(dy: float, nby: float, g: float, pi: float, v: float) -> float:
    return math.log1p(dy) - math.log1p(-nby) + math.log1p(g) + math.log1p(pi) + v


@dataclass(frozen=True)
class EquityCma:
    """US equity's two totals at every horizon (§8.2): ``ex_valuation`` at every origin,
    ``full`` only when EY10 and EY* exist, else ``refused`` names why."""

    ex_valuation: tuple[CmaFigure, ...]
    full: tuple[CmaFigure, ...]
    refused: CmaRefusal | None


def equity_cma(
    blocks: EquityBlocks, config: CmaConfig = CMA_V1, code: str = "us_equity"
) -> EquityCma:
    """μ_Y = ln(1 + DY_t) − ln(1 − NBY_t) + ln(1 + g) + ln(1 + π) + v_Y (§8.2): the
    Grinold-Kroner identity in logs, π and g the fixed assumptions, stated as such. The
    full total is refused (``valuation_history_short``) without EY10 and EY*."""
    pi, g = config.cma_inflation, config.cma_real_growth
    dy, nby = blocks.dividend_yield, blocks.net_buyback_yield
    parts = (
        ("dividend_yield", math.log1p(dy)),
        ("net_buyback_yield", -math.log1p(-nby)),
        ("real_growth", math.log1p(g)),
        ("inflation", math.log1p(pi)),
    )
    assumptions = (("inflation", pi), ("real_growth", g))
    ex = tuple(
        _finite_mu(
            CmaFigure(
                code,
                y,
                "building_block",
                "ex_valuation",
                _gk(dy, nby, g, pi, 0.0),
                parts,
                assumptions,
            )
        )
        for y in config.cma_horizons
    )
    if blocks.ey10 is None or blocks.ey_star is None:
        return EquityCma(ex, (), CmaRefusal.VALUATION_HISTORY_SHORT)
    full = []
    for y in config.cma_horizons:
        v = valuation_term(blocks.ey10, blocks.ey_star, y, config)
        full.append(
            _finite_mu(
                CmaFigure(
                    code,
                    y,
                    "building_block",
                    "full",
                    _gk(dy, nby, g, pi, v),
                    (*parts, ("valuation", v)),
                    assumptions,
                )
            )
        )
    return EquityCma(ex, tuple(full), None)


# -- The classes held through an ETF (§8.11) ----------------------------------------------


def payout_yield(
    close: Sequence[float],
    split: Sequence[float],
    total_return: Sequence[float | None],
    years: int,
) -> float | CmaRefusal:
    """A fund's average annual payout over a window of ``years`` whole years, over its
    last close (§8.11). ``close`` (raw), ``split`` (the volume factor, which moves with
    splits alone) and ``total_return`` are the window's bars in order, led by the bar
    before the window. A bar's payout, in the
    terms of one share throughout, is P_{s−1} − P_s/(1 + R_s): what the total return holds
    beyond the price, exactly, since fafnir's is 1 + R_s = P_s/(P_{s−1} − D_s). Refused when a
    return or a price is missing (`payout_history_short`), and when the total is negative
    beyond rounding: returns and prices then disagree (`payout_negative`)."""
    if len(close) < 2 or any(r is None for r in total_return[1:]):
        return CmaRefusal.PAYOUT_HISTORY_SHORT
    price = [c / f for c, f in zip(close, split, strict=True)]
    if not all(math.isfinite(p) and p > 0.0 for p in price):
        return CmaRefusal.PAYOUT_HISTORY_SHORT
    paid = math.fsum(
        a - b / (1.0 + float(r or 0.0))
        for a, b, r in zip(price, price[1:], total_return[1:], strict=False)
    )
    got = paid / years / price[-1]
    if not math.isfinite(got) or got < -1e-6:
        return CmaRefusal.PAYOUT_NEGATIVE
    return max(got, 0.0)


def payout_cma(
    spec: PayoutGrowthCma, payout: float, config: CmaConfig = CMA_V1
) -> tuple[CmaFigure, ...]:
    """A foreign equity class at every horizon (§8.11): μ_Y = ln(1 + PY_t) + ln(1 + g) +
    ln(1 + π), g the stated real growth **per share**. No valuation term: fafnir holds no
    foreign earnings, so the figure stands beside US equity's ex-valuation total."""
    pi, g = config.cma_inflation, spec.real_growth
    parts = (
        ("payout_yield", math.log1p(payout)),
        ("real_growth", math.log1p(g)),
        ("inflation", math.log1p(pi)),
    )
    return tuple(
        _finite_mu(
            CmaFigure(
                spec.class_code,
                y,
                "payout_growth",
                "ex_valuation",
                math.fsum(v for _, v in parts),
                parts,
                (("inflation", pi), ("real_growth", g)),
                label="no valuation term; the payout yield is after the fund's costs and "
                "withholding tax",
            )
        )
        for y in config.cma_horizons
    )


@dataclass(frozen=True)
class YieldValue:
    """One observation of a yield series as known at t: its decimal yield, the day it
    describes and the last day of its period (the same day for a daily series)."""

    observed: date
    period_end: date
    value: float


def yields_known(table: pa.Table, as_of: date) -> dict[str, dict[date, YieldValue]]:
    """Each series' observations by date, each at its latest vintage available before
    ``as_of`` (§8.11), from a ``yields`` read made as of it. A vintage available on or
    after ``as_of`` is refused (exit 3); a withdrawn value is no observation."""
    latest: dict[tuple[str, date], dict[str, Any]] = {}
    for r in table.to_pylist():
        if r["available_on"] >= as_of:
            raise InputError(
                f"the yields read for {as_of} hold a vintage available on "
                f"{r['available_on']}: it was not read as of the origin",
                as_of=as_of.isoformat(),
            )
        key = (r["code"], r["obs_date"])
        if key not in latest or r["realtime_start"] > latest[key]["realtime_start"]:
            latest[key] = r
    out: dict[str, dict[date, YieldValue]] = {}
    for (code, day), r in sorted(latest.items()):
        if r["value"] is not None and math.isfinite(r["value"]):
            out.setdefault(code, {})[day] = YieldValue(day, r["period_end"], r["value"] / 100.0)
    return out


def real_curve(
    known: Mapping[str, Mapping[date, YieldValue]], as_of: date, spec: RealYieldCma
) -> Curve | None:
    """The real par curve as known at ``as_of``: the latest day on which every series of
    ``spec`` has a value, at most ``real_yield_max_age_days`` old, or None."""
    series = [known.get(code, {}) for code, _ in spec.series]
    days = set(series[0]).intersection(*series[1:])
    if not days or (as_of - max(days)).days > spec.max_age_days:
        return None
    day = max(days)
    tenors = tuple((m, known[code][day].value) for code, m in spec.series)
    return Curve(as_of, day, tenors)


def real_yield_cma(
    spec: RealYieldCma, curve: Curve, config: CmaConfig = CMA_V1
) -> tuple[CmaFigure, ...]:
    """TIPS at every horizon (§8.11): §8.3's yield and roll-down on the real curve, plus
    ln(1 + π). The real yield is data and π the assumption."""
    y_m, y_m1 = curve.yield_at(spec.maturity_years), curve.yield_at(spec.maturity_years - 1)
    if y_m is None or y_m1 is None:
        raise OutputInvariantError(f"the real curve does not span {spec.maturity_years} years")
    y_cc, duration, rolldown = yield_and_rolldown(y_m, y_m1, spec.maturity_years)
    pi = config.cma_inflation
    return tuple(
        _finite_mu(
            CmaFigure(
                spec.class_code,
                y,
                "real_yield",
                "total",
                y_cc + rolldown + math.log1p(pi),
                (
                    ("real_yield_cc", y_cc),
                    ("rolldown", rolldown),
                    ("inflation", math.log1p(pi)),
                    ("real_yield", y_m),
                    ("real_yield_one_year_shorter", y_m1),
                    ("modified_duration", duration),
                ),
                (("inflation", pi),),
                label=STATIC_CURVE,
            )
        )
        for y in config.cma_horizons
    )


def corporate_yield(
    known: Mapping[str, Mapping[date, YieldValue]], as_of: date, spec: CreditSpreadCma
) -> YieldValue | None:
    """The latest month's corporate yield known at ``as_of``, or None when there is none
    or its month ended more than ``corporate_yield_max_age_days`` before."""
    values = known.get(spec.corporate_series, {})
    if not values:
        return None
    latest = values[max(values)]
    return None if (as_of - latest.period_end).days > spec.max_age_days else latest


def month_average_yield(
    table: pa.Table, as_of: date, years: int, config: AssetClassesConfig = ASSET_CLASSES_V1
) -> float | None:
    """The mean over the days of ``table`` (a ``treasury_curve`` read of one month, as of
    ``as_of``) of the par yield at ``years``: what a monthly average corporate yield is
    compared with. None when a day of the month's curve does not reach ``years``, or
    there is no day."""
    days = sorted({r for r in table["date"].to_pylist() if r is not None})
    got = []
    for d in days:
        day = table.filter(pc.equal(table["date"], pa.scalar(d, pa.date32())))
        if all(v is None for v in day["value"].to_pylist()):
            continue
        curve = Curve(
            as_of,
            d,
            tuple(
                sorted(
                    (int(r["tenor_months"]), float(r["value"]) / 100.0)
                    for r in day.to_pylist()
                    if r["value"] is not None
                )
            ),
        )
        y = curve.yield_at(years)
        if y is None:
            return None
        got.append(y)
    return math.fsum(got) / len(got) if got else None


def _scaled_curve_cma(
    code: str,
    maturity_years: int,
    method: CmaMethod,
    y_m: float,
    y_m1: float,
    components: tuple[tuple[str, float], ...],
    assumption: tuple[str, float],
    beside: tuple[tuple[str, float], ...],
    label: str,
    config: CmaConfig,
) -> tuple[CmaFigure, ...]:
    y_cc, duration, rolldown = yield_and_rolldown(y_m, y_m1, maturity_years)
    parts = (
        ("yield_cc", y_cc),
        ("rolldown", rolldown),
        ("yield", y_m),
        ("yield_one_year_shorter", y_m1),
        ("modified_duration", duration),
        *components,
    )
    return tuple(
        _finite_mu(
            CmaFigure(
                code, y, method, "total", y_cc + rolldown, parts, (assumption,), beside, label
            )
        )
        for y in config.cma_horizons
    )


def credit_spread_cma(
    spec: CreditSpreadCma,
    curve: Curve,
    corporate: YieldValue,
    treasury_average: float,
    config: CmaConfig = CMA_V1,
) -> tuple[CmaFigure, ...] | None:
    """US core bonds at every horizon (§8.11): §8.3 on the Treasury par curve as known at
    t raised by share · (corporate yield − the Treasury yield's average over the same
    month). No default loss is taken off. None when the curve lacks M or M − 1."""
    t_m, t_m1 = curve.yield_at(spec.maturity_years), curve.yield_at(spec.maturity_years - 1)
    if t_m is None or t_m1 is None:
        return None
    spread = corporate.value - treasury_average
    add = spec.spread_share * spread
    return _scaled_curve_cma(
        spec.class_code, spec.maturity_years, "credit_spread", t_m + add, t_m1 + add,
        (("treasury_yield", t_m), ("corporate_spread", spread), ("spread_earned", add)),
        ("spread_share", spec.spread_share),
        (("treasury_only", continuous_yield(t_m)),),
        f"{STATIC_CURVE}; no default loss is taken off", config,
    )  # fmt: skip


def yield_ratio_cma(
    spec: YieldRatioCma, curve: Curve, config: CmaConfig = CMA_V1
) -> tuple[CmaFigure, ...] | None:
    """Municipal bonds at every horizon (§8.11): §8.3 on the Treasury par curve times the
    stated ratio. **Before any tax**: the income is exempt from federal income tax, and
    every table says so. None when the curve lacks M or M − 1."""
    t_m, t_m1 = curve.yield_at(spec.maturity_years), curve.yield_at(spec.maturity_years - 1)
    if t_m is None or t_m1 is None:
        return None
    k = spec.yield_ratio
    return _scaled_curve_cma(
        spec.class_code, spec.maturity_years, "yield_ratio", k * t_m, k * t_m1,
        (("treasury_yield", t_m),),
        ("yield_ratio", k),
        (("treasury_only", continuous_yield(t_m)),),
        f"{STATIC_CURVE}; federally tax-exempt income, not grossed up", config,
    )  # fmt: skip


def cash_excess_cma(
    spec: CashExcessCma, cash: CmaFigure, cash_variance: float, variance: float
) -> CmaFigure:
    """Commodities at cash's horizon (§8.11): the assumption is about the **arithmetic**
    return, 1 + A_Y = (1 + A_cash,Y)(1 + x), so μ_Y = μ_cash + s²_cash/2 + ln(1 + x) −
    s²_Y/2, and the geometric return is lower by the class's own variance."""
    s2, c2 = _checked_variance(variance), _checked_variance(cash_variance)
    x = math.log1p(spec.excess_return)
    parts = (
        ("cash", cash.mu),
        ("cash_half_variance", c2 / 2.0),
        ("excess_return", x),
        ("half_variance", -s2 / 2.0),
    )
    return _finite_mu(
        CmaFigure(
            spec.class_code,
            cash.years,
            "cash_excess",
            "total",
            math.fsum(v for _, v in parts),
            parts,
            (("excess_return", spec.excess_return), *cash.assumptions),
            label="the arithmetic return is cash's plus the stated excess; the geometric "
            "return is lower by half the variance",
        )
    )


@dataclass
class FundInputs:
    """What the ETF classes' CMAs read at each month-end t (§8.11): the payout yields by
    class, the real curve, the corporate yield with the Treasury average of its month,
    each None where there is none (a payout yield, why it is refused), and every read's
    lineage."""

    payout: dict[tuple[str, date], float | CmaRefusal]
    real: dict[date, Curve | None]
    corporate: dict[date, tuple[YieldValue, float] | None]
    lineage: list[dict[str, Any]]


def _payouts(
    source: Source,
    origins: Sequence[date],
    config: UsCmaConfig,
    out: FundInputs,
) -> None:
    ids = {c.code: c.security_id for c in config.asset_classes.classes}
    wanted = {p.class_code: ids[p.class_code] for p in config.fund_cma.payout_growth}
    if not wanted:
        return
    months = config.fund_cma.payout_window_months
    # From the month before the first window: the window is led by the bar before it.
    lo = _first_of_month_before(origins[0], months)
    read = source.prices(lo, origins[-1], sorted(i for i in wanted.values() if i is not None))
    out.lineage.append(read.lineage)
    bars: dict[int, list[dict[str, Any]]] = {}
    columns = ["security_id", "trade_date", "close_raw", "volume_factor", "total_return"]
    for r in read.table.select(columns).to_pylist():
        bars.setdefault(int(r["security_id"]), []).append(r)
    for code, sid in wanted.items():
        rows = sorted(bars.get(int(sid or 0), []), key=lambda r: r["trade_date"])
        days = [r["trade_date"] for r in rows]
        for t in origins:
            first = _first_of_month_before(t, months - 1)
            a, b = bisect.bisect_left(days, first), bisect.bisect_right(days, t)
            value: float | CmaRefusal = CmaRefusal.PAYOUT_HISTORY_SHORT
            if a >= 1 and b > a and days[b - 1].replace(day=1) == t.replace(day=1):
                w = rows[a - 1 : b]
                if all(r["close_raw"] is not None and r["volume_factor"] for r in w):
                    value = payout_yield(
                        [r["close_raw"] for r in w],
                        [r["volume_factor"] for r in w],
                        [r["total_return"] for r in w],
                        months // _MONTHS_PER_YEAR,
                    )
            out.payout[(code, t)] = value


def fund_inputs(
    source: Source, origins: Sequence[date], config: UsCmaConfig = US_CMA_CONFIG_V1
) -> FundInputs:
    """Every input of §8.11 at the month-ends ``origins``. The yields are read once an
    origin, as of it, and so is the Treasury curve over the corporate yield's month."""
    funds = config.fund_cma
    out = FundInputs({}, {}, {}, [])
    if not origins:
        return out
    _payouts(source, origins, config, out)
    codes = funds.yield_codes()
    if not codes:
        return out
    real, credit = funds.real_yield, funds.credit_spread
    ages = [s.max_age_days for s in (real, credit) if s is not None]
    for t in origins:
        # A monthly observation is dated the first of its month: 31 days more.
        read = source.yields(codes, t - timedelta(days=max(ages) + 31), t, t)
        out.lineage.append(read.lineage)
        known = yields_known(read.table, t)
        if real is not None:
            out.real[t] = real_curve(known, t, real)
        if credit is None:
            continue
        out.corporate[t] = None
        got = corporate_yield(known, t, credit)
        if got is None:
            continue
        month = source.treasury_curve(got.period_end.replace(day=1), got.period_end, t)
        out.lineage.append(month.lineage)
        average = month_average_yield(month.table, t, credit.maturity_years)
        if average is not None:
            out.corporate[t] = (got, average)
    return out


# -- Geometric, arithmetic and bands (§2.7, §8.6) ----------------------------------------


def _checked_variance(s2: float) -> float:
    if not (math.isfinite(s2) and s2 >= 0.0):
        raise InputError(f"an annualized log variance of {s2!r} is not a variance")
    return s2


def geometric(mu: float) -> float:
    """G_Y = exp(μ_Y) − 1: the compound growth rate, the median outcome (§2.7)."""
    return math.expm1(mu)


def arithmetic(mu: float, s2: float) -> float:
    """A_Y = exp(μ_Y + s²_Y/2) − 1: the expected one-year simple return, exact under the
    lognormal assumption; never G + s²/2 (§2.7)."""
    return math.expm1(mu + _checked_variance(s2) / 2.0)


_NORMAL = NormalDist()


def outcome_bands(
    mu: float, s2: float, years: int, config: CmaConfig = CMA_V1
) -> tuple[tuple[float, float], ...]:
    """(p, Q_p) for p in ``cma_band_probs``: Q_p = exp(μ_Y + z_p s_Y/√Y) − 1, the
    quantiles of the realized annualized geometric return over Y years if the CMA were
    exactly right under iid lognormal returns (§8.6). They describe randomness, not
    uncertainty about μ_Y."""
    if years < 1:
        raise ValueError(f"a band over {years!r} years")
    sd = math.sqrt(_checked_variance(s2) / years)
    return tuple((p, math.expm1(mu + _NORMAL.inv_cdf(p) * sd)) for p in config.cma_band_probs)


@dataclass(frozen=True)
class AssumptionBand:
    """The range of US equity's G_Y as π and g each move by ±``cma_assumption_band`` and
    the valuation term runs from none to full (§8.6), with the setting behind each end:
    ``(inflation, real_growth, valuation)``, valuation ``none`` or ``full``. Without
    EY10 and EY* the valuation term is ``none`` at both ends, and ``valuation_refused``
    says why."""

    years: int
    low: float
    high: float
    low_setting: tuple[float, float, str]
    high_setting: tuple[float, float, str]
    valuation_refused: CmaRefusal | None


def assumption_band(blocks: EquityBlocks, years: int, config: CmaConfig = CMA_V1) -> AssumptionBand:
    """Every corner of π ± b, g ± b and the valuation term none or full; the band is
    the lowest and highest G_Y among them, never merged with an outcome band."""
    b = config.cma_assumption_band
    valuations: list[tuple[str, float]] = [("none", 0.0)]
    refused: CmaRefusal | None = CmaRefusal.VALUATION_HISTORY_SHORT
    if blocks.ey10 is not None and blocks.ey_star is not None:
        valuations.append(("full", valuation_term(blocks.ey10, blocks.ey_star, years, config)))
        refused = None
    corners = []
    for pi in (config.cma_inflation - b, config.cma_inflation + b):
        for g in (config.cma_real_growth - b, config.cma_real_growth + b):
            for name, v in valuations:
                mu = _gk(blocks.dividend_yield, blocks.net_buyback_yield, g, pi, v)
                corners.append((geometric(mu), (pi, g, name)))
    low = min(corners, key=lambda c: c[0])
    high = max(corners, key=lambda c: c[0])
    return AssumptionBand(years, low[0], high[0], low[1], high[1], refused)


def payout_band(
    spec: PayoutGrowthCma, payout: float, years: int, config: CmaConfig = CMA_V1
) -> AssumptionBand:
    """A foreign equity class's band (§8.11): every corner of π ± b and g ± b. There is
    no valuation term to range over."""
    b = config.cma_assumption_band
    corners = []
    for pi in (config.cma_inflation - b, config.cma_inflation + b):
        for g in (spec.real_growth - b, spec.real_growth + b):
            mu = math.fsum((math.log1p(payout), math.log1p(g), math.log1p(pi)))
            corners.append((geometric(mu), (pi, g, "none")))
    low = min(corners, key=lambda c: c[0])
    high = max(corners, key=lambda c: c[0])
    return AssumptionBand(years, low[0], high[0], low[1], high[1], None)


# ---------------------------------------------------------------------------------------
# US equity's blocks from the statements (§8.2)
# ---------------------------------------------------------------------------------------

#: The SF1 line items the blocks are made from (§8.2), by block.
EQUITY_ITEMS: dict[str, str] = {
    "dividend_yield": "dividends_paid",  # ncfdiv: an outflow, negative
    "net_buyback_yield": "net_equity_issuance",  # ncfcommon: a buyback negative
    "earnings_yield": "net_income_common",  # netinccmn
}
#: Each block's sign on ∑ value / ∑ MC: DY and NBY are minus their outflows.
_BLOCK_SIGN = {"dividend_yield": -1.0, "net_buyback_yield": -1.0, "earnings_yield": 1.0}
#: Four quarters are contiguous when each ends 60 to 120 days after the one before:
#: fu's rule (fu ``fundamentals._QUARTER_GAP``).
QUARTER_GAP_DAYS = (60, 120)


@dataclass(frozen=True)
class StatementValue:
    """One version of one period's value of one item, as ``panel_statements`` serves it."""

    period_type: str  # "quarter" or "annual"
    fiscal_date: date
    value: float | None
    version_no: int
    known_from: date
    known_to: date | None
    currency: str | None


def in_force(rows: Sequence[StatementValue], t: date) -> dict[tuple[str, date], StatementValue]:
    """Per period type and fiscal date, the version in force at t (§3.5): known from on
    or before t and not superseded by t (``known_to`` after t, or none), the latest
    ``known_from`` and then the highest ``version_no``."""
    out: dict[tuple[str, date], StatementValue] = {}
    for r in rows:
        if r.known_from > t or (r.known_to is not None and r.known_to <= t):
            continue
        key = (r.period_type, r.fiscal_date)
        cur = out.get(key)
        if cur is None or (r.known_from, r.version_no) > (cur.known_from, cur.version_no):
            out[key] = r
    return out


def months_before(day: date, months: int) -> date:
    """The same day ``months`` calendar months earlier, the month's last day when it
    has none (31 March less one month is 28 or 29 February)."""
    total = day.year * 12 + day.month - 1 - months
    year, month = divmod(total, 12)
    month += 1
    last = (date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)).day
    return date(year, month, min(day.day, last))


def _finite(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def ttm(
    rows: Sequence[StatementValue], t: date, config: CmaConfig = CMA_V1
) -> tuple[float, date] | TtmExclusion:
    """An item's trailing twelve months at t, and the fiscal date it ends on (§8.2).

    fu's rule, re-implemented: of the versions in force at t, the four latest quarters
    when all have a value and each ends 60 to 120 days after the one before; else, or
    when it ends later, the latest fiscal year with a value. Then refused, and counted,
    when there is neither (``no_ttm``), when a value it sums is not in USD
    (``non_usd``: fafnir has no FX), or when it ends more than ``ttm_max_age_months``
    before t (``ttm_stale``). A missing quarter is never filled."""
    forced = in_force(rows, t)
    quarters = sorted(
        (r for (p, _), r in forced.items() if p == "quarter"), key=lambda r: r.fiscal_date
    )[-4:]
    best: tuple[float, date, list[StatementValue]] | None = None
    if len(quarters) == 4 and all(_finite(r.value) for r in quarters):
        gaps = [
            (b.fiscal_date - a.fiscal_date).days
            for a, b in zip(quarters, quarters[1:], strict=False)
        ]
        if all(QUARTER_GAP_DAYS[0] <= g <= QUARTER_GAP_DAYS[1] for g in gaps):
            total = math.fsum(float(r.value) for r in quarters if r.value is not None)
            best = (total, quarters[-1].fiscal_date, quarters)
    years = sorted(
        (r for (p, _), r in forced.items() if p == "annual"), key=lambda r: r.fiscal_date
    )
    if years and _finite(years[-1].value) and (best is None or years[-1].fiscal_date > best[1]):
        latest = years[-1]
        assert latest.value is not None
        best = (float(latest.value), latest.fiscal_date, [latest])
    if best is None:
        return TtmExclusion.NO_TTM
    if any(r.currency != "USD" for r in best[2]):
        return TtmExclusion.NON_USD
    if best[1] < months_before(t, config.ttm_max_age_months):
        return TtmExclusion.STALE
    return best[0], best[1]


@dataclass(frozen=True)
class Block:
    """One block at a month-end: sign · ∑ value / ∑ MC over the members with a value,
    numerator and denominator over the same members (§8.2). ``coverage`` is their share
    of all the members' cap; under ``cma_min_cap_coverage`` the block is refused
    (``cap_coverage``) and ``value`` is None. ``excluded`` counts the members without
    a value, by :class:`~norn.errors.TtmExclusion`."""

    name: str
    value: float | None
    coverage: float
    members: int
    with_value: int
    excluded: tuple[tuple[str, int], ...]
    refused: CmaRefusal | None


def block(
    name: str,
    values: Mapping[int, tuple[float, date] | TtmExclusion],
    caps: Mapping[int, float],
    config: CmaConfig = CMA_V1,
) -> Block:
    """Block ``name`` over the members ``caps`` names (their caps at the month-end),
    ``values`` each member's TTM or why it has none."""
    counts = dict.fromkeys((e.value for e in TtmExclusion), 0)
    if not caps:
        return Block(name, None, 0.0, 0, 0, tuple(counts.items()), CmaRefusal.NO_MEMBERS)
    numerator: list[float] = []
    covered: list[float] = []
    for sid in sorted(caps):
        got = values.get(sid, TtmExclusion.NO_TTM)
        if isinstance(got, TtmExclusion):
            counts[got.value] += 1
            continue
        numerator.append(got[0])
        covered.append(caps[sid])
    total_cap = math.fsum(caps[s] for s in sorted(caps))
    coverage = math.fsum(covered) / total_cap
    excluded = tuple(counts.items())
    if coverage < config.cma_min_cap_coverage:
        return Block(
            name, None, coverage, len(caps), len(covered), excluded, CmaRefusal.CAP_COVERAGE
        )
    value = _BLOCK_SIGN[name] * math.fsum(numerator) / math.fsum(covered)
    return Block(name, value, coverage, len(caps), len(covered), excluded, None)


@dataclass(frozen=True)
class EquityMonth:
    """A month-end's three blocks (§8.2) and the input market's log total return over
    the month ending there, None when a session in it has none."""

    month_end: date
    dividend_yield: Block
    net_buyback_yield: Block
    earnings_yield: Block
    market_log_return: float | None


@dataclass(frozen=True)
class EquityMonths:
    """:func:`equity_months`'s result: one :class:`EquityMonth` per month-end, in order,
    and the lineage of every read."""

    months: tuple[EquityMonth, ...]
    lineage: list[dict[str, Any]]

    def table(self) -> pa.Table:
        """One row per month-end and block: its value, coverage, counts and refusal."""
        rows = []
        for m in self.months:
            for b in (m.dividend_yield, m.net_buyback_yield, m.earnings_yield):
                rows.append(
                    {
                        "month_end": m.month_end,
                        "block": b.name,
                        "value": b.value,
                        "coverage": b.coverage,
                        "members": b.members,
                        "with_value": b.with_value,
                        "refused": None if b.refused is None else b.refused.value,
                        **{f"excluded_{k}": v for k, v in b.excluded},
                        "market_log_return": m.market_log_return,
                    }
                )
        return pa.Table.from_pylist(rows, schema=_EQUITY_MONTH_SCHEMA)


_EQUITY_MONTH_SCHEMA = pa.schema(
    [
        ("month_end", pa.date32()),
        ("block", pa.string()),
        ("value", pa.float64()),
        ("coverage", pa.float64()),
        ("members", pa.int32()),
        ("with_value", pa.int32()),
        ("refused", pa.string()),
        *((f"excluded_{e.value}", pa.int32()) for e in TtmExclusion),
        ("market_log_return", pa.float64()),
    ]
)


def _statement_values(table: pa.Table) -> dict[tuple[int, str], list[StatementValue]]:
    out: dict[tuple[int, str], list[StatementValue]] = {}
    for r in table.to_pylist():
        out.setdefault((int(r["security_id"]), r["item"]), []).append(
            StatementValue(
                r["period_type"],
                r["fiscal_date"],
                r["value"],
                int(r["version_no"]),
                r["known_from"],
                r["known_to"],
                r["reported_currency"],
            )
        )
    return out


def equity_months(
    source: Source,
    start: date,
    end: date,
    config: CmaConfig = CMA_V1,
    *,
    aggregates_config: AggregatesConfig = AGGREGATES_V1,
    realized: RealizedConfig = REALIZED_V1,
    universe: UniverseConfig = UNIVERSE_V1,
) -> EquityMonths:
    """The blocks at every month-end from ``start`` to ``end`` (§8.2), from the market's
    members as known at each month-end's close and their caps then (the size buckets'
    review, §4.3), and each member's statements in force at the month-end, under the
    issuer's statements id. The market's month is ∑ ln(1 + R_s) over the month's
    sessions. Nothing is read past ``end`` except the published calendar.

    A month's values are monthly scalars: a run builds the history in chunks and keeps
    only these (``docs/performance-budgets.md``)."""
    if end < start:
        raise InputError(f"equity blocks: end date {end} precedes start date {start}")
    lo = _first_of_month_before(start, 1)
    market = aggregates(source, lo, end, aggregates_config, realized, universe, final_review=True)
    cal_read = source.calendar(lo, end + timedelta(days=_AHEAD_DAYS))
    every = [
        d
        for d, is_open in zip(
            cal_read.table["date"].to_pylist(), cal_read.table["is_open"].to_pylist(), strict=True
        )
        if is_open
    ]
    calendar = Calendar(tuple(every), max(cal_read.table["date"].to_pylist()))
    flags = calendar.month_end
    ends = [d for i, d in enumerate(calendar.sessions) if flags[i] == 1 and start <= d <= end]
    lineage = [*market.lineage, cal_read.lineage]

    reviews: dict[date, dict[int, float]] = {}
    for r in market.buckets.to_pylist():
        reviews.setdefault(r["review_date"], {})[int(r["security_id"])] = float(r["market_cap"])
    members = sorted({sid for m in ends for sid in reviews.get(m, {})})
    statements_of: dict[int, int] = {}
    if members:
        meta = source.universe(lo, end, members)
        lineage.append(meta.lineage)
        for r in meta.table.to_pylist():
            sid = int(r["security_id"])
            statements_of[sid] = int(r["statements_security_id"] or sid)
    values: dict[tuple[int, str], list[StatementValue]] = {}
    if members and ends:
        read = source.statements(
            sorted(EQUITY_ITEMS.values()),
            ends[0],
            ends[-1],
            sorted({statements_of.get(s, s) for s in members}),
        )
        lineage.append(read.lineage)
        values = _statement_values(read.table)

    totals = market.total_returns(MARKET)
    at = {d: i for i, d in enumerate(market.sessions)}
    months = []
    for m in ends:
        caps = reviews.get(m, {})
        blocks = {}
        for name, item in EQUITY_ITEMS.items():
            got = {
                sid: ttm(values.get((statements_of.get(sid, sid), item), []), m, config)
                for sid in caps
            }
            blocks[name] = block(name, got, caps, config)
        first = date(m.year, m.month, 1)
        days = [d for d in calendar.sessions if first <= d <= m]
        if not days or any(d not in at for d in days):
            raise InputError(f"the market aggregate does not cover the month ending {m}")
        month = [float(totals[at[d]]) for d in days]
        log_return = (
            None if any(math.isnan(x) for x in month) else math.fsum(math.log1p(x) for x in month)
        )
        months.append(
            EquityMonth(
                m,
                blocks["dividend_yield"],
                blocks["net_buyback_yield"],
                blocks["earnings_yield"],
                log_return,
            )
        )
    return EquityMonths(tuple(months), lineage)


@dataclass(frozen=True)
class EquityBlocksAt:
    """US equity's blocks at a month-end (§8.2), or why there are none. ``blocks`` is
    None when DY or NBY is refused (``refused`` names the first refusal); otherwise its
    EY10 and EY* are None when ``valuation_refused`` says why."""

    month_end: date
    blocks: EquityBlocks | None
    refused: CmaRefusal | None
    valuation_refused: CmaRefusal | None


def equity_blocks(
    months: Sequence[EquityMonth], config: CmaConfig = CMA_V1
) -> tuple[EquityBlocksAt, ...]:
    """The blocks at every month-end of ``months``, every month-end from the history's
    first, consecutive (§8.2). EY10_t = mean over the last ``ey_window_months``
    month-ends m of EY_m · I_m / I_t, I the input market's total-return index: every
    one of them needs EY_m and every month after it through t its market return. The
    long-run level EY*_t = exp(mean ln EY10 over the month-ends on or before t that
    have one), from at least ``ey_lr_min_months`` of them. A non-positive EY10 is
    refused (``earnings_not_positive``): it has no logarithm."""
    for a, b in zip(months, months[1:], strict=False):
        if (b.month_end.year * 12 + b.month_end.month) - (
            a.month_end.year * 12 + a.month_end.month
        ) != 1:
            raise InputError(
                f"the equity months jump from {a.month_end} to {b.month_end}: a history "
                "is every month-end"
            )
    n = len(months)
    w = config.ey_window_months
    ok = np.zeros(n, dtype=bool)
    for k, m in enumerate(months):
        ok[k] = m.market_log_return is not None
    log_ey10: list[float] = []
    out = []
    for k, m in enumerate(months):
        refused = next(
            (b.refused for b in (m.dividend_yield, m.net_buyback_yield) if b.refused is not None),
            None,
        )
        ey10: float | None = None
        valuation: CmaRefusal | None = CmaRefusal.VALUATION_HISTORY_SHORT
        lo = k - w + 1
        window = months[lo : k + 1] if lo >= 0 else ()
        if (
            window
            and all(x.earnings_yield.value is not None for x in window)
            and ok[lo + 1 : k + 1].all()
        ):
            # ln(I_m / I_t) = −∑ of the market's months after m through t.
            behind = 0.0
            terms = []
            for x in reversed(window):
                ey = x.earnings_yield.value
                assert ey is not None
                terms.append(ey * math.exp(-behind))
                behind += x.market_log_return if x.market_log_return is not None else 0.0
            mean = math.fsum(terms) / w
            if mean > 0.0:
                ey10 = mean
                log_ey10.append(math.log(mean))
                valuation = None
            else:
                valuation = CmaRefusal.EARNINGS_NOT_POSITIVE
        ey_star: float | None = None
        if ey10 is not None and len(log_ey10) >= config.ey_lr_min_months:
            ey_star = math.exp(math.fsum(log_ey10) / len(log_ey10))
        elif ey10 is not None:
            valuation = CmaRefusal.VALUATION_HISTORY_SHORT
        if refused is not None:
            out.append(EquityBlocksAt(m.month_end, None, refused, valuation))
            continue
        dy, nby = m.dividend_yield.value, m.net_buyback_yield.value
        assert dy is not None and nby is not None
        keep = ey10 is not None and ey_star is not None
        out.append(
            EquityBlocksAt(
                m.month_end,
                EquityBlocks(dy, nby, ey10 if keep else None, ey_star if keep else None),
                None,
                None if keep else valuation,
            )
        )
    return tuple(out)


# ---------------------------------------------------------------------------------------
# Long-horizon volatility (§8.5; A5-5)
# ---------------------------------------------------------------------------------------

#: The label every long-horizon volatility carries (ADR 0003): the figures are scored
#: as a track record, and nothing about them is claimed as significant.
TRACK_RECORD = "track record; no claim of significance"
#: How each proxy's long-horizon variance is made (§8.5): from a served GARCH state,
#: or 12 × the sample variance of its monthly log returns.
LONG_VOL_METHOD: dict[str, Literal["garch", "monthly"]] = {
    "market_aggregate": "garch",
    "etf": "garch",
    "treasury_curve": "monthly",
    "dtb3": "monthly",
}


@dataclass(frozen=True)
class ServedState:
    """A served row's state at the close of month-end ``origin``: σ²_{t+1|t}, the
    persistence φ = α + β + γκ and the intercept ω of the parameters in force. A row
    carrying the EWMA state (a fallback) has φ = 1 and ω = 0 (§6.6, "Which rows")."""

    series_code: str
    origin: date
    variance_next: float
    phi: float
    omega: float

    @property
    def fallback(self) -> bool:
        return self.phi == 1.0


@dataclass(frozen=True)
class LongVolatility:
    """A class's or an aggregate's s²_Y at one month-end and horizon (§8.5).

    ``variance`` is s²_Y, the annualized variance of log returns over Y years;
    ``method`` how it was made: ``garch``, 252·V_t(h)/h from ``source`` (the model
    version and series) with V̄ = ``long_run_variance`` per session over an expanding
    window of ``n_obs`` valid returns; or ``monthly``, 12 × the sample variance of
    ``n_obs`` monthly log returns, the same at every Y. ``label`` says it is a track
    record, without significance claims."""

    code: str
    month_end: date
    years: int
    method: Literal["garch", "monthly"]
    variance: float
    n_obs: int
    source: str | None
    long_run_variance: float | None
    persistence_capped: bool | None
    fallback: bool | None
    label: str = TRACK_RECORD

    @property
    def horizon_sessions(self) -> int:
        return SESSIONS_PER_YEAR * self.years

    @property
    def volatility(self) -> float:
        return math.sqrt(self.variance)


@dataclass(frozen=True)
class LongVolatilityRefused:
    """No long-horizon volatility for a class or aggregate at a month-end, and why
    (§6.10's codes for V̄; ``short_history`` for too few months)."""

    code: str
    month_end: date
    reason: FallbackReason
    detail: str
    n_obs: int


def served_configs(config: UsCmaConfig = US_CMA_CONFIG_V1) -> tuple[GarchConfig, LongRunConfig]:
    """The cap and blend, and V̄'s rules, of the model version the long-horizon figures
    are read from (``long_volatility.source_model``), which must hold the series."""
    source = config.long_volatility
    model = resolve_model(source.source_model)
    if source.source_series not in {s.code for s in model.series}:
        raise InputError(
            f"{source.source_model} has no series {source.source_series}",
            model=source.source_model,
        )
    if not isinstance(model.config, WalkForwardConfig):
        raise InputError(
            f"{source.source_model} is not a volatility model: long-horizon volatility "
            "reads a GARCH state",
            model=source.source_model,
        )
    return model.config.garch, model.config.long_run


def expanding_anchor(
    code: str,
    ret: Returns,
    sessions: Sequence[date],
    t: date,
    long_run: LongRunConfig,
    realized: RealizedConfig = REALIZED_V1,
) -> OwnLongRun | LongVolatilityRefused:
    """V^LR over the expanding window, from the first session of ``sessions`` to
    month-end ``t`` (``lr_window_aggregate``, §6.10, §8.5): every valid excess log
    return there is, no peer, so V̄ = V^LR. ``ret`` and ``sessions`` must start at the
    proxy's first return; nothing after ``t`` is read. A window holding a stale price
    (§3.4) is refused ``stale_input``, as V̄ is."""
    if len(sessions) != ret.x.size or list(sessions) != sorted(set(sessions)):
        raise InputError(f"{code}: one return a session, sessions increasing")
    i = bisect.bisect_right(list(sessions), t) - 1
    if i < 0 or sessions[i] != t:
        raise InputError(f"{code}: month-end {t} is not a session of its returns")
    run = longest_zero_run(ret, 0, i)
    stale = (
        None
        if run <= realized.stale_run_max
        else f"{run} consecutive zero returns up to {t}, over stale_run_max = "
        f"{realized.stale_run_max}: a stale price (§3.4)"
    )
    got = own_long_run(ret.valid_x[: i + 1], sessions[: i + 1], long_run, stale)
    if isinstance(got, OwnLongRun):
        return got
    reason, detail, n, _ = got
    return LongVolatilityRefused(code, t, reason, detail, n)


def garch_long_volatility(
    code: str,
    state: ServedState,
    anchor: OwnLongRun | LongVolatilityRefused,
    config: UsCmaConfig = US_CMA_CONFIG_V1,
) -> tuple[LongVolatility, ...] | LongVolatilityRefused:
    """US equity's, an aggregate's or an ETF class's s²_Y at each Y of ``cma_horizons``
    (§8.5): V_t(h) at h = 252·Y by §6.6 from the served state, with V̄ the expanding
    anchor, and s²_Y = 252·V_t(h)/h. A fallback row's φ = 1 takes φ_d = ``phi_cap``,
    as §6.6 says. No serial correlation over years is assumed (§14)."""
    garch, _ = served_configs(config)
    source = config.long_volatility
    if state.series_code != source.source_series:
        raise InputError(
            f"{code}: long-horizon volatility reads {source.source_series}, not {state.series_code}"
        )
    if isinstance(anchor, LongVolatilityRefused):
        return anchor
    if anchor.training_end != state.origin:
        raise InputError(
            f"{code}: the anchor ends {anchor.training_end}, the served state is {state.origin}'s"
        )
    capped = persistence_capped(state.phi, garch)
    out = []
    for years in config.cma.cma_horizons:
        h = SESSIONS_PER_YEAR * years
        v = horizon_variance(state.variance_next, state.phi, state.omega, h, anchor.variance, garch)
        s2 = SESSIONS_PER_YEAR * v / h
        if not (math.isfinite(s2) and s2 > 0.0):
            raise OutputInvariantError(f"{code}: s²_{years} = {s2!r} at {state.origin}")
        out.append(
            LongVolatility(
                code,
                state.origin,
                years,
                "garch",
                s2,
                anchor.n_obs,
                f"{source.source_model}/{source.source_series}",
                anchor.variance,
                capped,
                state.fallback,
            )  # fmt: skip
        )
    return tuple(out)


def monthly_long_volatility(
    returns: ClassReturns, t: date, config: UsCmaConfig = US_CMA_CONFIG_V1
) -> tuple[LongVolatility, ...] | LongVolatilityRefused:
    """A Treasury bucket's or cash's s²_Y (§8.5): 12 × the sample variance (divisor
    n − 1) of its monthly log returns from the first through ``t``, expanding, the same
    at every Y. A month without a return is left out, never filled; fewer than
    ``cov_min_months`` returns and it is refused (``short_history``)."""
    proxy = {c.code: c.proxy for c in config.asset_classes.classes}.get(returns.code)
    if proxy is None or LONG_VOL_METHOD[proxy] != "monthly":
        raise InputError(f"{returns.code} does not take the monthly long-horizon variance")
    r = [
        float(v)
        for m, v in zip(returns.month_end, returns.r, strict=True)
        if m <= t and not math.isnan(v)
    ]
    n = len(r)
    need = config.covariance.cov_min_months
    if n < need:
        return LongVolatilityRefused(
            returns.code, t, FallbackReason.SHORT_HISTORY,
            f"{n} monthly returns up to {t}, under cov_min_months = {need}", n,
        )  # fmt: skip
    mean = math.fsum(r) / n
    s2 = _MONTHS_PER_YEAR * math.fsum((v - mean) ** 2 for v in r) / (n - 1)
    if not (math.isfinite(s2) and s2 > 0.0):
        return LongVolatilityRefused(
            returns.code, t, FallbackReason.NON_FINITE, f"the variance {s2!r} is not positive", n
        )
    return tuple(
        LongVolatility(returns.code, t, years, "monthly", s2, n, None, None, None, None)
        for years in config.cma.cma_horizons
    )


def covariance_ratio(vol: LongVolatility, cov: OriginCovariance) -> float | None:
    """§8.7's diagonal against §8.5's volatility: s²_Y over the class's annualized
    Ledoit–Wolf variance at the same origin, reported, never used to replace either.
    None when the class is not in the matrix or no matrix was made."""
    if cov.origin != vol.month_end:
        raise InputError(f"{vol.code}: a {vol.month_end} volatility and a {cov.origin} matrix")
    if cov.refused is not None or vol.code not in cov.classes:
        return None
    i = cov.classes.index(vol.code)
    return vol.variance / float(annualized(cov.monthly["lw"])[i, i])


# ---------------------------------------------------------------------------------------
# The reverse-optimization cross-check (§8.8; A5-5)
# ---------------------------------------------------------------------------------------

#: What a reverse-optimization figure is, in every output (§8.1, §8.8).
IMPLIED = "implied by the reference weights; a cross-check, never a CMA"


@dataclass(frozen=True)
class ReverseOptimization:
    """Π = δ_RO Σ̂_LW w at one origin (§8.8): the annual arithmetic excess returns that
    make the weights mean-variance optimal, over the covariance's ``classes`` in class
    order. ``weights`` are the stated ``reference`` weights of those classes,
    renormalized; ``dropped`` the stated classes the matrix does not hold (absent or
    excluded), disclosed. ``label`` says it is implied."""

    origin: date
    delta: float
    classes: tuple[str, ...]
    weights: tuple[float, ...]
    implied: tuple[float, ...]
    reference: tuple[tuple[str, float], ...]
    dropped: tuple[str, ...]
    label: str = IMPLIED

    def of(self, code: str) -> float | None:
        """Π of ``code``, or None when the matrix does not hold it."""
        return self.implied[self.classes.index(code)] if code in self.classes else None


@dataclass(frozen=True)
class ReverseOptimizationRefused:
    """No implied returns at an origin, and why; ``detail`` names the covariance's own
    refusal under ``no_covariance``."""

    origin: date
    reason: ReverseOptimizationRefusal
    detail: str


def reverse_optimization(
    cov: OriginCovariance, config: UsCmaConfig = US_CMA_CONFIG_V1
) -> ReverseOptimization | ReverseOptimizationRefused:
    """The implied returns at ``cov``'s origin from its annualized Ledoit–Wolf matrix
    (12 × the monthly one, §8.7) and the stated weights of the classes it holds,
    renormalized to one (§8.8)."""
    ro = config.reverse_optimization
    if cov.refused is not None:
        return ReverseOptimizationRefused(
            cov.origin, ReverseOptimizationRefusal.NO_COVARIANCE, cov.refused.value
        )
    stated = dict(ro.ro_reference_weights)
    unknown = [c for c in cov.classes if c not in stated]
    if unknown:
        raise InputError(f"the covariance holds classes with no stated weight: {unknown}")
    raw = [stated[c] for c in cov.classes]
    total = math.fsum(raw)
    if total <= 0.0:
        return ReverseOptimizationRefused(
            cov.origin,
            ReverseOptimizationRefusal.NO_REFERENCE_WEIGHT,
            f"the stated weights of {list(cov.classes)} sum to {total!r}",
        )
    w = np.array([x / total for x in raw], dtype=np.float64)
    pi = ro.ro_delta * (annualized(cov.monthly["lw"]) @ w)
    if not np.all(np.isfinite(pi)):
        raise OutputInvariantError(f"a non-finite implied return at {cov.origin}")
    order = [c.code for c in config.asset_classes.classes]
    dropped = tuple(sorted((c for c in stated if c not in cov.classes), key=order.index))
    return ReverseOptimization(
        cov.origin, ro.ro_delta, cov.classes, tuple(w.tolist()), tuple(pi.tolist()),
        ro.ro_reference_weights, dropped,
    )  # fmt: skip


@dataclass(frozen=True)
class ImpliedBeside:
    """One class's implied return beside its CMA at horizon Y (§8.8): Π_i, the CMA's
    own excess A_Y − A_cash where the class has a CMA (None for an ETF class, or
    without cash), and the weight it was given. Never a CMA figure."""

    code: str
    weight: float
    implied: float
    cma_excess: float | None
    label: str = IMPLIED


@dataclass(frozen=True)
class ImpliedTable:
    """The cross-check at an origin and horizon: each class's row, and the CMA's own
    implied δ = (A_equity − A_cash)/s²_equity, None when one of them is missing."""

    origin: date
    years: int
    rows: tuple[ImpliedBeside, ...]
    cma_delta: float | None
    reference: tuple[tuple[str, float], ...]
    dropped: tuple[str, ...]


def cma_implied_delta(a_equity: float, a_cash: float, s2_equity: float) -> float:
    """The risk aversion the CMAs imply (§8.8): (A_equity − A_cash)/s²_equity, with
    s²_equity equity's s²_Y (§8.5) at the same Y."""
    if not (math.isfinite(s2_equity) and s2_equity > 0.0):
        raise InputError(f"equity's s²_Y of {s2_equity!r} is not a positive variance")
    return (a_equity - a_cash) / s2_equity


def implied_beside(
    ro: ReverseOptimization,
    years: int,
    arithmetic_by_class: Mapping[str, float],
    s2_equity: float | None,
    equity: str = "us_equity",
    cash: str = "cash",
) -> ImpliedTable:
    """Π beside each class's A_Y − A_cash (§8.8). ``arithmetic_by_class``: A_Y of every
    class that has a CMA at the origin and Y, cash included. Π never replaces one."""
    a_cash = arithmetic_by_class.get(cash)
    rows = tuple(
        ImpliedBeside(
            code,
            weight,
            pi,
            None
            if a_cash is None or code not in arithmetic_by_class
            else arithmetic_by_class[code] - a_cash,
        )
        for code, weight, pi in zip(ro.classes, ro.weights, ro.implied, strict=True)
    )
    a_eq = arithmetic_by_class.get(equity)
    delta = (
        None
        if a_eq is None or a_cash is None or s2_equity is None
        else cma_implied_delta(a_eq, a_cash, s2_equity)
    )
    return ImpliedTable(ro.origin, years, rows, delta, ro.reference, ro.dropped)


# ---------------------------------------------------------------------------------------
# The trailing-history benchmark (§8.9; A5-3, norn#21)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Trailing:
    """A class's trailing history at month-end ``month_end`` over Y = ``years``: μ, 12 ×
    the mean, and s², 12 × the sample variance (divisor n − 1), of its last 12·Y monthly
    log total returns, the window's months ``first_month`` … ``month_end``. The CMAs'
    benchmark (ADR 0003): what the class did, stated in the CMAs' units."""

    code: str
    month_end: date
    years: int
    mu: float
    variance: float
    n_months: int
    first_month: date
    label: str = TRACK_RECORD

    @property
    def horizon_sessions(self) -> int:
        return SESSIONS_PER_YEAR * self.years


@dataclass(frozen=True)
class TrailingRefused:
    """No trailing history for a class at a month-end and horizon, and why."""

    code: str
    month_end: date
    years: int
    reason: TrailingRefusal
    detail: str


def trailing(returns: ClassReturns, t: date, years: int) -> Trailing | TrailingRefused:
    """The trailing-history benchmark at month-end ``t`` over ``years`` (§8.9): every one
    of the last 12·Y monthly returns up to ``t`` must exist. Fewer months since the
    class's first return is ``short_history``; a month in the window without a return is
    ``missing_month``, never filled. Nothing after ``t`` is read."""
    need = _MONTHS_PER_YEAR * years
    upto = [k for k, m in enumerate(returns.month_end) if m <= t]
    if not upto or returns.month_end[upto[-1]] != t:
        raise InputError(f"{returns.code}: {t} is not a month-end of its returns")
    have = [k for k in upto if not math.isnan(returns.r[k])]

    def refused(reason: TrailingRefusal, detail: str) -> TrailingRefused:
        return TrailingRefused(returns.code, t, years, reason, detail)

    window = upto[-need:]
    if not have or len(window) < need or window[0] < have[0]:
        n = 0 if not have else upto[-1] - have[0] + 1
        return refused(
            TrailingRefusal.SHORT_HISTORY,
            f"{n} months from the first return to {t}, under 12 × {years} = {need}",
        )
    r = [float(returns.r[k]) for k in window]
    gaps = [returns.month_end[k] for k, v in zip(window, r, strict=True) if math.isnan(v)]
    if gaps:
        return refused(
            TrailingRefusal.MISSING_MONTH,
            f"{len(gaps)} month(s) without a return in the window, the first {gaps[0]}",
        )
    mean = math.fsum(r) / need
    s2 = _MONTHS_PER_YEAR * math.fsum((v - mean) ** 2 for v in r) / (need - 1)
    if not (math.isfinite(mean) and math.isfinite(s2) and s2 > 0.0):
        raise InputError(f"{returns.code}: a trailing variance of {s2!r} at {t}")
    first = returns.month_end[window[0]]
    return Trailing(returns.code, t, years, _MONTHS_PER_YEAR * mean, s2, need, first)
