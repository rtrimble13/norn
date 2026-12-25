"""The asset classes and their proxies (methodology §8.1, §8.3, §8.4; ADR 0004 decisions
8-9; A5-2, norn#20).

Hand-worked: the curve's interpolation and its as-of rule; a par bond's month, at an
unchanged yield (exactly a month's carry) and after a rise; when a class is present.
Then every class over the golden fixture: one series per class from its proxy, cash and
equity checked against their inputs, and each absent class listed with its reason.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pyarrow as pa
import pytest

from golden import READS_DIR
from norn import aggregates as A
from norn.cma import (
    AssetClassReturns,
    Curve,
    Listing,
    asset_class_returns,
    class_state,
    curve_as_of,
    par_bond_log_return,
    treasury_returns,
)
from norn.data import FixtureSource
from norn.errors import ClassAbsence, InputError, RealizedRefusal
from norn.model import ASSET_CLASSES_V1, AssetClass
from norn.walkforward import Calendar

CFG = ASSET_CLASSES_V1
ME = date(2024, 6, 28)


def _weekdays(start: date, end: date) -> tuple[date, ...]:
    days = (start + timedelta(days=k) for k in range((end - start).days + 1))
    return tuple(d for d in days if d.weekday() < 5)


def _curve(*tenors: tuple[int, float], observed: date = ME - timedelta(days=1)) -> Curve:
    return Curve(ME, observed, tuple(sorted(tenors)))


# ---------------------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------------------


def test_the_classes_are_adr_0004s_with_the_etfs_confirmed_through_duk() -> None:
    """§8.1: equity, three Treasury buckets at 2, 5 and 20 years, cash, and nine ETF
    classes by security_id, confirmed on 2026-12-13 (AGG and MUB on
    2026-12-25). Warm-up 504 sessions (two years)."""
    by_code = {c.code: c for c in CFG.classes}
    assert by_code["us_equity"].proxy == "market_aggregate"
    assert by_code["cash"].proxy == "dtb3"
    assert CFG.treasury_key_maturities == (2, 5, 20)
    etfs = {c.ticker: c.security_id for c in CFG.classes if c.proxy == "etf"}
    assert etfs == {
        "EFA": 15973,
        "EEM": 16016,
        "LQD": 16013,
        "HYG": 16052,
        "TIP": 16068,
        "IYR": 16231,
        "DBC": 16418,
        "AGG": 15941,
        "MUB": 15994,
    }
    assert (CFG.class_warmup_sessions, CFG.curve_max_age_days) == (504, 7)


@pytest.mark.parametrize(
    "make",
    [
        lambda: AssetClass("x", "X", "etf", None, 5, None),  # an ETF names its ticker
        lambda: AssetClass("x", "X", "treasury_curve"),  # a bucket names its maturity
        lambda: AssetClass("x", "X", "treasury_curve", 1),  # M − 1 must exist
        lambda: AssetClass("x", "X", "dtb3", 5),
        lambda: AssetClass("X!", "X", "dtb3"),
        lambda: replace(CFG, classes=CFG.classes[1:]),  # no market aggregate
        lambda: replace(CFG, classes=(*CFG.classes, CFG.classes[0])),
        lambda: replace(CFG, classes=(*CFG.classes, replace(CFG.classes[-1], code="dup"))),
        lambda: replace(CFG, class_warmup_sessions=0),
    ],
)
def test_a_configuration_that_cannot_be_served_is_refused(make: object) -> None:
    with pytest.raises(ValueError, match="AssetClass"):
        make()  # type: ignore[operator]


# ---------------------------------------------------------------------------------------
# The curve (§8.3)
# ---------------------------------------------------------------------------------------


def test_yields_are_linear_in_maturity_between_the_tenors_present() -> None:
    """1y 4.0%, 2y 4.6%, 5y 5.2%: 1.5 years is 4.3%; 1 11/12 years is 4.6% − 0.05% =
    4.55%; 4 years is 4.6% + 2/3 · 0.6% = 5.0%; nothing below 1 or above 5 years."""
    c = _curve((12, 0.040), (24, 0.046), (60, 0.052))
    assert c.yield_at(1.5) == pytest.approx(0.043, rel=1e-14)
    assert c.yield_at(2 - 1 / 12) == pytest.approx(0.0455, rel=1e-13)
    assert c.yield_at(4) == pytest.approx(0.050, rel=1e-14)
    assert c.yield_at(2) == 0.046
    assert c.yield_at(0.5) is None and c.yield_at(5.5) is None


def _read(rows: list[tuple[date, int, float | None, date]]) -> pa.Table:
    return pa.Table.from_pylist(
        [{"date": d, "tenor_months": m, "value": v, "vintage_date": vin} for d, m, v, vin in rows],
        schema=pa.schema(
            [
                ("date", pa.date32()),
                ("tenor_months", pa.int32()),
                ("value", pa.float64()),
                ("vintage_date", pa.date32()),
            ]
        ),
    )


def test_the_curve_as_known_at_t_is_the_latest_observation_and_not_too_old() -> None:
    """At the close of Friday 2024-06-28 the latest observation is Thursday's (FRED
    publishes a day late); percent becomes decimal. Eight days old is no curve."""
    thu, wed = date(2024, 6, 27), date(2024, 6, 26)
    table = _read([(wed, 24, 4.70, thu), (thu, 24, 4.71, ME), (thu, 60, 4.30, ME)])
    c = curve_as_of(table, ME, CFG)
    assert c is not None and c.observed == thu
    assert c.tenors == ((24, 0.0471), (60, 0.043))
    assert curve_as_of(table, ME + timedelta(days=6), CFG) is not None  # 7 days old
    assert curve_as_of(table, ME + timedelta(days=7), CFG) is None  # 8 days old
    assert curve_as_of(_read([]), ME, CFG) is None
    with pytest.raises(InputError, match="not read as of the origin"):
        curve_as_of(_read([(thu, 24, 4.71, ME + timedelta(days=1))]), ME, CFG)


# ---------------------------------------------------------------------------------------
# A par bond's month (§8.3)
# ---------------------------------------------------------------------------------------


def test_a_par_bond_at_an_unchanged_yield_earns_a_months_carry() -> None:
    """Bought at par at y and repriced a month later at y, its dirty price is
    (1 + y/2)^(1/6): a sixth of a semiannual period's growth, accrued coupon included."""
    for m, y in ((2, 0.046), (5, 0.03), (20, 0.051)):
        assert par_bond_log_return(y, y, m) == pytest.approx(math.log1p(y / 2) / 6, rel=1e-11)


def test_a_par_bond_after_a_rise_in_yield_by_hand() -> None:
    """A 2-year 4% par bond repriced at 5%: 2T = 3 5/6 periods, v = 1/1.025, four coupons
    of 0.02 at 3 5/6, 2 5/6, 1 5/6 and 5/6 periods and the principal at 3 5/6. The price
    is 0.98479…: about a month's carry (+0.33%) less 1.9 years of duration × 1% (−1.8%)."""
    v = 1 / 1.025
    price = 0.02 * (v ** (23 / 6) + v ** (17 / 6) + v ** (11 / 6) + v ** (5 / 6)) + v ** (23 / 6)
    got = par_bond_log_return(0.04, 0.05, 2)
    assert got == pytest.approx(math.log(price), rel=1e-12)
    assert 0.984 < math.exp(got) < 0.986


def test_a_bucket_month_needs_both_curves() -> None:
    """The coupon is y_M at the month before; the price is at y_{M−1/12} this month. A
    month without either curve is curve_missing, never zero."""
    ends = (date(2024, 4, 30), date(2024, 5, 31), ME)
    flat = _curve((12, 0.05), (24, 0.05))
    got = treasury_returns("ust_short", 2, ends, {ends[0]: flat, ends[1]: None, ME: flat})
    assert got.month_end == ends[1:]
    assert got.reason == (ClassAbsence.CURVE_MISSING.value, ClassAbsence.CURVE_MISSING.value)
    assert np.isnan(got.r).all()
    ok = treasury_returns("ust_short", 2, ends, dict.fromkeys(ends, flat))
    assert ok.reason == (None, None)
    assert ok.r == pytest.approx([math.log1p(0.025) / 6] * 2, rel=1e-11)


# ---------------------------------------------------------------------------------------
# When a class is present (ADR 0004 decision 9)
# ---------------------------------------------------------------------------------------

CAL = Calendar(_weekdays(date(2020, 1, 1), date(2025, 12, 31)), date(2025, 12, 31))
EFA = next(c for c in CFG.classes if c.ticker == "EFA")


def _state(c: AssetClass, listing: Listing | None = None, **kw: object) -> ClassAbsence | None:
    curve = kw.get("curve", _curve((12, 0.04), (240, 0.05)))
    rate = kw.get("rate", 5.0)
    got = class_state(c, ME, CAL, listing, curve, rate, CFG)  # type: ignore[arg-type]
    return got.reason


def test_an_etf_class_enters_504_sessions_after_its_first_bar_and_leaves_on_delisting() -> None:
    at = CAL.index(ME)
    assert _state(EFA, None) is ClassAbsence.NOT_LISTED
    assert _state(EFA, Listing(ME + timedelta(days=3), None)) is ClassAbsence.NOT_LISTED
    assert _state(EFA, Listing(CAL.sessions[at - 503], None)) is ClassAbsence.WARM_UP
    assert _state(EFA, Listing(CAL.sessions[at - 504], None)) is None
    old = CAL.sessions[at - 1000]
    assert _state(EFA, Listing(old, ME)) is ClassAbsence.DELISTED
    assert _state(EFA, Listing(old, ME + timedelta(days=1))) is None  # not yet known


def test_cash_needs_a_rate_and_a_bucket_needs_y_m_and_y_m_minus_1() -> None:
    cash = next(c for c in CFG.classes if c.proxy == "dtb3")
    short, long_ = (next(c for c in CFG.classes if c.maturity_years == m) for m in (2, 20))
    assert _state(cash, rate=None) is ClassAbsence.RATE_MISSING
    assert _state(cash) is None
    assert _state(short, curve=None) is ClassAbsence.CURVE_MISSING
    assert _state(short, curve=_curve((24, 0.04), (360, 0.05))) is ClassAbsence.CURVE_MISSING
    assert _state(long_, curve=_curve((12, 0.04), (120, 0.05))) is ClassAbsence.CURVE_MISSING
    assert _state(long_) is None and _state(short) is None
    equity = next(c for c in CFG.classes if c.proxy == "market_aggregate")
    assert _state(equity, curve=None, rate=None) is None


# ---------------------------------------------------------------------------------------
# Every class over the golden fixture
# ---------------------------------------------------------------------------------------

#: The fixture's proxies: 1046 an international equity ETF, 1042 a bond ETF, 1043 an
#: ETF that closes (last bar 2024-09-30, delisting known 2024-10-01).
FIXTURE = replace(
    CFG,
    classes=(
        *CFG.classes[:5],
        AssetClass("intl_developed", "International developed equity", "etf", None, 1046, "INTL"),
        AssetClass("ig_credit", "US investment-grade credit", "etf", None, 1042, "BOND"),
        AssetClass("reits", "US REITs", "etf", None, 1043, "SHUT"),
    ),
)
START, END = date(2023, 11, 1), date(2024, 11, 29)


@pytest.fixture(scope="module")
def got() -> AssetClassReturns:
    source = FixtureSource(READS_DIR)
    return asset_class_returns(source, START, END, FIXTURE)


def test_every_class_has_a_row_at_every_month_end(got: AssetClassReturns) -> None:
    month_ends = sorted(set(got.returns["month_end"].to_pylist()))
    assert month_ends[0] == date(2023, 11, 30) and month_ends[-1] == date(2024, 11, 29)
    assert len(month_ends) == 13
    assert got.returns.num_rows == 13 * len(FIXTURE.classes)
    assert got.presence.num_rows == 13 * len(FIXTURE.classes)
    for c in FIXTURE.classes:
        assert got.series(c.code).month_end == tuple(month_ends)


def test_cash_is_the_months_sum_of_rho(got: AssetClassReturns) -> None:
    rates = FixtureSource(READS_DIR).rates(date(2024, 3, 1), date(2024, 3, 31)).table
    expected = math.fsum(math.log1p(v) for v in rates["rf_return"].to_pylist())
    cash = got.series("cash")
    k = cash.month_end.index(date(2024, 3, 28))
    assert cash.reason[k] is None
    assert cash.r[k] == pytest.approx(expected, rel=1e-13)


def test_equity_is_the_market_aggregates_month(got: AssetClassReturns) -> None:
    source = FixtureSource(READS_DIR)
    agg = A.aggregates(source, date(2023, 9, 1), END)
    total = agg.total_returns(A.MARKET)
    march = [i for i, d in enumerate(agg.sessions) if (d.year, d.month) == (2024, 3)]
    expected = math.fsum(math.log1p(total[i]) for i in march)
    eq = got.series("us_equity")
    k = eq.month_end.index(date(2024, 3, 28))
    assert eq.r[k] == pytest.approx(expected, rel=1e-13)


def test_the_buckets_have_returns_and_a_long_bucket_moves_more(got: AssetClassReturns) -> None:
    short, long_ = got.series("ust_short"), got.series("ust_long")
    assert all(r is None for r in short.reason) and all(r is None for r in long_.reason)
    assert np.isfinite(short.r).all() and np.isfinite(long_.r).all()
    assert np.std(long_.r) > 2 * np.std(short.r)
    assert np.abs(short.r).max() < 0.05


def test_absent_classes_are_listed_with_their_reasons(got: AssetClassReturns) -> None:
    """The fixture's ETFs list on 2022-01-03: 2023-12-29 is 500 sessions later, still in
    warm-up, so they enter at the January 2024 month-end. The closing ETF is delisted
    from October 2024; its month of October has no bar and is missing, never zero."""
    assert got.absent(date(2023, 11, 30)) == [
        ("intl_developed", "warm_up"),
        ("ig_credit", "warm_up"),
        ("reits", "warm_up"),
    ]
    assert got.absent(date(2024, 9, 30)) == []
    assert got.absent(date(2024, 10, 31)) == [("reits", "delisted")]
    shut = got.series("reits")
    k = shut.month_end.index(date(2024, 10, 31))
    assert np.isnan(shut.r[k]) and shut.reason[k] == RealizedRefusal.RETURN_MISSING.value
    first_in = min(
        r["origin"]
        for r in got.presence.to_pylist()
        if r["asset_class"] == "ig_credit" and r["present"]
    )
    assert got.absent(date(2023, 12, 29))[0] == ("intl_developed", "warm_up")
    assert first_in == date(2024, 1, 31)


def test_the_curve_is_read_as_of_each_month_end(got: AssetClassReturns) -> None:
    """One read a month-end, as of it: the thirteen in the range and the two before."""
    reads = [b["args"] for b in got.lineage if b["read"] == "panel_treasury_rates"]
    assert len(reads) == 15
    assert all(a["as_of"] == a["end_date"] for a in reads)
    assert reads[0]["as_of"] == "2023-09-29" and reads[-1]["as_of"] == "2024-11-29"
