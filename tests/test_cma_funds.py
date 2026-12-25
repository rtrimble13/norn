"""The CMAs of the classes held through an ETF (methodology §8.11).

Hand-worked: a fund's payout yield across a split and a payout; foreign equity's sum of
logs and its band; TIPS on a real curve; core bonds' spread over the Treasury average of
the corporate yield's month; municipal bonds before tax; commodities' arithmetic
assumption. Then which vintage is read as of t, every refusal, and a run's rows over the
golden fixture.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from golden import FIRST_ORIGIN, LAST_ORIGIN, READS_DIR, golden_cma_model
from norn import cma as C
from norn import cma_run as CR
from norn.data import FixtureSource
from norn.errors import CmaRefusal, InputError
from norn.model import (
    CMA_V1,
    FUND_CMA_V1,
    CashExcessCma,
    FundCmaConfig,
    PayoutGrowthCma,
    RealYieldCma,
    UsCmaConfig,
)

T = date(2024, 6, 28)
PI = 0.025
SHORT = CmaRefusal.PAYOUT_HISTORY_SHORT
REAL, CREDIT = FUND_CMA_V1.real_yield, FUND_CMA_V1.credit_spread
RATIO, EXCESS = FUND_CMA_V1.yield_ratio, FUND_CMA_V1.cash_excess
assert REAL is not None and CREDIT is not None and RATIO is not None and EXCESS is not None


def _curve(**tenors: float) -> C.Curve:
    """A curve from ``y5=0.04``-style tenors in years."""
    return C.Curve(T, T, tuple(sorted((12 * int(k[1:]), v) for k, v in tenors.items())))


def _duration(y: float, m: int) -> float:
    """D of a par bond by summing its cash flows, not the closed form."""
    v = 1.0 / (1.0 + y / 2.0)
    flows = [(k / 2.0, (y / 2.0) + (1.0 if k == 2 * m else 0.0)) for k in range(1, 2 * m + 1)]
    return sum(t * cf * v ** (2.0 * t) for t, cf in flows) / (1.0 + y / 2.0)


# -- Foreign equity: the payout yield and growth -------------------------------------------


def test_a_payout_yield_is_what_the_total_return_holds_beyond_the_price() -> None:
    """Four bars after the first: 100, 101 with 2.00 paid, a 2-for-1 split at 50, 52 with
    0.60 paid. In the last bar's shares the payouts are 1.00 and 0.60: 1.60 over one
    year on a close of 52."""
    close = [100.0, 101.0, 50.0, 52.0]
    split = [2.0, 2.0, 1.0, 1.0]  # the volume factor: two of today's shares each
    # fafnir's total return: a payout comes off the close before its ex-date.
    returns = [None, 101.0 / 98.0 - 1.0, 100.0 / 101.0 - 1.0, 52.0 / 49.4 - 1.0]
    assert C.payout_yield(close, split, returns, 1) == pytest.approx(1.60 / 52.0, rel=1e-12)
    assert C.payout_yield(close, split, returns, 2) == pytest.approx(0.80 / 52.0, rel=1e-12)


def test_a_payout_yield_is_refused_not_filled() -> None:
    assert C.payout_yield([10.0, 10.0], [1.0, 1.0], [None, None], 1) is SHORT
    assert C.payout_yield([10.0], [1.0], [0.0], 1) is SHORT
    # Nothing paid is a payout of zero, a rounding error below it too.
    assert C.payout_yield([10.0, 11.0], [1.0, 1.0], [None, 0.1 - 1e-12], 1) == 0.0
    # A return below the price's own rise: the two disagree.
    got = C.payout_yield([10.0, 11.0], [1.0, 1.0], [None, 0.05], 1)
    assert got is CmaRefusal.PAYOUT_NEGATIVE


def test_foreign_equity_is_payout_growth_and_inflation_with_no_valuation_term() -> None:
    spec = PayoutGrowthCma("intl_developed", 0.015)
    figures = C.payout_cma(spec, 0.03)
    assert [f.years for f in figures] == [3, 5, 10]
    want = math.log(1.03) + math.log(1.015) + math.log(1.025)
    for f in figures:
        assert f.mu == pytest.approx(want, abs=1e-15)
        assert (f.method, f.variant) == ("payout_growth", "ex_valuation")
        # duk reads the two assumptions by these names.
        assert dict(f.assumptions) == {"inflation": PI, "real_growth": 0.015}
    band = C.payout_band(spec, 0.03, 10)
    assert band.low == pytest.approx(1.03 * 1.005 * 1.015 - 1.0, abs=1e-12)
    assert band.high == pytest.approx(1.03 * 1.025 * 1.035 - 1.0, abs=1e-12)
    assert (band.low_setting[2], band.high_setting[2]) == ("none", "none")


# -- TIPS ------------------------------------------------------------------------------------


def test_tips_are_the_real_yield_its_rolldown_and_inflation() -> None:
    figures = C.real_yield_cma(REAL, _curve(y5=0.020, y7=0.024))
    # y_6 is halfway: 2.2%, so the roll-down is D_7(2.4%) times 0.2%.
    want = 2.0 * math.log(1.012) + _duration(0.024, 7) * 0.002 + math.log(1.025)
    assert figures[-1].mu == pytest.approx(want, abs=1e-12)
    assert dict(figures[-1].assumptions) == {"inflation": PI}
    negative = C.real_yield_cma(REAL, _curve(y5=-0.012, y7=-0.010))  # as in 2021
    assert negative[0].mu == pytest.approx(
        2.0 * math.log(0.995) + _duration(-0.010, 7) * 0.001 + math.log(1.025), abs=1e-12
    )


# -- Core and municipal bonds ----------------------------------------------------------------


def test_core_bonds_earn_a_share_of_the_corporate_spread_of_its_month() -> None:
    """Treasuries 4.0% at five years and 4.2% at seven now; corporates averaged 5.2% in a
    month when the 7-year Treasury averaged 4.4%: half of 0.8% is added at M and M − 1."""
    corporate = C.YieldValue(date(2024, 5, 1), date(2024, 5, 31), 0.052)
    figures = C.credit_spread_cma(CREDIT, _curve(y5=0.040, y7=0.042), corporate, 0.044)
    assert figures is not None
    want = 2.0 * math.log(1.0 + 0.046 / 2.0) + _duration(0.046, 7) * 0.001
    assert figures[-1].mu == pytest.approx(want, abs=1e-12)
    parts = dict(figures[-1].components)
    assert parts["corporate_spread"] == pytest.approx(0.008, abs=1e-15)
    assert parts["spread_earned"] == pytest.approx(0.004, abs=1e-15)
    assert "no default loss" in figures[-1].label


def test_municipal_bonds_are_a_ratio_of_treasuries_before_tax() -> None:
    figures = C.yield_ratio_cma(RATIO, _curve(y5=0.040, y7=0.042))
    assert figures is not None
    want = 2.0 * math.log(1.0 + 0.0315 / 2.0) + _duration(0.0315, 7) * 0.75 * 0.001
    assert figures[-1].mu == pytest.approx(want, abs=1e-12)
    assert "tax-exempt income, not grossed up" in figures[-1].label


def test_a_curve_that_does_not_reach_the_maturity_makes_no_figure() -> None:
    corporate = C.YieldValue(date(2024, 5, 1), date(2024, 5, 31), 0.052)
    short = _curve(y2=0.04, y5=0.04)
    assert C.credit_spread_cma(CREDIT, short, corporate, 0.044) is None
    assert C.yield_ratio_cma(RATIO, short) is None


# -- Commodities -----------------------------------------------------------------------------


def test_commodities_arithmetic_return_is_cash_plus_the_stated_excess() -> None:
    cash = C.cash_cma(5.0, None)[-1]
    got = C.cash_excess_cma(CashExcessCma("commodities", 0.01), cash, 0.0001, 0.04)
    a_cash, a = C.arithmetic(cash.mu, 0.0001), C.arithmetic(got.mu, 0.04)
    assert 1.0 + a == pytest.approx((1.0 + a_cash) * 1.01, abs=1e-14)
    assert C.geometric(got.mu) < a
    even = C.cash_excess_cma(EXCESS, cash, 0.0001, 0.04)  # version 1's excess is zero
    assert C.arithmetic(even.mu, 0.04) == pytest.approx(a_cash, abs=1e-14)


# -- What is known at t ----------------------------------------------------------------------


def _yields(*rows: tuple[str, date, date, date, float | None]) -> pa.Table:
    names = ("code", "obs_date", "period_end", "available_on", "value")
    return pa.table(
        {
            **{n: [r[i] for r in rows] for i, n in enumerate(names)},
            "realtime_start": [r[3] for r in rows],
        }
    )


def test_an_observation_is_read_at_its_latest_vintage_known_before_t() -> None:
    day = date(2024, 6, 20)
    first = ("DFII5", day, day, day + timedelta(days=1), 2.10)
    revised = ("DFII5", day, day, day + timedelta(days=4), 2.15)
    withdrawn = ("DFII7", day, day, day + timedelta(days=1), None)
    known = C.yields_known(_yields(revised, first, withdrawn), T)
    assert known == {"DFII5": {day: C.YieldValue(day, day, pytest.approx(0.0215))}}
    with pytest.raises(InputError, match="was not read as of the origin"):
        C.yields_known(_yields(("DFII5", day, day, T, 2.1)), T)


def test_the_real_curve_is_the_latest_day_with_every_tenor_and_not_too_old() -> None:
    def value(day: date) -> C.YieldValue:
        return C.YieldValue(day, day, 0.02)

    a, b = date(2024, 6, 26), date(2024, 6, 27)
    known = {"DFII5": {a: value(a), b: value(b)}, "DFII7": {a: value(a)}}
    curve = C.real_curve(known, T, REAL)
    assert curve is not None and curve.observed == a
    assert C.real_curve(known, a + timedelta(days=14), REAL) is not None
    assert C.real_curve(known, a + timedelta(days=15), REAL) is None
    assert C.real_curve({"DFII5": known["DFII5"]}, T, REAL) is None


def test_the_corporate_yield_is_the_latest_months_and_not_too_old() -> None:
    may = C.YieldValue(date(2024, 5, 1), date(2024, 5, 31), 0.05)
    april = C.YieldValue(date(2024, 4, 1), date(2024, 4, 30), 0.06)
    known = {"HQMCB7YR": {april.observed: april, may.observed: may}}
    assert C.corporate_yield(known, T, CREDIT) == may
    assert C.corporate_yield(known, may.period_end + timedelta(days=120), CREDIT) == may
    assert C.corporate_yield(known, may.period_end + timedelta(days=121), CREDIT) is None
    assert C.corporate_yield({}, T, CREDIT) is None


def test_the_treasury_average_is_over_the_days_of_the_month() -> None:
    def rows(day: date, five: float | None, ten: float | None) -> list[dict[str, Any]]:
        return [
            {"date": day, "tenor_months": 60, "value": five},
            {"date": day, "tenor_months": 120, "value": ten},
        ]

    schema = pa.schema(
        [("date", pa.date32()), ("tenor_months", pa.int32()), ("value", pa.float64())]
    )
    full = rows(date(2024, 5, 1), 4.0, 5.0) + rows(date(2024, 5, 2), 4.2, 5.2)
    holiday = rows(date(2024, 5, 3), None, None)
    table = pa.Table.from_pylist(full + holiday, schema=schema)
    # y_7 is 4.4% and 4.6%.
    assert C.month_average_yield(table, T, 7) == pytest.approx(0.045, abs=1e-12)
    assert C.month_average_yield(table.slice(0, 0), T, 7) is None
    gap = pa.Table.from_pylist(full + rows(date(2024, 5, 3), 4.0, None), schema=schema)
    assert C.month_average_yield(gap, T, 7) is None


# -- The configuration -----------------------------------------------------------------------


def test_the_configuration_refuses_what_it_cannot_mean() -> None:
    with pytest.raises(ValueError, match="one CMA method"):
        replace(FUND_CMA_V1, cash_excess=CashExcessCma("tips", 0.0))
    with pytest.raises(ValueError, match="span"):
        RealYieldCma("tips", 7, (("DFII5", 60), ("DFII10", 72)), 14)
    with pytest.raises(ValueError, match="whole years"):
        replace(FUND_CMA_V1, payout_window_months=30)
    base = golden_cma_model().config
    assert isinstance(base, UsCmaConfig)
    with pytest.raises(ValueError, match="not ETF classes"):
        replace(base, fund_cma=replace(base.fund_cma, cash_excess=CashExcessCma("cash", 0.0)))


# -- A run over the golden fixture -----------------------------------------------------------


@pytest.fixture(scope="module")
def full() -> CR.Computed:
    config = golden_cma_model().config
    assert isinstance(config, UsCmaConfig)
    source = FixtureSource(READS_DIR)
    return CR.compute_tables(source, config, FIRST_ORIGIN, LAST_ORIGIN, live=False)


def _values(got: CR.Computed, code: str, series: str, day: date, years: int = 10) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in got.made.tables["cma"].to_pylist():
        key = (r["asset_class_code"], r["series_code"], r["origin_date"], r["horizon_sessions"])
        if key == (code, series, day, 252 * years):
            out[r["statistic"]] = r["value"]
            out["notes"] = json.loads(r["assumptions"])
    return out


def test_a_run_gives_each_class_its_one_figure(full: CR.Computed) -> None:
    want = {
        "intl_developed": CR.PAYOUT_GROWTH,
        "emerging": CR.PAYOUT_GROWTH,
        "us_core_bonds": CR.CREDIT_SPREAD,
        "tips": CR.REAL_YIELD,
        "commodities": CR.CASH_EXCESS,
    }
    for code, series in want.items():
        assert {"exp_return_geo", "exp_return_arith", "volatility"} <= set(
            _values(full, code, series, T)
        ), code
    made = {
        (r["asset_class_code"], r["series_code"])
        for r in full.made.tables["cma"].to_pylist()
        if r["series_code"].startswith("ac_cma_") and r["series_code"] != CR.TRAILING
    }
    assert {m for m in made if m[0] in want} == set(want.items())
    assert not [m for m in made if m[0] == "reits"]  # no section names it: no CMA
    # 1046 pays nothing: its return is growth and inflation alone.
    none_paid = _values(full, "intl_developed", CR.PAYOUT_GROWTH, T)
    assert none_paid["exp_return_geo"] == pytest.approx(1.015 * 1.025 - 1.0, abs=1e-9)
    # Commodities' arithmetic return is cash's (§8.11), at every horizon.
    for y in CMA_V1.cma_horizons:
        a = _values(full, "commodities", CR.CASH_EXCESS, T, y)["exp_return_arith"]
        b = _values(full, "cash", CR.CASH, T, y)["exp_return_arith"]
        assert a == pytest.approx(b, abs=1e-12)


def test_the_payout_yield_is_the_funds_dividends_over_its_close(full: CR.Computed) -> None:
    """1041 pays quarterly: the run's payout yield against the declared dividends the
    fixture's seed holds, over the 24 months to T."""
    actions = pq.read_table(READS_DIR.parent / "seed" / "corporate_actions.parquet").to_pylist()
    paid = math.fsum(
        a["dividend_amount"]
        for a in actions
        if a["security_id"] == 1041
        and a["action_type"] == "dividend"
        and date(2022, 7, 1) <= a["ex_date"] <= T
    )
    bars = FixtureSource(READS_DIR).prices(T, T, [1041]).table
    notes = _values(full, "emerging", CR.PAYOUT_GROWTH, T)["notes"]
    parts = {c["name"]: c["value"] for c in notes["components"]}
    want = paid / 2.0 / bars["close_raw"][0].as_py()
    assert math.expm1(parts["payout_yield"]) == pytest.approx(want, rel=1e-9)


def test_a_missing_input_is_refused_and_counted_never_filled(full: CR.Computed) -> None:
    config = golden_cma_model().config
    assert isinstance(config, UsCmaConfig)
    source = FixtureSource(READS_DIR)

    class NoYields(FixtureSource):
        def yields(self, *args: Any, **kwargs: Any) -> Any:
            read = super().yields(*args, **kwargs)
            return replace(read, table=read.table.slice(0, 0))

    # Three years of payouts are not in the fixture at T: it begins in 2022-01.
    funds: FundCmaConfig = replace(config.fund_cma, payout_window_months=36)
    inputs = C.fund_inputs(NoYields(READS_DIR), [T], replace(config, fund_cma=funds))
    assert inputs.payout == {("intl_developed", T): SHORT, ("emerging", T): SHORT}
    assert inputs.real == {T: None} and inputs.corporate == {T: None}
    out = CR._Tables()
    codes = ["intl_developed", "emerging", "us_core_bonds", "tips", "commodities"]
    assert CR._fund_figures(T, codes, inputs, None, {}, {}, config, out) == []
    assert out.refused == {
        "payout_history_short": 6,
        "real_yield_missing": 3,
        "corporate_yield_missing": 3,
        "cash_missing": 3,
    }
    # Commodities with cash but no variance of their own have no figure either.
    out = CR._Tables()
    cash = {f.years: f for f in C.cash_cma(5.0, None)}
    assert CR._fund_figures(T, ["commodities"], inputs, None, cash, {}, config, out) == []
    assert out.refused == {"no_volatility": 3}
    # Every read is in the lineage: the prices, and a yields read and a month's curve.
    got = C.fund_inputs(source, [T], config)
    assert [block["read"] for block in got.lineage] == [
        "panel_prices",
        "panel_indicator_vintages",
        "panel_treasury_rates",
    ]
