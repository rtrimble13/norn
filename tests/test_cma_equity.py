"""US equity's building blocks from the statements (A5-3, norn#21; methodology §8.2).

What could silently give a wrong number: a version read before it was known or after
it was superseded, a TTM that fills a missing quarter or sums a stale or foreign one, a
block whose numerator and denominator cover different members, and EY10 or EY* built
from the wrong months or scaled by the wrong index.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import date

import pytest

from golden import READS_DIR
from norn.cma import (
    Block,
    EquityMonth,
    StatementValue,
    block,
    equity_blocks,
    equity_months,
    in_force,
    months_before,
    ttm,
)
from norn.data import FixtureSource
from norn.errors import CmaRefusal, InputError, TtmExclusion
from norn.model import CMA_V1

T = date(2024, 6, 28)


def q(
    fiscal: date,
    value: float | None,
    known: date,
    *,
    version: int = 1,
    known_to: date | None = None,
    currency: str = "USD",
    period: str = "quarter",
) -> StatementValue:
    return StatementValue(period, fiscal, value, version, known, known_to, currency)


FOUR = [
    q(date(2023, 6, 30), 10.0, date(2023, 8, 5)),
    q(date(2023, 9, 30), 11.0, date(2023, 11, 5)),
    q(date(2023, 12, 31), 12.0, date(2024, 2, 20)),
    q(date(2024, 3, 31), 13.0, date(2024, 5, 5)),
]


# -- What is in force, and the TTM rule ---------------------------------------------------


def test_the_version_in_force_is_the_latest_known_and_not_superseded() -> None:
    first = q(date(2024, 3, 31), 13.0, date(2024, 5, 5), known_to=date(2024, 6, 10))
    restated = q(date(2024, 3, 31), 15.0, date(2024, 6, 10), version=2)
    assert in_force([first, restated], date(2024, 6, 9))[("quarter", date(2024, 3, 31))] is first
    assert in_force([first, restated], T)[("quarter", date(2024, 3, 31))] is restated
    assert in_force([first, restated], date(2024, 5, 4)) == {}
    # On the same knowledge date, the higher version.
    tie = q(date(2024, 3, 31), 14.0, date(2024, 5, 5), version=3)
    assert in_force([first, tie], date(2024, 5, 6))[("quarter", date(2024, 3, 31))] is tie


def test_four_contiguous_quarters_are_summed() -> None:
    assert ttm(FOUR, T) == (46.0, date(2024, 3, 31))


def test_a_quarter_not_yet_known_leaves_the_four_before() -> None:
    earlier = [q(date(2023, 3, 31), 9.0, date(2023, 5, 5)), *FOUR]
    assert ttm(earlier, date(2024, 5, 4)) == (42.0, date(2023, 12, 31))


def test_a_missing_quarter_is_never_filled() -> None:
    gap = [FOUR[0], FOUR[1], FOUR[3], q(date(2023, 3, 31), 9.0, date(2023, 5, 5))]
    assert ttm(gap, T) is TtmExclusion.NO_TTM
    null = [*FOUR[:3], q(date(2024, 3, 31), None, date(2024, 5, 5))]
    assert ttm(null, T) is TtmExclusion.NO_TTM


def test_a_later_fiscal_year_wins_and_an_earlier_one_stands_in() -> None:
    year = q(date(2024, 3, 31), 50.0, date(2024, 6, 1), period="annual")
    later = q(date(2024, 6, 30), 60.0, date(2024, 6, 20), period="annual")
    assert ttm([*FOUR, year], T) == (46.0, date(2024, 3, 31))  # same end: the quarters
    assert ttm([*FOUR, later], T) == (60.0, date(2024, 6, 30))
    gap = [FOUR[0], FOUR[1], FOUR[3], year]
    assert ttm(gap, T) == (50.0, date(2024, 3, 31))


def test_a_ttm_in_another_currency_or_too_old_is_excluded() -> None:
    foreign = [*FOUR[:3], dataclasses.replace(FOUR[3], currency="EUR")]
    assert ttm(foreign, T) is TtmExclusion.NON_USD
    # The latest quarter ends 2024-03-31: 15 months later is 2025-06-30.
    assert ttm(FOUR, date(2025, 6, 30)) == (46.0, date(2024, 3, 31))
    assert ttm(FOUR, date(2025, 7, 1)) is TtmExclusion.STALE


def test_months_before_lands_on_the_months_last_day_when_it_must() -> None:
    assert months_before(date(2024, 3, 31), 1) == date(2024, 2, 29)
    assert months_before(date(2025, 6, 30), 15) == date(2024, 3, 30)
    assert months_before(date(2024, 1, 15), 13) == date(2022, 12, 15)


# -- A block ------------------------------------------------------------------------------


def test_a_block_is_minus_the_outflow_over_the_same_members_cap() -> None:
    caps = {1: 600.0, 2: 300.0, 3: 100.0}
    values = {1: (-12.0, T), 2: (-3.0, T), 3: TtmExclusion.NON_USD}
    b = block("dividend_yield", values, caps)
    assert b.value == pytest.approx(15.0 / 900.0, rel=1e-15)  # not over 1,000
    assert b.coverage == pytest.approx(0.9, rel=1e-15)
    assert (b.members, b.with_value, b.refused) == (3, 2, None)
    assert dict(b.excluded) == {"no_ttm": 0, "non_usd": 1, "ttm_stale": 0}
    earnings = block("earnings_yield", {1: (30.0, T), 2: (-6.0, T), 3: (1.0, T)}, caps)
    assert earnings.value == pytest.approx(25.0 / 1000.0, rel=1e-15)


def test_a_block_from_too_little_of_the_cap_is_refused() -> None:
    caps = {1: 600.0, 2: 300.0, 3: 100.0 + 1e-9}
    b = block("net_buyback_yield", {1: (-5.0, T), 2: (2.0, T)}, caps)
    assert b.value is None and b.refused is CmaRefusal.CAP_COVERAGE
    assert dict(b.excluded)["no_ttm"] == 1
    none = block("earnings_yield", {}, {})
    assert none.refused is CmaRefusal.NO_MEMBERS


# -- EY10, EY* and the blocks at a month-end ----------------------------------------------


def ok(name: str, value: float) -> Block:
    return Block(name, value, 1.0, 10, 10, (), None)


def month(end: date, ey: float | None, r: float | None, dy: float = 0.02) -> EquityMonth:
    e = (
        ok("earnings_yield", ey)
        if ey is not None
        else Block("earnings_yield", None, 0.5, 10, 5, (), CmaRefusal.CAP_COVERAGE)
    )
    return EquityMonth(end, ok("dividend_yield", dy), ok("net_buyback_yield", 0.01), e, r)


ENDS = [date(2020, m, 28) for m in range(1, 13)]
SMALL = dataclasses.replace(CMA_V1, ey_window_months=3, ey_lr_min_months=2)


def test_ey10_scales_each_months_yield_by_the_index_to_t() -> None:
    eys = [0.05, 0.04, 0.06, 0.05, 0.045]
    rs = [0.01, 0.02, -0.03, 0.04, 0.01]
    out = equity_blocks([month(d, e, r) for d, e, r in zip(ENDS, eys, rs, strict=False)], SMALL)
    assert [o.blocks is not None for o in out] == [True] * 5
    assert out[0].blocks.ey10 is None and out[1].blocks.ey10 is None  # type: ignore[union-attr]
    # At month 3 (index 2): EY10 exists, but EY* needs two of them.
    assert out[2].valuation_refused is CmaRefusal.VALUATION_HISTORY_SHORT
    ey10 = []
    for k in (2, 3, 4):
        terms = [eys[j] * math.exp(-sum(rs[j + 1 : k + 1])) for j in range(k - 2, k + 1)]
        ey10.append(sum(terms) / 3)
    for k, want in ((3, ey10[1]), (4, ey10[2])):
        got = out[k].blocks
        assert got is not None and got.ey10 == pytest.approx(want, rel=1e-14)
    star = out[4].blocks.ey_star  # type: ignore[union-attr]
    assert star == pytest.approx(math.exp(sum(math.log(x) for x in ey10) / 3), rel=1e-14)
    assert out[4].valuation_refused is None
    assert out[4].blocks.dividend_yield == 0.02  # type: ignore[union-attr]


def test_a_missing_month_breaks_every_ey10_window_that_holds_it() -> None:
    eys: list[float | None] = [0.05, 0.04, None, 0.05, 0.045, 0.05, 0.05]
    rs: list[float | None] = [0.01, 0.02, 0.01, None, 0.01, 0.0, 0.0]
    out = equity_blocks([month(d, e, r) for d, e, r in zip(ENDS, eys, rs, strict=False)], SMALL)
    have = [o.blocks is not None and o.blocks.ey10 is not None for o in out]
    # EY at month 2 is missing (windows ending 2-4); the market's month 3 (windows
    # ending 3-4 need it, the window starting at 3 does not): only 5 and 6 are whole,
    # and EY* needs two EY10s, so month 6 is the first with both.
    assert [o.valuation_refused for o in out[:6]] == [CmaRefusal.VALUATION_HISTORY_SHORT] * 6
    assert have == [False] * 6 + [True]


def test_refused_dy_leaves_no_blocks_and_a_negative_ey10_no_valuation() -> None:
    bad = dataclasses.replace(
        month(ENDS[0], 0.05, 0.0),
        dividend_yield=Block("dividend_yield", None, 0.5, 10, 5, (), CmaRefusal.CAP_COVERAGE),
    )
    out = equity_blocks([bad], SMALL)
    assert out[0].blocks is None and out[0].refused is CmaRefusal.CAP_COVERAGE
    losses = [month(d, -0.02, 0.0) for d in ENDS[:3]]
    out = equity_blocks(losses, SMALL)
    assert out[2].valuation_refused is CmaRefusal.EARNINGS_NOT_POSITIVE
    assert out[2].blocks is not None and out[2].blocks.ey10 is None


def test_a_history_must_be_every_month_end() -> None:
    with pytest.raises(InputError, match="jump"):
        equity_blocks([month(ENDS[0], 0.05, 0.0), month(ENDS[2], 0.05, 0.0)], SMALL)


# -- On the golden fixture ----------------------------------------------------------------


def test_the_fixture_months_use_the_markets_members_and_their_statements() -> None:
    result = equity_months(FixtureSource(READS_DIR), date(2024, 1, 1), date(2024, 12, 31))
    assert [m.month_end.month for m in result.months] == list(range(1, 13))
    last = result.months[-1]
    for b in (last.dividend_yield, last.net_buyback_yield, last.earnings_yield):
        assert b.refused is None and b.value is not None
        assert b.coverage >= CMA_V1.cma_min_cap_coverage
        assert b.members == b.with_value + sum(n for _, n in b.excluded)
    assert all(m.market_log_return is not None for m in result.months)
    table = result.table()
    assert table.num_rows == 36
    assert {"panel_statements", "panel_prices", "panel_calendar"} <= {
        x["read"] for x in result.lineage
    }
