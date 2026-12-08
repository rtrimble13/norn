"""The coverage universe on the golden fixture (ADR 0004; methodology §4.1).

What is tested is what could silently be wrong: a dead name dropped early (survivorship),
a type or eligibility decided by data dated after the origin (look-ahead), a count that
does not add up, and an inconsistent read guessed around instead of refused.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import READS_DIR
from norn.data import FixtureSource
from norn.errors import ExitCode, InputError
from norn.model import UNIVERSE_V1
from norn.universe import (
    LIMITATION_TYPE_CURRENT,
    Coverage,
    compute_coverage,
    coverage,
    minus_months,
    reasons,
    requirements,
    screen_pairs,
)

START = date(2024, 1, 2)
END = date(2025, 1, 31)


@pytest.fixture(scope="module")
def cov() -> Coverage:
    return coverage(FixtureSource(READS_DIR), START, END)


def row(cov: Coverage, origin: date, security_id: int) -> dict[str, object]:
    t = cov.covered
    mask = pc.and_(
        pc.equal(t["origin"], pa.scalar(origin, pa.date32())),
        pc.equal(t["security_id"], security_id),
    )
    (out,) = t.filter(mask).to_pylist()
    return out


def test_origins_are_the_sessions_of_the_range(cov: Coverage) -> None:
    assert cov.origins[0] == START and cov.origins[-1] == END
    assert len(cov.origins) == 272
    assert len(cov.lineage) == 5


@pytest.mark.parametrize(
    ("security_id", "last", "after"),
    [
        (1005, date(2024, 6, 14), date(2024, 6, 17)),  # bankruptcy
        (1006, date(2024, 8, 30), date(2024, 9, 3)),  # merger
        (1043, date(2024, 9, 30), date(2024, 10, 1)),  # ETF closed
    ],
)
def test_delisted_names_are_covered_up_to_their_last_bar(
    cov: Coverage, security_id: int, last: date, after: date
) -> None:
    """Survivorship-free: covered on every session it traded, from the first origin."""
    for origin in cov.origins:
        assert (security_id in cov.members(origin)) == (origin <= last), origin
    assert security_id not in cov.members(after)


def test_a_halted_name_is_not_covered_on_the_halted_sessions(cov: Coverage) -> None:
    for halted in (date(2024, 4, 9), date(2024, 4, 10), date(2024, 4, 11)):
        assert 1012 not in cov.members(halted)
    assert 1012 in cov.members(date(2024, 4, 12))


def test_type_exclusions_are_counted_on_every_origin(cov: Coverage) -> None:
    for origin in cov.origins:
        members = cov.members(origin)
        assert not {1016, 1017, 1047} & set(members)
        assert cov.count(origin, "type_excluded") == 2  # preferred, ADR
        assert cov.count(origin, "type_unknown") == 1
    assert {1015, 1041, 1042, 1044, 1046} <= set(cov.members(END))


def test_type_comes_from_the_snapshot_and_before_it_from_current(cov: Coverage) -> None:
    """1045 converted fund→ETF on 2024-09-16; before 2024-07-01 only today's type exists."""
    early = row(cov, date(2024, 6, 28), 1045)
    assert (early["instrument_type"], early["type_source"]) == ("etf", "current")
    fund = row(cov, date(2024, 9, 13), 1045)
    assert (fund["instrument_type"], fund["type_source"]) == ("fund", "snapshot")
    etf = row(cov, date(2024, 9, 16), 1045)
    assert (etf["instrument_type"], etf["type_source"]) == ("etf", "snapshot")
    assert row(cov, date(2024, 6, 14), 1005)["type_source"] == "current"
    assert cov.limitations == [LIMITATION_TYPE_CURRENT]


def test_no_limitation_when_every_type_came_from_a_snapshot() -> None:
    late = coverage(FixtureSource(READS_DIR), date(2024, 7, 1), date(2024, 7, 31))
    assert set(late.covered["type_source"].to_pylist()) == {"snapshot"}
    assert late.limitations == []


def test_short_history_is_ineligible_for_garch(cov: Coverage) -> None:
    for origin in cov.origins:
        r = row(cov, origin, 1010)
        assert not r["eligible_garch"]
        assert r["eligible_realized_21"]
    assert row(cov, END, 1001)["eligible_garch"]
    assert row(cov, END, 1001)["eligible_trailing_36m"]
    assert not row(cov, END, 1001)["eligible_trailing_60m"]


def test_ewma_har_eligibility_matches_a_hand_count(cov: Coverage) -> None:
    """1011 (first bar 2024-10-01) has one screened print and its reversal (§3.2,
    norn#51); count its valid returns."""
    source = FixtureSource(READS_DIR)
    prices = source.prices(date(2024, 10, 1), END, [1011]).table.to_pylist()
    rates = source.rates(date(2024, 10, 1), END).table
    rf = dict(zip(rates["date"].to_pylist(), rates["rf_return"].to_pylist(), strict=True))
    running = 0
    by_day: dict[date, int] = {}
    after_print = False  # the previous bar's return was screened: this one is its reversal
    for p in prices:
        r = p["total_return"]
        if (
            r is not None
            and p["sessions_spanned"] == 1
            and -1 < r <= 5.0
            and not after_print
            and rf.get(p["trade_date"]) is not None
        ):
            running += 1
        after_print = r is not None and r > 5.0
        by_day[p["trade_date"]] = running
    crossing = None
    for origin, count in by_day.items():
        got = row(cov, origin, 1011)
        assert got["valid_returns"] == count, origin
        assert got["eligible_ewma_har"] == (count >= 63), origin
        if crossing is None and count >= 63:
            crossing = origin
    assert crossing is not None and crossing.year == 2025
    # The screened +600% print and its reversal do not count: two fewer than the sessions
    # since the first.
    last = row(cov, END, 1011)
    assert last["valid_returns"] == last["sessions_since_first"] - 2


def test_counts_equal_the_rows_lacking_each_requirement(cov: Coverage) -> None:
    covered = cov.covered.to_pylist()
    expected: dict[tuple[date, str], int] = {}
    for r in covered:
        for req in requirements(UNIVERSE_V1):
            if not r[f"eligible_{req}"]:
                key = (r["origin"], f"short_history_{req}")
                expected[key] = expected.get(key, 0) + 1
    for origin in cov.origins:
        for reason in reasons(UNIVERSE_V1):
            if reason.startswith("short_history_"):
                assert cov.count(origin, reason) == expected.get((origin, reason), 0)


def test_minus_months_clamps_the_day() -> None:
    assert minus_months(date(2024, 3, 31), 1) == date(2024, 2, 29)
    assert minus_months(date(2023, 3, 31), 1) == date(2023, 2, 28)
    assert minus_months(date(2025, 1, 31), 12) == date(2024, 1, 31)
    assert minus_months(date(2024, 1, 15), 60) == date(2019, 1, 15)


def test_chunks_agree_with_one_run(cov: Coverage) -> None:
    source = FixtureSource(READS_DIR)
    first = coverage(source, START, date(2024, 6, 28))
    second = coverage(source, date(2024, 7, 1), END)
    assert pa.concat_tables([first.covered, second.covered]).equals(cov.covered)
    assert pa.concat_tables([first.counts, second.counts]).equals(cov.counts)


def test_nothing_dated_after_the_origin_moves_it(cov: Coverage) -> None:
    """The leakage rule: rewrite every input dated after t; coverage on t is unchanged."""
    t = date(2024, 6, 28)
    source = FixtureSource(READS_DIR)
    prices = source.table("prices")
    after = pc.greater(prices["trade_date"], pa.scalar(t, pa.date32()))
    later = prices.filter(after)
    later = later.set_column(
        later.schema.get_field_index("total_return"),
        "total_return",
        pa.nulls(later.num_rows, pa.float64()),
    )
    source.replace("prices", pa.concat_tables([prices.filter(pc.invert(after)), later]))
    snaps = source.table("attribute_snapshots")
    snaps = snaps.set_column(
        snaps.schema.get_field_index("is_etf"), "is_etf", pa.array([True] * snaps.num_rows)
    )
    source.replace("attribute_snapshots", snaps)
    perturbed = coverage(source, START, t)
    baseline = cov.covered.filter(pc.less_equal(cov.covered["origin"], pa.scalar(t, pa.date32())))
    assert perturbed.covered.equals(baseline)


# Refusals --------------------------------------------------------------------------


def _inputs() -> dict[str, object]:
    source = FixtureSource(READS_DIR)
    sessions = [
        d
        for d, o in zip(
            source.table("calendar")["date"].to_pylist(),
            source.table("calendar")["is_open"].to_pylist(),
            strict=True,
        )
        if o
    ]
    return {
        "sessions": sessions,
        "universe": source.table("universe"),
        "prices": source.table("prices"),
        "rates": source.table("rates"),
        "snapshots": source.table("attribute_snapshots"),
        "start": date(2024, 1, 2),
        "end": date(2024, 1, 31),
    }


def _with_extra_bar(prices: pa.Table, security_id: int, day: date) -> pa.Table:
    extra = prices.slice(0, 1).to_pylist()[0]
    extra.update(security_id=security_id, trade_date=day)
    return pa.concat_tables([prices, pa.Table.from_pylist([extra], schema=prices.schema)])


def test_a_bar_on_a_non_session_is_refused() -> None:
    inputs = _inputs()
    inputs["prices"] = _with_extra_bar(inputs["prices"], 1001, date(2024, 1, 6))  # Saturday
    with pytest.raises(InputError, match="not an XNYS session") as raised:
        compute_coverage(**inputs)  # type: ignore[arg-type]
    assert raised.value.exit_code == ExitCode.INPUT


def test_a_bar_before_the_first_trade_date_is_refused() -> None:
    inputs = _inputs()
    inputs["prices"] = _with_extra_bar(inputs["prices"], 1010, date(2023, 8, 31))
    with pytest.raises(InputError, match="before its first_trade_date"):
        compute_coverage(**inputs)  # type: ignore[arg-type]


def test_two_bars_on_one_session_are_refused() -> None:
    inputs = _inputs()
    inputs["prices"] = _with_extra_bar(inputs["prices"], 1001, date(2024, 1, 3))
    with pytest.raises(InputError, match="two bars on one session"):
        compute_coverage(**inputs)  # type: ignore[arg-type]


def test_an_inverted_range_is_refused() -> None:
    with pytest.raises(InputError):
        coverage(FixtureSource(READS_DIR), END, START)


def test_the_universe_counts_history_over_the_garch_fit_window() -> None:
    """A security counted as covered for GARCH is one the fit can accept: the universe's
    window and minimum are the volatility configuration's (methodology §6.9)."""
    from norn.model import GARCH_V1, UNIVERSE_V1

    assert UNIVERSE_V1.history_window == GARCH_V1.fit_window_max
    assert UNIVERSE_V1.history_min_garch == GARCH_V1.history_min_garch


def test_a_screened_print_takes_its_reversal_with_it() -> None:
    """§3.2 (norn#51): a return above the screen is a bad print, and the next bar's
    return, computed from the same bad close, goes with it; nothing further does."""
    nan, up = float("nan"), 5.0
    printed, reversal = screen_pairs(np.array([0.01, 6.0, -0.857, 0.02, 7.0, nan, 0.03]), up)
    assert printed.tolist() == [False, True, False, False, True, False, False]
    # The reversal of the second print is NULL: missing already, not counted twice.
    assert reversal.tolist() == [False, False, True, False, False, False, False]
    # Two prints in a row: both are prints; the bar after them is the reversal.
    printed, reversal = screen_pairs(np.array([6.0, 6.5, -0.9, 0.01]), up)
    assert printed.tolist() == [True, True, False, False]
    assert reversal.tolist() == [False, False, True, False]
    # A print on the last bar has no reversal yet.
    assert not screen_pairs(np.array([0.01, 6.0]), up)[1].any()


def test_a_reversal_on_the_windows_first_session_is_seen() -> None:
    """1011's print is on 2024-11-04 and its reversal on 2024-11-05. A five-session
    window ending 2024-11-11 starts on the reversal, so the print lies before the
    window: the read reaches one session further back to recognise it."""
    config = replace(UNIVERSE_V1, history_window=5)
    t = date(2024, 11, 11)
    got = coverage(FixtureSource(READS_DIR), t, t, config)
    assert row(got, t, 1011)["valid_returns"] == 4  # 11-06, 11-07, 11-08, 11-11
