"""Realized targets at maturity and the pending rule (test strategy §6; norn#31, A8-1;
methodology §2.4, §9.1, §9.2; ADR 0003 decisions 10 and 11).

A hand-built example fixes the arithmetic of each rule; the golden fixture's delistings
(1005 with fu's return, 1006 without it, 1043 an ETF that closes), its halt (1012) and
its screened print (1011) exercise the reads.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from golden import READS_DIR
from norn.aggregates import Aggregates, aggregate_targets, aggregates
from norn.data import FixtureSource
from norn.errors import ExitCode, InputError, OutputInvariantError
from norn.realized import (
    TargetInputs,
    Targets,
    classify,
    compute_targets,
    maturity,
    realized_targets,
    session_inputs,
)
from norn.universe import COMMON_STOCK, ETF, Delisting

D = date

# ---------------------------------------------------------------------------------------
# The hand-built example
# ---------------------------------------------------------------------------------------

S = [D(2024, 3, 1), D(2024, 3, 4), D(2024, 3, 5), D(2024, 3, 6), D(2024, 3, 7), D(2024, 3, 8)]
RHO = np.full(len(S), 1e-4)
R = [None, 0.01, -0.02, 0.03, 0.0, 0.01]  # simple total returns; the first bar has none


def _inputs(
    sid: int,
    returns: list[float | None],
    bars: list[int],
    spanned: list[int] | None = None,
    delisting: Delisting | None = None,
) -> TargetInputs:
    rows = {
        "idx": np.array(bars, dtype=np.int64),
        "total_return": np.array([returns[i] for i in bars], dtype=object),
        "sessions_spanned": np.array(
            [
                None if returns[i] is None else (spanned[k] if spanned else 1)
                for k, i in enumerate(bars)
            ],
            dtype=object,
        ),
        "close_adj": np.array([10.0] * len(bars), dtype=object),
    }
    si = session_inputs(sid, len(S), rows, None, 0)
    return TargetInputs(sid, classify(si, RHO), si.has_bar, delisting)


def _delisting(sid: int, kind: str, imputed: float | None) -> Delisting:
    return Delisting(
        security_id=sid,
        last_bar=S[3],
        delisted_date=S[4],
        instrument_type=kind,
        imputed_date=None if imputed is None else S[4],
        imputed_return=imputed,
        fu_run_id=None if imputed is None else "fu-run",
    )


HAND = {
    1: _inputs(1, R, [0, 1, 2, 3, 4, 5]),
    2: _inputs(2, R, [0, 1, 2, 3], delisting=_delisting(2, COMMON_STOCK, -0.5)),
    3: _inputs(3, R, [0, 1, 2, 3], delisting=_delisting(3, COMMON_STOCK, None)),
    4: _inputs(4, R, [0, 1, 2, 3], delisting=_delisting(4, ETF, None)),
    5: _inputs(5, R, [0, 1, 2, 3], delisting=_delisting(5, "other", None)),
    # A halt: no bar on 03-06, a gap return over two sessions on 03-07.
    6: _inputs(6, [None, 0.01, -0.02, None, 0.04, 0.0], [0, 1, 2, 4, 5], [1, 1, 1, 2, 1]),
}


def _hand(requests: list[tuple[int, date, int]], as_of: date = S[-1]) -> Targets:
    return compute_targets(sessions=S, rho=RHO, inputs=HAND, requests=requests, as_of=as_of)


def _row(t: Targets, sid: int, origin: date, h: int) -> dict[str, Any]:
    rows = [
        r
        for r in t.table.to_pylist()
        if (r["security_id"], r["origin_date"], r["horizon_sessions"]) == (sid, origin, h)
    ]
    assert len(rows) == 1, (sid, origin, h, rows)
    return rows[0]


LN = math.log1p


def test_a_target_is_the_window_after_the_origin() -> None:
    # Origin 03-04, h = 3: sessions 03-05, 03-06, 03-07, with R = −0.02, 0.03, 0.
    # Return ln 0.98 + ln 1.03 + 0; x = r − 1e-4 each; RV = ∑ x²; excess = return − 3e-4.
    t = _hand([(1, S[1], 3)])
    row = _row(t, 1, S[1], 3)
    r = [LN(-0.02), LN(0.03), 0.0]
    assert row["matured_on"] == S[4]
    assert row["realized_log_return"] == pytest.approx(sum(r), rel=1e-14)
    assert row["realized_variance"] == pytest.approx(sum((v - 1e-4) ** 2 for v in r), rel=1e-12)
    assert row["realized_excess_log_return"] == pytest.approx(sum(r) - 3e-4, rel=1e-12)
    assert row["n_covered"] == 3 and row["pending"] is False
    assert row["delisting_return_source"] is None
    assert t.covered[(1, S[1], 3)].tolist() == [True, True, True]


def test_no_target_before_maturity() -> None:
    """Invariant 9: as of t + h − 1 the target refuses (exit 4); as of t + h it scores."""
    with pytest.raises(OutputInvariantError, match="not matured") as err:
        _hand([(1, S[1], 3)], as_of=S[3])
    assert err.value.exit_code == ExitCode.OUTPUT_INVALID
    assert maturity(S, S[1], 3, S[4]) == 4
    with pytest.raises(OutputInvariantError, match="not read"):
        maturity(S, S[3], 5, D(2030, 1, 1))  # t + h beyond the sessions read
    with pytest.raises(InputError, match="not an XNYS session"):
        maturity(S, D(2024, 3, 2), 1, S[-1])


def test_a_delisting_takes_fus_imputed_return_and_records_its_run() -> None:
    # Last bar 03-06 inside the window 03-05 … 03-07; fu's R = −0.5.
    # Return ln 0.98 + ln 1.03 + ln 0.5. Variance: the two bars' x², plus
    # (ln 0.5 − ρ(03-07))² standing for 03-07, which counts as covered: 3 of 3.
    row = _row(_hand([(2, S[1], 3)]), 2, S[1], 3)
    assert row["realized_log_return"] == pytest.approx(LN(-0.02) + LN(0.03) + LN(-0.5))
    expected = (LN(-0.02) - 1e-4) ** 2 + (LN(0.03) - 1e-4) ** 2 + (LN(-0.5) - 1e-4) ** 2
    assert row["realized_variance"] == pytest.approx(expected, rel=1e-12)
    assert row["n_covered"] == 3
    assert row["delisting_return_source"] == "fu-run"


def test_without_fus_return_the_target_is_pending_not_scored_and_not_dropped() -> None:
    t = _hand([(3, S[1], 3)])
    row = _row(t, 3, S[1], 3)
    assert row["pending"] is True and row["pending_reason"] == "delisting_return_not_loaded"
    assert row["realized_log_return"] is None and row["realized_variance"] is None
    assert t.pending.to_pylist() == [
        {
            "security_id": 3,
            "origin_date": S[1],
            "horizon_sessions": 3,
            "delisting_date": S[3],  # the last bar inside the window
            "reason": "delisting_return_not_loaded",
        }
    ]
    assert t.refusals.num_rows == 0


def test_a_closing_etf_gets_zero_after_its_last_bar_and_is_never_pending() -> None:
    row = _row(_hand([(4, S[1], 3)]), 4, S[1], 3)
    assert row["pending"] is False
    assert row["realized_log_return"] == pytest.approx(LN(-0.02) + LN(0.03))
    assert row["realized_variance"] == pytest.approx(
        (LN(-0.02) - 1e-4) ** 2 + (LN(0.03) - 1e-4) ** 2, rel=1e-12
    )
    assert row["n_covered"] == 3


def test_another_uncovered_security_is_refused_and_counted() -> None:
    t = _hand([(5, S[1], 3)])
    assert t.table.num_rows == 0
    assert t.counts() == {("return", "not_covered_by_fu"): 1, ("variance", "not_covered_by_fu"): 1}


def test_a_halt_refuses_the_variance_and_an_unpriced_end_refuses_the_return() -> None:
    # 6 is halted on 03-06; its 03-07 return spans two sessions.
    # h = 3 from 03-04: the return is r(03-05) + r(03-07, the gap); only 03-05 is a valid
    # one-session return: 1 covered of ⌈0.9 · 3⌉ = 3, so the variance is refused.
    t = _hand([(6, S[1], 3), (6, S[1], 2)])
    row = _row(t, 6, S[1], 3)
    assert row["realized_log_return"] == pytest.approx(LN(-0.02) + LN(0.04))
    assert row["realized_variance"] is None and row["n_covered"] == 1
    # h = 2 ends on 03-06, which has no bar and no delisting: no return; 1 of 2 covered.
    assert t.counts() == {
        ("return", "no_bar_at_maturity"): 1,
        ("variance", "gap_in_window"): 2,
    }
    assert [r["horizon_sessions"] for r in t.table.to_pylist()] == [3]


def test_a_request_is_refused_if_doubled() -> None:
    with pytest.raises(InputError, match="twice"):
        _hand([(1, S[1], 3), (1, S[1], 3)])


# ---------------------------------------------------------------------------------------
# The golden fixture
# ---------------------------------------------------------------------------------------

AS_OF = D(2025, 1, 31)


def _golden(requests: list[tuple[int, date, int]], source: FixtureSource | None = None) -> Targets:
    return realized_targets(source or FixtureSource(READS_DIR), requests, AS_OF)


def _fu_return_for_1006(source: FixtureSource, value: float = -0.10) -> None:
    """The second delisting's return arrives: fu's imputed return for 1006 (merger,
    last bar 2024-08-30), landing on the next session."""
    t = source.table("delisting_returns")
    row = {k: None for k in t.column_names}
    row.update(
        security_id=1006,
        date=D(2024, 9, 3),
        run_id="fu-run-2",
        total_return=value,
        return_imputed=True,
    )
    if "covered" in row:
        row["covered"] = True
    if "in_estu" in row:
        row["in_estu"] = False
    added = pa.Table.from_pylist([row], schema=t.schema)
    source.replace("delisting_returns", pa.concat_tables([t, added]))


def test_golden_1005_takes_fus_return() -> None:
    t = _golden([(1005, D(2024, 6, 10), 5)])
    row = _row(t, 1005, D(2024, 6, 10), 5)
    prices = FixtureSource(READS_DIR).prices(D(2024, 6, 11), D(2024, 6, 14), [1005]).table
    bars = [LN(v) for v in prices["total_return"].to_pylist()]
    assert len(bars) == 4  # 06-11 … 06-14, then fu's return for 06-17
    assert row["realized_log_return"] == pytest.approx(sum(bars) + LN(-0.55), rel=1e-12)
    assert row["delisting_return_source"] is not None and row["pending"] is False
    assert row["matured_on"] == D(2024, 6, 17) and row["n_covered"] == 5


def test_golden_1006_is_pending_until_its_return_arrives() -> None:
    req = [(1006, D(2024, 8, 27), 5), (1006, D(2024, 8, 27), 21)]
    before = _golden(req)
    assert before.table["pending"].to_pylist() == [True, True]
    assert before.pending["delisting_date"].to_pylist() == [D(2024, 8, 30)] * 2
    source = FixtureSource(READS_DIR)
    _fu_return_for_1006(source)
    after = _golden(req, source)
    assert after.table["pending"].to_pylist() == [False, False]
    assert after.pending.num_rows == 0
    row = _row(after, 1006, D(2024, 8, 27), 5)
    prices = FixtureSource(READS_DIR).prices(D(2024, 8, 28), D(2024, 8, 30), [1006]).table
    bars = [LN(v) for v in prices["total_return"].to_pylist()]
    assert row["realized_log_return"] == pytest.approx(sum(bars) + LN(-0.10), rel=1e-12)
    assert row["delisting_return_source"] == "fu-run-2"


def test_golden_closing_etf_is_zero_after_its_last_bar() -> None:
    t = _golden([(1043, D(2024, 9, 26), 5)])
    row = _row(t, 1043, D(2024, 9, 26), 5)
    prices = FixtureSource(READS_DIR).prices(D(2024, 9, 27), D(2024, 9, 30), [1043]).table
    bars = [LN(v) for v in prices["total_return"].to_pylist()]
    assert row["pending"] is False
    assert row["realized_log_return"] == pytest.approx(sum(bars), rel=1e-12)
    assert row["n_covered"] == 5


def test_golden_halt_and_screened_print_are_refused_by_measure() -> None:
    t = _golden([(1012, D(2024, 4, 5), 5), (1011, D(2024, 11, 1), 5)])
    # 1012: halted 04-09 … 04-11, its 04-12 gap return in the window: a return, no
    # variance (2 of 5 covered).
    halt = _row(t, 1012, D(2024, 4, 5), 5)
    assert halt["realized_log_return"] is not None and halt["realized_variance"] is None
    # 1011: +600% on 11-04 and its reversal on 11-05 are screened: no return, and 3 of 5
    # covered: no row.
    assert not [r for r in t.table.to_pylist() if r["security_id"] == 1011]
    assert t.counts() == {
        ("return", "screened_return"): 1,
        ("variance", "gap_in_window"): 2,
    }


def test_golden_targets_read_nothing_after_maturity() -> None:
    """Every price after the latest t + h moved: the targets are unchanged."""
    req = [(1001, D(2024, 6, 3), 21), (1005, D(2024, 6, 10), 5), (1043, D(2024, 9, 26), 5)]
    clean = _golden(req)
    last = max(clean.table["matured_on"].to_pylist())
    source = FixtureSource(READS_DIR)
    prices = source.table("prices")
    rows = prices.to_pylist()
    for r in rows:
        if r["trade_date"] > last and r["total_return"] is not None:
            r["total_return"] = r["total_return"] * 1.5 + 0.003
    source.replace("prices", pa.Table.from_pylist(rows, schema=prices.schema))
    assert _golden(req, source).table.equals(clean.table)


# ---------------------------------------------------------------------------------------
# Aggregate targets
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def golden_aggs() -> Aggregates:
    return aggregates(FixtureSource(READS_DIR), D(2024, 6, 3), D(2024, 10, 31))


def _fu(source: FixtureSource) -> pa.Table:
    return source.delisting_returns([1005, 1006], D(2024, 1, 2), AS_OF).table


def _agg_row(t: Any, name: str, origin: date, h: int) -> dict[str, Any]:
    rows = [
        r
        for r in t.table.to_pylist()
        if (r["aggregate"], r["origin_date"], r["horizon_sessions"]) == (name, origin, h)
    ]
    assert len(rows) == 1
    return rows[0]


def test_the_target_aggregate_adds_fus_return_with_the_carried_weight(
    golden_aggs: Aggregates,
) -> None:
    """1005 leaves the market on 06-17, fu's return landing that day: the target market
    on 06-17 is (S R_A + MC (−0.55))/(S + MC), S the contributing cap, MC its carried
    cap; every other session is the input aggregate's."""
    source = FixtureSource(READS_DIR)
    origin, h = D(2024, 6, 14), 1
    t = aggregate_targets(golden_aggs, _fu(source), [("market", origin, h)], AS_OF)
    row = _agg_row(t, "market", origin, h)
    k = golden_aggs.sessions.index(D(2024, 6, 17))
    base = golden_aggs.total_returns("market")[k]
    s = golden_aggs.returns.filter(pa.compute.equal(golden_aggs.returns["aggregate"], "market"))[
        "contributing_cap"
    ].to_pylist()[k]
    mc = [r for r in golden_aggs.delistings.to_pylist() if r["security_id"] == 1005][0][
        "market_cap"
    ]
    expected = (s * base + mc * -0.55) / (s + mc)
    assert row["realized_log_return"] == pytest.approx(LN(expected), rel=1e-12)
    assert row["entity_code"] == "us_market" and row["level"] == "aggregate"
    assert row["pending"] is False


def test_an_aggregate_with_a_pending_member_is_pending_and_resolves(
    golden_aggs: Aggregates,
) -> None:
    """1006's last bar is 08-30 with no fu return: the market's windows holding 08-30
    → 09-03 are pending (member_pending); its bucket's too; other buckets are not. With
    the return added, the next score resolves them and changes only those."""
    bucket = [r for r in golden_aggs.delistings.to_pylist() if r["security_id"] == 1006][0][
        "bucket"
    ]
    names = ["market", *(f"size_{b}" for b in range(1, 6))]
    req = [(n, D(2024, 8, 26), 21) for n in names] + [("market", D(2024, 7, 1), 5)]
    source = FixtureSource(READS_DIR)
    before = aggregate_targets(golden_aggs, _fu(source), req, AS_OF)
    pending = {r["aggregate"] for r in before.table.to_pylist() if r["pending"]}
    assert pending == {"market", f"size_{bucket}"}
    row = _agg_row(before, "market", D(2024, 8, 26), 21)
    assert row["pending_reason"] == "member_pending" and row["n_members_pending"] == 1
    assert row["realized_log_return"] is None and row["realized_variance"] is None

    _fu_return_for_1006(source)
    after = aggregate_targets(golden_aggs, _fu(source), req, AS_OF)
    assert not any(after.table["pending"].to_pylist())
    b, a = before.table.to_pylist(), after.table.to_pylist()
    for x, y in zip(b, a, strict=True):
        if x["aggregate"] in pending and x["origin_date"] == D(2024, 8, 26):
            assert y["realized_log_return"] is not None
        else:
            assert x == y, x["aggregate"]
