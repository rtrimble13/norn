"""The market and the size buckets (ADR 0004 decisions 5–7; methodology §4.2–§4.4; A4-9).

First a hand-built example whose every aggregate return is worked out below by hand,
in plain arithmetic, from the caps at the close of s − 1: a halted member carried, its
gap return entering on reopening, a delisting carried until known and then dropped, a
screened print and its reversal kept out, a secondary class and a member without a cap
excluded and counted. Then the size buckets' count quantiles, the sectors gate, the
golden fixture's hard cases, the pending input, no look-ahead and chunk invariance.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import READS_DIR
from norn.aggregates import (
    EXCLUSION_REASONS,
    MARKET,
    Aggregates,
    aggregates,
    assign_buckets,
    compute_aggregates,
    names,
    pending_delistings,
)
from norn.data import CONTRACT, FixtureSource
from norn.errors import ExitCode, InputError, ReadGated, RealizedRefusal
from norn.model import AGGREGATES_V1, HAR_V1, AggregatesConfig
from norn.realized import AGGREGATE, aggregate_estimates
from norn.universe import compute_coverage
from norn.volatility import har

# ---------------------------------------------------------------------------------------
# The hand-built example
# ---------------------------------------------------------------------------------------

D = date
SESSIONS = [
    D(2024, 1, 29),
    D(2024, 1, 30),
    D(2024, 1, 31),  # the month-end review
    D(2024, 2, 1),
    D(2024, 2, 2),
    D(2024, 2, 5),
    D(2024, 2, 6),
    D(2024, 2, 7),
    D(2024, 2, 8),
    D(2024, 2, 9),
]
A, B, C, DD, E, F = 1, 2, 3, 4, 5, 6

#: (cap, total return) per bar; None for no bar. The first bar has no return.
BARS: dict[int, list[tuple[float | None, float | None] | None]] = {
    # A: trades every session.
    A: [
        (98, None),
        (99, 0.01),
        (100, 0.01),
        (102, 0.02),
        (101, -0.01),
        (103, 0.02),
        (104, 0.01),
        (105, 0.01),
        (106, 0.01),
        (107, 0.01),
    ],
    # B: halted on 02-05 and 02-06; reopens 02-07 with a gap return over 3 sessions.
    B: [
        (290, None),
        (295, 0.02),
        (300, 0.02),
        (303, 0.01),
        (306, 0.01),
        None,
        None,
        (324, 0.06),
        (327, 0.01),
        (330, 0.01),
    ],
    # C: last bar 02-06, delisted 02-07, the delisting recorded on 02-08.
    C: [
        (590, None),
        (595, 0.01),
        (600, 0.01),
        (606, 0.01),
        (600, -0.01),
        (594, -0.01),
        (588, -0.01),
        None,
        None,
        None,
    ],
    # D: a secondary class, no cap of its own.
    DD: [(None, None), *[(None, 0.01)] * 9],
    # E: the primary class, but no market cap served.
    E: [(None, None), *[(None, 0.01)] * 9],
    # F: a bad print on 02-02 (+600%, screened) reversed on 02-05.
    F: [
        (196, None),
        (198, 0.01),
        (200, 0.01),
        (202, 0.01),
        (1400, 6.0),
        (204, -0.85),
        (206, 0.01),
        (208, 0.01),
        (210, 0.01),
        (212, 0.01),
    ],
}
ROLE = {A: "own", B: "own", C: "own", DD: "secondary", E: "own", F: "own"}


def _hand_tables() -> dict[str, pa.Table]:
    def table(name: str, rows: list[dict[str, Any]]) -> pa.Table:
        schema = pa.schema(list(CONTRACT[name].items()))
        full = [{k: r.get(k) for k in CONTRACT[name]} for r in rows]
        return pa.Table.from_pylist(full, schema=schema)

    prices = []
    for sid, bars in BARS.items():
        prev = None
        for d, bar in zip(SESSIONS, bars, strict=True):
            if bar is None:
                continue
            cap, ret = bar
            spanned = None if prev is None else SESSIONS.index(d) - SESSIONS.index(prev)
            prices.append(
                {
                    "security_id": sid,
                    "trade_date": d,
                    "close_adj": 10.0,
                    "close_raw": 10.0,
                    "volume": 1000,
                    "total_return": ret,
                    "prev_trade_date": prev,
                    "sessions_spanned": spanned,
                    "currency": "USD",
                    "market_cap": None if cap is None else cap * 1e6,
                    "mcap_known_from": None if cap is None else D(2024, 1, 15),
                }
            )
            prev = d
    universe = [
        {
            "security_id": sid,
            "first_trade_date": SESSIONS[0],
            "last_trade_date": D(2024, 2, 6) if sid == C else SESSIONS[-1],
            "delisted_date": D(2024, 2, 7) if sid == C else None,
            "delist_event_date": D(2024, 2, 8) if sid == C else None,
            "delist_reason": "merger" if sid == C else None,
            "share_class_role": ROLE[sid],
            "vendor_category_current": "Domestic Common Stock",
            "is_etf_current": False,
            "is_fund_current": False,
            "trading_currency_current": "USD",
        }
        for sid in BARS
    ]
    rates = [{"date": d, "rf_return": 0.0002, "days": 1} for d in SESSIONS]
    return {
        "prices": table("prices", prices),
        "universe": table("universe", universe),
        "rates": table("rates", rates),
        "attribute_snapshots": table("attribute_snapshots", []),
    }


def _hand(config: AggregatesConfig) -> Aggregates:
    t = _hand_tables()
    cov = compute_coverage(
        sessions=SESSIONS,
        universe=t["universe"],
        prices=t["prices"],
        rates=t["rates"],
        snapshots=t["attribute_snapshots"],
        start=SESSIONS[0],
        end=SESSIONS[-1],
    )
    return compute_aggregates(
        sessions=SESSIONS,
        coverage=cov,
        universe=t["universe"],
        prices=t["prices"],
        rates=t["rates"],
        start=D(2024, 2, 1),
        end=D(2024, 2, 9),
        config=config,
    )


def _weighted(members: list[tuple[float, float]]) -> float:
    """∑ w_i R_i with w_i = MC_i / ∑ MC_j, by hand."""
    total = sum(cap for cap, _ in members)
    return sum(cap / total * r for cap, r in members)


#: The market's members on each session, (cap at the close of s − 1, return on s),
#: worked out by hand from BARS and methodology §4.2–§4.3.
MARKET_BY_HAND = {
    D(2024, 2, 1): [(100, 0.02), (300, 0.01), (600, 0.01), (200, 0.01)],
    # F's +600% is screened: excluded, the others renormalized.
    D(2024, 2, 2): [(102, -0.01), (303, 0.01), (606, -0.01)],
    # F's 02-02 close is a bad print: no cap, not a member (its reversal never enters).
    # B is halted: its last cap carried, a zero return.
    D(2024, 2, 5): [(101, 0.02), (306, 0.0), (600, -0.01)],
    D(2024, 2, 6): [(103, 0.01), (306, 0.0), (594, -0.01), (204, 0.01)],
    # B reopens: its gap return over three sessions enters in full on its carried cap.
    # C has no bar and its delisting is not yet known: carried at zero.
    D(2024, 2, 7): [(104, 0.01), (306, 0.06), (588, 0.0), (206, 0.01)],
    # C's delisting is known on 02-08: it leaves, its weight redistributed.
    D(2024, 2, 8): [(105, 0.01), (324, 0.01), (208, 0.01)],
    D(2024, 2, 9): [(106, 0.01), (327, 0.01), (210, 0.01)],
}


@pytest.fixture(scope="module")
def hand() -> Aggregates:
    return _hand(AggregatesConfig(size_buckets=2))


def test_the_market_return_equals_the_weighted_member_returns_by_hand(hand: Aggregates) -> None:
    market = hand.total_returns(MARKET)
    assert hand.sessions == list(MARKET_BY_HAND)
    for k, (day, members) in enumerate(MARKET_BY_HAND.items()):
        assert market[k] == pytest.approx(_weighted(members), rel=1e-13, abs=1e-16), day


def test_member_weights_come_from_the_caps_at_the_close_of_the_session_before(
    hand: Aggregates,
) -> None:
    w = hand.weights.filter(pc.equal(hand.weights["aggregate"], MARKET))
    rows = {(r["session"], r["security_id"]): r for r in w.to_pylist()}
    # On 02-07 the halted B carries its 02-02 cap; C carries its 02-06 cap.
    total = 104 + 306 + 588 + 206
    assert rows[(D(2024, 2, 7), B)]["weight"] == pytest.approx(306 / total, rel=1e-14)
    assert rows[(D(2024, 2, 7), B)]["market_cap"] == 306e6
    assert rows[(D(2024, 2, 7), C)]["status"] == "halted"
    assert rows[(D(2024, 2, 7), C)]["total_return"] == 0.0
    # F's screened print is a member excluded that session: no weight, counted.
    assert rows[(D(2024, 2, 2), F)]["status"] == "screened"
    assert rows[(D(2024, 2, 2), F)]["weight"] is None
    assert (D(2024, 2, 5), F) not in rows  # the bad close gives no cap
    assert (D(2024, 2, 8), C) not in rows  # delisted, known


def test_exclusions_and_departures_are_counted(hand: Aggregates) -> None:
    for day in hand.sessions:
        assert hand.count(day, "share_class_role") == 1  # D, the secondary class
        assert hand.count(day, "no_market_cap") == 1  # E
    expected = {(D(2024, 2, 5), "screened_close"): 1, (D(2024, 2, 8), "delisted"): 1}
    for day in hand.sessions:
        for reason in ("screened_close", "delisted", "carry_expired", "currency"):
            assert hand.count(day, reason) == expected.get((day, reason), 0), (day, reason)
    r = {x["session"]: x for x in hand.returns.to_pylist() if x["aggregate"] == MARKET}
    assert (r[D(2024, 2, 2)]["members"], r[D(2024, 2, 2)]["contributing"]) == (4, 3)
    assert r[D(2024, 2, 2)]["screened"] == 1
    assert r[D(2024, 2, 5)]["halted"] == 1
    (row,) = hand.delistings.to_pylist()
    assert (row["security_id"], row["last_bar"], row["dropped_on"]) == (
        C,
        D(2024, 2, 6),
        D(2024, 2, 8),
    )
    assert row["market_cap"] == 588e6 and row["bucket"] == 2


def test_size_buckets_by_hand(hand: Aggregates) -> None:
    """Review 01-31: caps A 100, F 200, B 300, C 600 → two count-quantile buckets
    {A, F} and {B, C}, held from 02-01 to the next month-end."""
    rows = sorted((r["security_id"], r["bucket"]) for r in hand.buckets.to_pylist())
    assert rows == [(A, 1), (B, 2), (C, 2), (F, 1)]
    small = hand.total_returns("size_1")
    large = hand.total_returns("size_2")
    k = hand.sessions.index(D(2024, 2, 7))
    assert small[k] == pytest.approx(_weighted([(104, 0.01), (206, 0.01)]), rel=1e-13)
    assert large[k] == pytest.approx(_weighted([(306, 0.06), (588, 0.0)]), rel=1e-13)
    k = hand.sessions.index(D(2024, 2, 5))
    assert small[k] == pytest.approx(0.02, rel=1e-13)  # A alone: F's bad close is out


def test_count_quantiles_rank_by_cap_then_security_id() -> None:
    ids = [17, 3, 9, 4, 12, 8, 30]
    caps = [5.0, 1.0, 5.0, 2.0, 7.0, 5.0, 9.0]
    # Ranked: 3 (1), 4 (2), 8 (5), 9 (5), 17 (5), 12 (7), 30 (9); ⌊5k/7⌋ + 1.
    # k = 0 … 6 → buckets 1, 1, 2, 3, 3, 4, 5.
    assert assign_buckets(ids, caps, 5) == [3, 1, 3, 1, 4, 2, 5]
    assert sorted(assign_buckets(list(range(39)), [1.0] * 39, 5)).count(5) == 7


# ---------------------------------------------------------------------------------------
# The sectors gate
# ---------------------------------------------------------------------------------------


def test_sector_aggregates_are_refused_naming_the_gate() -> None:
    class Untouchable:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"read {name} before the gate refused")

    with pytest.raises(ReadGated, match="fafnir ADR 0028") as caught:
        aggregates(Untouchable(), D(2024, 1, 2), D(2024, 2, 1), AggregatesConfig(sectors=True))  # type: ignore[arg-type]
    assert caught.value.exit_code == ExitCode.INPUT == 3


# ---------------------------------------------------------------------------------------
# The golden fixture
# ---------------------------------------------------------------------------------------

START, END = D(2024, 1, 2), D(2025, 1, 31)


@pytest.fixture(scope="module")
def golden() -> Aggregates:
    return aggregates(FixtureSource(READS_DIR), START, END)


def _market_rows(agg: Aggregates, sid: int) -> dict[date, dict[str, Any]]:
    w = agg.weights.filter(
        pc.and_(
            pc.equal(agg.weights["aggregate"], MARKET), pc.equal(agg.weights["security_id"], sid)
        )
    )
    return {r["session"]: r for r in w.to_pylist()}


def test_golden_secondary_class_is_excluded_and_counted(golden: Aggregates) -> None:
    """1015, a secondary class with no cap of its own (its issuer's cap is 1035's):
    §4.2 admits only share_class_role = own, so it is never a member, every session."""
    assert not _market_rows(golden, 1015)
    assert all(golden.count(d, "share_class_role") == 1 for d in golden.sessions)


def test_golden_delistings_and_the_pending_input(golden: Aggregates) -> None:
    rows_1005 = _market_rows(golden, 1005)
    assert max(rows_1005) == D(2024, 6, 14)  # its last bar is its last return
    rows_1006 = _market_rows(golden, 1006)
    # 1006's last bar 08-30, its delisting recorded 09-04: carried at zero on 09-03.
    assert max(rows_1006) == D(2024, 9, 3) and rows_1006[D(2024, 9, 3)]["status"] == "halted"
    d = golden.delistings.to_pylist()
    assert [(r["security_id"], r["dropped_on"]) for r in d] == [
        (1005, D(2024, 6, 17)),
        (1006, D(2024, 9, 4)),
    ]
    fu = FixtureSource(READS_DIR).delisting_returns([1005, 1006], START, END)
    pending = {
        r["security_id"]: r for r in pending_delistings(golden.delistings, fu.table).to_pylist()
    }
    assert pending[1005]["pending"] is False
    assert pending[1005]["imputed_return"] == pytest.approx(-0.55)
    assert pending[1006]["pending"] is True and pending[1006]["imputed_return"] is None


def test_golden_halt_carries_the_weight_and_the_gap_enters_on_reopening(
    golden: Aggregates,
) -> None:
    rows = _market_rows(golden, 1012)
    halted = [D(2024, 4, 9), D(2024, 4, 10), D(2024, 4, 11)]
    assert [rows[d]["status"] for d in halted] == ["halted"] * 3
    caps = {rows[d]["market_cap"] for d in [*halted, D(2024, 4, 12)]}
    assert len(caps) == 1  # its 04-08 cap, carried through the halt and the reopening
    prices = FixtureSource(READS_DIR).prices(D(2024, 4, 8), D(2024, 4, 12), [1012]).table
    by_day = {r["trade_date"]: r for r in prices.to_pylist()}
    assert caps == {by_day[D(2024, 4, 8)]["market_cap"]}
    assert rows[D(2024, 4, 12)]["total_return"] == by_day[D(2024, 4, 12)]["total_return"]
    assert by_day[D(2024, 4, 12)]["sessions_spanned"] == 4


def test_golden_screened_print_and_its_reversal_are_kept_out(golden: Aggregates) -> None:
    rows = _market_rows(golden, 1011)
    assert rows[D(2024, 11, 4)]["status"] == "screened"
    assert D(2024, 11, 5) not in rows  # the +600% close is no cap
    assert golden.count(D(2024, 11, 5), "screened_close") == 1
    assert rows[D(2024, 11, 6)]["status"] == "return"


def test_golden_market_is_the_cap_weighted_sum_by_hand(golden: Aggregates) -> None:
    """One session worked from the raw prices: every member's cap at the close of
    2024-07-15 and its return on 07-16."""
    day, before = D(2024, 7, 16), D(2024, 7, 15)
    prices = FixtureSource(READS_DIR).table("prices").to_pylist()
    universe = {r["security_id"]: r for r in FixtureSource(READS_DIR).table("universe").to_pylist()}
    caps = {
        r["security_id"]: r["market_cap"]
        for r in prices
        if r["trade_date"] == before
        and r["market_cap"] is not None
        and universe[r["security_id"]]["share_class_role"] == "own"
        and universe[r["security_id"]]["vendor_category_current"].startswith("Domestic Common")
    }
    rets = {r["security_id"]: r["total_return"] for r in prices if r["trade_date"] == day}
    total = sum(caps.values())
    expected = sum(caps[s] / total * rets[s] for s in caps)
    k = golden.sessions.index(day)
    assert golden.total_returns(MARKET)[k] == pytest.approx(expected, rel=1e-12)


def test_golden_buckets_partition_the_market_and_hold_until_the_next_review(
    golden: Aggregates,
) -> None:
    b = golden.buckets.to_pylist()
    reviews = sorted({r["review_date"] for r in b})
    assert reviews[0] == D(2023, 12, 29) and reviews[-1] == D(2024, 12, 31)
    for review in reviews:
        sizes = [
            sum(1 for r in b if r["review_date"] == review and r["bucket"] == k)
            for k in range(1, 6)
        ]
        assert max(sizes) - min(sizes) <= 1
    # The 02-29 month-end itself still uses the 01-31 review; 03-01 the 02-29 one.
    w = golden.weights.to_pylist()
    assigned = {(r["review_date"], r["security_id"]): r["bucket"] for r in b}
    for row in w:
        if row["aggregate"] == MARKET or row["session"] not in (D(2024, 2, 29), D(2024, 3, 1)):
            continue
        review = D(2024, 1, 31) if row["session"] == D(2024, 2, 29) else D(2024, 2, 29)
        assert row["aggregate"] == f"size_{assigned[(review, row['security_id'])]}"
    # Where every market member is bucketed, the buckets' cap-weighted returns add up
    # to the market's.
    rows = golden.returns.to_pylist()
    by = {(r["aggregate"], r["session"]): r for r in rows}
    checked = 0
    for day in golden.sessions:
        m = by[(MARKET, day)]
        parts = [by[(f"size_{k}", day)] for k in range(1, 6)]
        if sum(p["contributing"] for p in parts) != m["contributing"]:
            continue  # a member that joined after the review
        lhs = sum(p["contributing_cap"] * p["total_return"] for p in parts)
        assert lhs == pytest.approx(m["contributing_cap"] * m["total_return"], rel=1e-11)
        checked += 1
    assert checked > 200


def test_golden_aggregate_has_no_range_and_har_uses_the_squared_return(
    golden: Aggregates,
) -> None:
    ret = golden.series(MARKET)
    assert np.all(ret.range_cause[ret.has_return] == AGGREGATE)
    est = aggregate_estimates(ret)
    for name in ("parkinson_21", "yang_zhang_63"):
        assert np.all(np.isnan(est[name].value))
        assert set(est[name].reason.tolist()) == {RealizedRefusal.NO_RANGE.value}
    # close-to-close by hand at the last session: (1/n_v) ∑ x² over the last 21.
    x = np.log1p(golden.total_returns(MARKET)) - golden.rho
    assert est["cc_21"].value[-1] == pytest.approx(float(np.mean(x[-21:] ** 2)), rel=1e-12)
    inputs = har.HarInputs(
        np.array(golden.sessions, dtype="datetime64[D]"), ret, None, har.Subject.AGGREGATE
    )
    fit = har.fit(inputs, len(golden.sessions) - 1, HAR_V1)
    assert (fit.proxy, fit.proxy_reason) == (har.Proxy.SQUARED_RETURN, har.ProxyReason.AGGREGATE)


def test_a_cap_served_before_it_was_known_is_refused() -> None:
    source = FixtureSource(READS_DIR)
    table = source.table("prices")
    rows = table.to_pylist()
    for r in rows:
        if r["security_id"] == 1001 and r["trade_date"] == D(2024, 3, 1):
            r["mcap_known_from"] = D(2024, 3, 4)
    source.replace("prices", pa.Table.from_pylist(rows, schema=table.schema))
    with pytest.raises(InputError, match="known only from"):
        aggregates(source, D(2024, 3, 1), D(2024, 3, 8))


# ---------------------------------------------------------------------------------------
# No look-ahead, and chunks
# ---------------------------------------------------------------------------------------


def _perturbed_after(t: date) -> FixtureSource:
    """Every price row after t changed (returns, caps, currency), and every lifecycle
    date after t moved, though still after t."""
    source = FixtureSource(READS_DIR)
    prices = source.table("prices")
    rows = prices.to_pylist()
    for r in rows:
        if r["trade_date"] > t:
            if r["total_return"] is not None:
                r["total_return"] = r["total_return"] * 1.5 + 0.003
            if r["market_cap"] is not None:
                r["market_cap"] *= 3.0 if r["security_id"] % 2 else 0.2
            r["currency"] = "CAD" if r["security_id"] % 3 == 0 else "USD"
    source.replace("prices", pa.Table.from_pylist(rows, schema=prices.schema))
    universe = source.table("universe")
    urows = universe.to_pylist()
    for r in urows:
        for k in ("delisted_date", "delist_event_date"):
            if r[k] is not None and r[k] > t:
                r[k] = D(2025, 1, 15)
    source.replace("universe", pa.Table.from_pylist(urows, schema=universe.schema))
    return source


@pytest.mark.parametrize("t", [D(2024, 6, 14), D(2024, 9, 3), D(2024, 11, 4)])
def test_no_look_ahead(t: date) -> None:
    clean = aggregates(FixtureSource(READS_DIR), START, t)
    moved = aggregates(_perturbed_after(t), START, t)
    for name in ("returns", "weights", "buckets", "counts", "delistings"):
        assert getattr(moved, name).equals(getattr(clean, name)), name


def test_chunks_give_the_same_aggregates(golden: Aggregates) -> None:
    source = FixtureSource(READS_DIR)
    first = aggregates(source, START, D(2024, 6, 28))
    second = aggregates(source, D(2024, 7, 1), END)
    for name in ("returns", "weights", "counts"):
        joined = pa.concat_tables([getattr(first, name), getattr(second, name)])
        key = "session"
        whole = getattr(golden, name)
        order = (
            ["aggregate", key, "security_id"]
            if name == "weights"
            else (["aggregate", key] if name == "returns" else [key, "reason"])
        )
        sort = [(c, "ascending") for c in order]
        assert joined.sort_by(sort).equals(whole.sort_by(sort)), name


def _review(agg: Aggregates, day: date) -> pa.Table:
    return agg.buckets.filter(pc.equal(agg.buckets["review_date"], pa.scalar(day, pa.date32())))


def test_a_run_ending_on_a_month_end_keeps_that_review_on_request(golden: Aggregates) -> None:
    """V̄ at a run's last month-end needs that month-end's buckets (§6.10): with
    ``final_review`` they are the whole history's, and nothing else moves."""
    source = FixtureSource(READS_DIR)
    t = D(2024, 6, 28)
    plain = aggregates(source, START, t)
    kept = aggregates(source, START, t, final_review=True)
    assert _review(plain, t).num_rows == 0
    assert _review(kept, t).num_rows > 0
    assert _review(kept, t).equals(_review(golden, t))
    for name in ("returns", "weights", "counts", "delistings"):
        assert getattr(kept, name).equals(getattr(plain, name)), name
    assert _review(kept, D(2024, 5, 31)).equals(_review(plain, D(2024, 5, 31)))


def test_final_review_adds_nothing_inside_a_month() -> None:
    source = FixtureSource(READS_DIR)
    t = D(2024, 6, 14)
    assert aggregates(source, START, t, final_review=True).buckets.equals(
        aggregates(source, START, t).buckets
    )


def test_the_final_review_does_not_look_ahead() -> None:
    t = D(2024, 6, 28)
    clean = aggregates(FixtureSource(READS_DIR), START, t, final_review=True)
    moved = aggregates(_perturbed_after(t), START, t, final_review=True)
    assert moved.buckets.equals(clean.buckets)


def test_final_review_needs_the_next_session_in_the_calendar() -> None:
    source = FixtureSource(READS_DIR)
    cal = source.table("calendar")
    t = D(2024, 6, 28)
    source.replace("calendar", cal.filter(pc.less_equal(cal["date"], pa.scalar(t, pa.date32()))))
    with pytest.raises(InputError, match="no session in the 14 days after") as caught:
        aggregates(source, START, t, final_review=True)
    assert caught.value.exit_code == ExitCode.INPUT == 3


def test_names_and_reasons_are_fixed() -> None:
    assert names(AGGREGATES_V1) == ("market", "size_1", "size_2", "size_3", "size_4", "size_5")
    assert len(EXCLUSION_REASONS) == len(set(EXCLUSION_REASONS)) == 6
    assert math.isfinite(AGGREGATES_V1.halt_carry_max_days)
