"""The realized estimates on the golden fixture (methodology §3.2–§3.6, §5; A4-4).

Each estimator's value is worked by hand here, in plain Python from the fixture's raw
Parquet columns and the methodology's formulas, and never through the implementation's
helpers: a shared helper would share its mistakes. Then the refusals of ADR 0004
decision 3 and §3.2–§3.3 (counted, never zero), closed forms on synthetic bars, and
the no-look-ahead check.
"""

from __future__ import annotations

import math
from datetime import date
from functools import cache
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from golden import READS_DIR
from norn.data import FixtureSource
from norn.errors import RealizedRefusal
from norn.model import REALIZED_V1
from norn.realized import (
    RealizedEstimates,
    Returns,
    SessionInputs,
    annualized_trailing_return,
    annualized_volatility,
    classify,
    close_to_close,
    estimates,
    min_valid,
    parkinson,
    realized,
    semideviation,
    stale_flags,
    yang_zhang,
)

START = date(2024, 1, 2)
END = date(2025, 1, 31)
LAM = 0.94


@pytest.fixture(scope="module")
def est() -> RealizedEstimates:
    return realized(FixtureSource(READS_DIR), START, END)


# ---------------------------------------------------------------------------------------
# The fixture's raw columns, read without norn
# ---------------------------------------------------------------------------------------


@cache
def _rows(name: str) -> list[dict[str, Any]]:
    return pq.read_table(READS_DIR / f"{name}.parquet").to_pylist()


@cache
def sessions() -> list[date]:
    return sorted(r["date"] for r in _rows("calendar") if r["is_open"])


def last_sessions(t: date, n: int) -> list[date]:
    days = [d for d in sessions() if d <= t]
    return days[-n:]


@cache
def _keyed(name: str) -> dict[tuple[int, date], dict[str, Any]]:
    return {(r["security_id"], r["trade_date"]): r for r in _rows(name)}


@cache
def _rates() -> dict[date, float | None]:
    return {r["date"]: r["rf_return"] for r in _rows("rates")}


def rf(day: date) -> float | None:
    return _rates().get(day)


def bar(security_id: int, day: date) -> dict[str, Any] | None:
    return _keyed("prices").get((security_id, day))


def ohlc(security_id: int, day: date) -> dict[str, Any]:
    return _keyed("bars")[(security_id, day)]


def valid_excess(security_id: int, day: date) -> float | None:
    """x_s on a valid one-session return (§3.2), worked from the raw columns: not the
    reversal of a screened print on the session before (norn#51)."""
    b = bar(security_id, day)
    if b is None or b["total_return"] is None or b["sessions_spanned"] != 1:
        return None
    total = b["total_return"]
    if not (-1 < total <= 5.0) or rf(day) is None:
        return None
    before = last_sessions(day, 2)
    prev = bar(security_id, before[0]) if len(before) == 2 else None
    if prev is not None and prev["total_return"] is not None and prev["total_return"] > 5.0:
        return None
    return math.log(1 + total) - math.log(1 + rf(day))  # type: ignore[operator]


# ---------------------------------------------------------------------------------------
# One value of each estimator, worked by hand
# ---------------------------------------------------------------------------------------


def test_close_to_close_by_hand(est: RealizedEstimates) -> None:
    """§5.2: (1/n_v) ∑ x² over the valid one-session returns among the last 21 sessions,
    zero mean. 1012 on 2024-05-09: the window holds the three halted sessions and the
    4-session gap return, which is excluded, so n_v = 19 of 21."""
    t, sid = date(2024, 5, 9), 1012
    xs = [x for d in last_sessions(t, 21) if (x := valid_excess(sid, d)) is not None]
    assert len(xs) == 19  # three halted sessions and the gap return are not valid
    assert est.value(t, sid, "cc_21") == pytest.approx(sum(x * x for x in xs) / 19, rel=1e-12)
    # A day earlier the window has 18 valid of 21, under min_valid_fraction: refused.
    assert est.value(date(2024, 5, 8), sid, "cc_21") is None
    assert est.reason(date(2024, 5, 8), sid, "cc_21") == "short_history"


def test_semideviation_by_hand(est: RealizedEstimates) -> None:
    """§5.5: (1/n_v) ∑ min(x, 0)² with every valid return in the divisor. 1004 pays
    quarterly dividends: its total return carries them, so nothing is rebuilt."""
    t, sid = date(2024, 12, 31), 1004
    xs = [x for d in last_sessions(t, 63) if (x := valid_excess(sid, d)) is not None]
    assert len(xs) == 63
    expected = sum(min(x, 0.0) ** 2 for x in xs) / 63
    assert est.value(t, sid, "semidev_63") == pytest.approx(expected, rel=1e-12)
    assert est.value(t, sid, "semidev_63") < est.value(t, sid, "cc_63")  # type: ignore[operator]


@pytest.mark.parametrize("sid", [1001, 1012])
def test_ewma_by_hand(est: RealizedEstimates, sid: int) -> None:
    """§5.3: seeded at the 63rd valid return with the mean x² of those 63, then
    σ² ← λσ² + (1 − λ)x², carried unchanged where a session has no valid return (1012's
    halt and gap return)."""
    t = date(2024, 6, 28)
    seen: list[float] = []
    var: float | None = None
    for d in sessions():
        if d > t:
            break
        x = valid_excess(sid, d)
        if x is None:
            continue
        if var is None:
            seen.append(x * x)
            if len(seen) == 63:
                var = sum(seen) / 63
        else:
            var = LAM * var + (1 - LAM) * x * x
    assert est.value(t, sid, "ewma") == pytest.approx(var, rel=1e-12)


def test_parkinson_and_yang_zhang_by_hand_with_a_one_trade_bar(est: RealizedEstimates) -> None:
    """§5.4 on 1013's 21 sessions to 2024-05-31, which hold its one-trade bar of
    2024-05-20 (open = high = low = close): used as printed (ADR 0004 decision 3), with
    its zero range, and counted."""
    t, sid = date(2024, 5, 31), 1013
    days = last_sessions(t, 21)
    assert date(2024, 5, 20) in days
    terms = []
    for d in days:
        b, bars = bar(sid, d), ohlc(sid, d)
        assert b is not None and b["sessions_spanned"] == 1
        r = math.log(1 + b["total_return"])
        op, hi, lo, cl = (bars[k] for k in ("open_adj", "high_adj", "low_adj", "close_adj"))
        terms.append((r, op, hi, lo, cl))
    n = len(terms)
    assert n == 21
    pk = sum(math.log(hi / lo) ** 2 for _, _, hi, lo, _ in terms) / (4 * math.log(2) * n)
    c = [math.log(cl / op) for _, op, _, _, cl in terms]
    o = [r - math.log(cl / op) for r, op, _, _, cl in terms]
    u = [math.log(hi / op) for _, op, hi, _, _ in terms]
    dn = [math.log(lo / op) for _, op, _, lo, _ in terms]
    mo, mc = sum(o) / n, sum(c) / n
    var_o = sum((v - mo) ** 2 for v in o) / (n - 1)
    var_c = sum((v - mc) ** 2 for v in c) / (n - 1)
    var_rs = sum(u[i] * (u[i] - c[i]) + dn[i] * (dn[i] - c[i]) for i in range(n)) / n
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    assert round(k, 3) == 0.139  # §5.4: k = 0.139 at n_v = 21
    yz = var_o + k * var_c + (1 - k) * var_rs
    assert est.value(t, sid, "parkinson_21") == pytest.approx(pk, rel=1e-12)
    assert est.value(t, sid, "yang_zhang_21") == pytest.approx(yz, rel=1e-12)
    window = _window(est, t, sid, 21)
    assert (window["degenerate"], window["range_bars"]) == (1, 21)


def test_trailing_returns_by_hand_across_a_split(est: RealizedEstimates) -> None:
    """§5.1 on 1003, whose 2-for-1 split went ex on 2023-06-15: the anchor is the last
    session on or before 2023-05-31; the total is ∑ ln(1 + R) over the bars in (a, t]
    (one definition of return, nothing rebuilt); the excess subtracts ∑ ln(1 + rf) over
    the sessions in (a, t]."""
    t, sid = date(2024, 5, 31), 1003
    a = max(d for d in sessions() if d <= date(2023, 5, 31))
    inside = [d for d in sessions() if a < d <= t]
    total = sum(math.log(1 + b["total_return"]) for d in inside if (b := bar(sid, d)))
    excess = total - sum(math.log(1 + rf(d)) for d in inside)  # type: ignore[operator]
    assert est.value(t, sid, "trailing_total_12m") == pytest.approx(total, rel=1e-12)
    assert est.value(t, sid, "trailing_excess_12m") == pytest.approx(excess, rel=1e-12)
    # The adjusted closes say the same across the split.
    ca, ct = bar(sid, a)["close_adj"], bar(sid, t)["close_adj"]  # type: ignore[index]
    assert total == pytest.approx(math.log(ct / ca), rel=1e-9)


def test_a_trailing_return_includes_the_gap_return(est: RealizedEstimates) -> None:
    """§3.3: cumulative returns include a gap return. 1012's 1-month return to
    2024-04-30 holds the 4-session return of 2024-04-12; ρ is summed over every session,
    the halted ones included."""
    t, sid = date(2024, 4, 30), 1012
    a = max(d for d in sessions() if d <= date(2024, 3, 30))
    inside = [d for d in sessions() if a < d <= t]
    returns = [b["total_return"] for d in inside if (b := bar(sid, d))]
    assert len(returns) == len(inside) - 3
    total = sum(math.log(1 + r) for r in returns)
    excess = total - sum(math.log(1 + rf(d)) for d in inside)  # type: ignore[operator]
    assert est.value(t, sid, "trailing_total_1m") == pytest.approx(total, rel=1e-12)
    assert est.value(t, sid, "trailing_excess_1m") == pytest.approx(excess, rel=1e-12)


# ---------------------------------------------------------------------------------------
# Refusals: counted by reason, null and never zero
# ---------------------------------------------------------------------------------------


def _window(est: RealizedEstimates, t: date, sid: int, n: int) -> dict[str, Any]:
    w = est.windows
    mask = pc.and_(
        pc.and_(pc.equal(w["origin"], pa.scalar(t, pa.date32())), pc.equal(w["security_id"], sid)),
        pc.equal(w["window"], n),
    )
    (row,) = w.filter(mask).to_pylist()
    return row


def test_a_fund_at_nav_has_no_range_estimate_on_any_origin(est: RealizedEstimates) -> None:
    """ADR 0004 decision 3: 1044 is a mutual fund priced at NAV; its range estimators are
    refused with ``no_range`` on every origin, its close-to-close estimates are not."""
    for t in est.coverage.origins:
        for name in ("parkinson_21", "parkinson_63", "yang_zhang_21", "yang_zhang_63"):
            assert est.value(t, 1044, name) is None
            assert est.reason(t, 1044, name) == "no_range"
        assert est.value(t, 1044, "cc_21") is not None


def test_a_fund_converted_to_an_etf_is_refused_by_type_then_by_its_bars(
    est: RealizedEstimates,
) -> None:
    """1045, NAV bars until it became an ETF on 2024-09-16. Before the first snapshot its
    type is today's (ETF), so its NAV bars are refused by their share of the window; in
    the snapshot it is a fund until the conversion; after it, once the 21-session window
    holds at most two flagged bars, it has a value."""
    by_share, by_type, after = date(2024, 6, 28), date(2024, 8, 1), date(2024, 12, 31)
    assert _window(est, by_share, 1045, 21)["degenerate"] == 21
    for t in (by_share, by_type):
        assert est.reason(t, 1045, "parkinson_21") == "no_range"
    assert est.value(after, 1045, "parkinson_21") is not None
    first = min(
        t
        for t in est.coverage.origins
        if t > date(2024, 9, 16) and est.value(t, 1045, "parkinson_21") is not None
    )
    assert _window(est, first, 1045, 21)["degenerate"] <= 2
    prev = max(t for t in est.coverage.origins if t < first)
    assert _window(est, prev, 1045, 21)["degenerate"] == 3


def test_a_stock_window_over_the_degenerate_share_is_refused(est: RealizedEstimates) -> None:
    """1007's eight repeated closes are flagged bars: 3 of 21 is over 10%. The returns
    themselves are valid (zero), so close-to-close is computed."""
    t = date(2024, 3, 20)
    assert _window(est, t, 1007, 21)["degenerate"] == 8
    assert est.reason(t, 1007, "parkinson_21") == "no_range"
    assert est.reason(t, 1007, "yang_zhang_63") == "no_range"
    assert est.value(t, 1007, "cc_21") is not None
    assert est.reason(date(2024, 3, 12), 1007, "parkinson_21") is None  # two flagged: used


def test_a_screened_return_refuses_the_cumulative_window(est: RealizedEstimates) -> None:
    """§3.2: 1011's +600% print and its reversal the next session (norn#51) are excluded
    everywhere, and a trailing window that holds them is refused (``screened_return``),
    counted."""
    t = date(2024, 11, 29)
    for kind in ("total", "excess"):
        assert est.value(t, 1011, f"trailing_{kind}_1m") is None
        assert est.reason(t, 1011, f"trailing_{kind}_1m") == "screened_return"
    assert est.count(t, "trailing_total_1m", "screened_return") == 1
    assert _window(est, t, 1011, 21)["screened"] == 2


def test_a_screened_prints_reversal_enters_no_estimate(est: RealizedEstimates) -> None:
    """norn#51: the −85.7% reversal on 2024-11-05 of 1011's bad print on 2024-11-04 is
    not a valid return, so close-to-close after it is the mean of the other squared
    returns, not one inflated by the reversal (0.185 per session before the fix)."""
    t, sid = date(2024, 11, 29), 1011
    raw = bar(sid, date(2024, 11, 5))
    assert raw is not None and -1 < raw["total_return"] < -0.8  # inside the screen
    assert valid_excess(sid, date(2024, 11, 5)) is None
    xs = [x for d in last_sessions(t, 21) if (x := valid_excess(sid, d)) is not None]
    assert len(xs) == 19
    cc = est.value(t, sid, "cc_21")
    assert cc == pytest.approx(sum(x * x for x in xs) / 19, rel=1e-12)
    assert cc < 0.01


def test_coverage_shortfalls_are_refused_as_short_history(est: RealizedEstimates) -> None:
    """1011's first bar is 2024-10-01: no EWMA until its 63rd valid return, which is the
    first origin with a value; no 60-month return anywhere in a fixture three years
    long."""
    valid_days = [d for d in sessions() if valid_excess(1011, d) is not None]
    s63 = valid_days[62]
    for t in est.coverage.origins:
        if 1011 not in est.coverage.members(t):
            continue
        assert (est.value(t, 1011, "ewma") is None) == (t < s63), t
        if t < s63:
            assert est.reason(t, 1011, "ewma") == "short_history"
    totals = est.totals()
    assert totals[("trailing_total_60m", "short_history")] == est.values.num_rows


def test_every_null_is_a_counted_refusal_and_no_refusal_is_a_number(
    est: RealizedEstimates,
) -> None:
    """Invariant 11: a value is null exactly where a refusal row names its reason; the
    counts add up; nothing refused is stored as a zero."""
    refused = {
        (r["origin"], r["security_id"], r["estimate"]): r["reason"]
        for r in est.refusals.to_pylist()
    }
    assert len(refused) == est.refusals.num_rows
    reasons = {r.value for r in RealizedRefusal}
    assert set(refused.values()) <= reasons
    for row in est.values.to_pylist():
        for name in estimates():
            key = (row["origin"], row["security_id"], name)
            assert (row[name] is None) == (key in refused), key
            if row[name] is not None and not name.startswith("trailing"):
                assert row[name] > 0 or name.startswith("semidev"), key
    assert sum(est.totals().values()) == est.refusals.num_rows
    rows = est.values.num_rows
    assert rows == est.coverage.covered.num_rows
    assert est.windows.num_rows == rows * len(REALIZED_V1.windows)


def test_bad_ranges_and_mismatched_bars_are_excluded_and_counted() -> None:
    """§3.6: a bar whose high is under its close is ``bad_range``; a bar whose close
    differs from ``panel_prices``' is ``bar_mismatch``. Each is excluded from the range
    estimators and counted; the window keeps its value while enough bars remain."""
    source = FixtureSource(READS_DIR)
    bars = source.table("bars")
    bad, off = date(2024, 6, 3), date(2024, 6, 4)
    rows = bars.to_pylist()
    for r in rows:
        if r["security_id"] == 1001 and r["trade_date"] == bad:
            r["high_adj"] = r["close_adj"] * 0.99
        if r["security_id"] == 1001 and r["trade_date"] == off:
            r["close_adj"] *= 1.001
    source.replace("bars", pa.Table.from_pylist(rows, schema=bars.schema))
    t = date(2024, 6, 28)
    out = realized(source, t, t)
    w = _window(out, t, 1001, 21)
    assert (w["bad_range"], w["bar_mismatch"], w["range_bars"]) == (1, 1, 19)
    assert out.value(t, 1001, "parkinson_21") is not None
    base = realized(FixtureSource(READS_DIR), t, t)
    assert out.value(t, 1001, "parkinson_21") != base.value(t, 1001, "parkinson_21")
    assert out.value(t, 1001, "cc_21") == base.value(t, 1001, "cc_21")


# ---------------------------------------------------------------------------------------
# Closed forms on synthetic bars
# ---------------------------------------------------------------------------------------


def _synthetic(n: int, *, hl: float, oc: float, r: float) -> tuple[SessionInputs, Returns]:
    """n + 1 sessions of one-session bars with ln(H/L) = hl, ln(C/O) = oc and log total
    return r, the first bar the security's first."""
    size = n + 1
    op = np.full(size, 100.0)
    cl = op * math.exp(oc)
    hi = np.maximum(op, cl) * math.exp(hl / 2)
    lo = hi * math.exp(-hl)
    inputs = SessionInputs(
        security_id=1,
        has_bar=np.ones(size, bool),
        total_return=np.r_[np.nan, np.full(n, math.expm1(r))],
        spanned=np.r_[0, np.ones(n, np.int64)],
        close_adj=cl,
        open=op,
        high=hi,
        low=lo,
        close=cl,
        degenerate=np.zeros(size, bool),
        first_index=0,
    )
    return inputs, classify(inputs, np.zeros(size), REALIZED_V1)


def test_closed_forms_on_constant_bars() -> None:
    """With ln(H/L) = h every session, Parkinson is h²/(4 ln 2); with ln(C/O) = c, r = c
    and every term constant, Yang–Zhang's sample variances vanish and it is (1 − k)
    times Rogers–Satchell's u(u − c) + d(d − c); semideviation of positive returns is zero, a
    value and not a refusal."""
    hl, oc = 0.02, 0.005
    inputs, ret = _synthetic(21, hl=hl, oc=oc, r=oc)
    pk = parkinson(ret, inputs, 21).value[-1]
    assert pk == pytest.approx(hl * hl / (4 * math.log(2)), rel=1e-12)
    u = math.log(inputs.high[1] / inputs.open[1])
    d = math.log(inputs.low[1] / inputs.open[1])
    k = 0.34 / (1.34 + 22 / 20)
    yz = yang_zhang(ret, inputs, 21).value[-1]
    assert yz == pytest.approx((1 - k) * (u * (u - oc) + d * (d - oc)), rel=1e-9)
    semi = semideviation(ret, 21)
    assert semi.value[-1] == 0.0 and semi.reason[-1] is None


def test_a_stale_run_of_more_than_ten_zero_returns_flags_the_window() -> None:
    """§3.4: estimates are produced and flagged after more than ``stale_run_max`` (10)
    consecutive valid returns exactly zero; ten in a row are not flagged."""
    inputs, _ = _synthetic(21, hl=0.02, oc=0.0, r=0.0)
    for zeros, flagged in ((10, False), (11, True)):
        total = np.full(22, 0.001)
        total[0] = np.nan
        total[5 : 5 + zeros] = 0.0
        moved = SessionInputs(**{**inputs.__dict__, "total_return": total})
        ret = classify(moved, np.zeros(22), REALIZED_V1)
        assert bool(stale_flags(ret, 21)[-1]) is flagged
        assert close_to_close(ret, 21).value[-1] > 0  # produced, not refused


def test_min_valid_and_display_forms() -> None:
    assert [min_valid(REALIZED_V1, n) for n in (21, 63, 252)] == [19, 57, 227]
    assert annualized_volatility(1e-4) == pytest.approx(math.sqrt(252e-4), rel=1e-15)
    assert annualized_trailing_return(0.1, 12) == pytest.approx(math.expm1(0.1), rel=1e-15)
    assert annualized_trailing_return(0.3, 36) == pytest.approx(math.expm1(0.1), rel=1e-15)
    with pytest.raises(ValueError, match="never annualized"):
        annualized_trailing_return(0.01, 6)


# ---------------------------------------------------------------------------------------
# No look-ahead
# ---------------------------------------------------------------------------------------


def _perturbed_after(t: date) -> FixtureSource:
    """The fixture with every row dated after t changed: returns, closes, bars, the
    degenerate flag, risk-free returns, attribute snapshots and lifecycle dates."""
    source = FixtureSource(READS_DIR)
    after = pa.scalar(t, pa.date32())

    def edit(name: str, column: str, change: Any) -> None:
        table = source.table(name)
        rows = table.to_pylist()
        for r in rows:
            if r[column] is not None and r[column] > t:
                change(r)
        source.replace(name, pa.Table.from_pylist(rows, schema=table.schema))

    def price(r: dict[str, Any]) -> None:
        if r["total_return"] is not None:
            r["total_return"] = r["total_return"] * 1.7 + 0.01
        r["close_adj"] *= 1.3

    def ohlc_row(r: dict[str, Any]) -> None:
        for k in ("open_adj", "high_adj", "low_adj", "close_adj"):
            r[k] *= 1.3
        r["ohlc_degenerate"] = not r["ohlc_degenerate"]

    def rate(r: dict[str, Any]) -> None:
        r["rf_return"] = 2 * r["rf_return"] + 1e-4

    def snapshot(r: dict[str, Any]) -> None:
        r["is_fund"], r["is_etf"] = not r["is_fund"], not r["is_etf"]

    def lifecycle(r: dict[str, Any]) -> None:
        r["last_trade_date"] = date(2024, 12, 31)

    edit("prices", "trade_date", price)
    edit("bars", "trade_date", ohlc_row)
    edit("rates", "date", rate)
    edit("attribute_snapshots", "snapshot_date", snapshot)
    edit("universe", "last_trade_date", lifecycle)
    assert pc.any(pc.greater(source.table("prices")["trade_date"], after)).as_py()
    return source


def test_nothing_dated_after_the_origin_moves_an_estimate() -> None:
    """Invariant 1 (test strategy, test 4): estimates at t and before are identical, bit
    for bit, when every input dated after t changes."""
    t, end = date(2024, 6, 28), date(2024, 9, 30)
    base = realized(FixtureSource(READS_DIR), START, end)
    moved = realized(_perturbed_after(t), START, end)
    upto = pa.scalar(t, pa.date32())
    for name in ("values", "refusals", "windows"):
        a, b = getattr(base, name), getattr(moved, name)
        a = a.filter(pc.less_equal(a["origin"], upto))
        b = b.filter(pc.less_equal(b["origin"], upto))
        assert a.num_rows > 0 and a.equals(b), name
    # ... and the perturbation did reach the later origins.
    later = date(2024, 9, 30)
    assert base.value(later, 1001, "cc_21") != moved.value(later, 1001, "cc_21")


def test_a_run_ending_at_t_equals_the_longer_run_up_to_t() -> None:
    """Reading further does not change what was known: [start, t] equals [start, end]
    restricted to t."""
    t = date(2024, 3, 28)
    short = realized(FixtureSource(READS_DIR), START, t)
    long = realized(FixtureSource(READS_DIR), START, date(2024, 6, 28))
    upto = pa.scalar(t, pa.date32())
    for name in ("values", "refusals", "windows"):
        b = getattr(long, name)
        assert getattr(short, name).equals(b.filter(pc.less_equal(b["origin"], upto))), name
