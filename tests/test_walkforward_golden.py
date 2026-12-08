"""The walk-forward driver on the golden fixture (test strategy, tests 5 and 8; ADR 0005
decisions 4 and 9; A4-10).

One run over every origin of the fixture (2024-01-02 to 2025-01-31), computed once for
the module: on every row ``training_end ≤ origin``; the parameters used at t are the
latest refit's on or before t, or the last accepted ones carried under step 1; refits
fall on month-ends with windows of at most 2,520 and at least 504 sessions; fallback
rows carry a code from the closed list and a reason, and the planted failed fit (1009,
GJR-skew-t ``nonstationary``) falls back by the recorded rule. Then chunk invariance:
two runs split at a month-end, the first's state handed to the second, equal the one.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import READS_DIR
from norn import walkforward as W
from norn.data import FixtureSource
from norn.errors import FallbackReason

START, END = date(2024, 1, 2), date(2025, 1, 31)
SPLIT = date(2024, 6, 28)  # a month-end
#: The chunk test's securities: plain stock, the planted failure, the short histories,
#: the screened print, the halt, the NAV fund and the fund converted to an ETF.
CHUNK_IDS = (1001, 1009, 1010, 1011, 1012, 1013, 1044, 1045)


@pytest.fixture(scope="module")
def source() -> FixtureSource:
    return FixtureSource(READS_DIR)


@pytest.fixture(scope="module")
def full(source: FixtureSource) -> W.WalkForwardResult:
    return W.run(source, START, END)


@pytest.fixture(scope="module")
def calendar(source: FixtureSource) -> W.Calendar:
    table = source.table("calendar")
    days = sorted(
        d
        for d, is_open in zip(table["date"].to_pylist(), table["is_open"].to_pylist(), strict=True)
        if is_open
    )
    return W.Calendar(tuple(days), days[-1])


def _latest_month_end(month_ends: list[date], day: date) -> date:
    return max(m for m in month_ends if m <= day)


def test_the_run_covers_every_origin_and_model(full: W.WalkForwardResult) -> None:
    rows = full.rows
    assert rows.num_rows > 0
    assert set(rows["model"].to_pylist()) == {"ewma", "garch_t", "gjr_skewt", "har"}
    assert full.origins.daily[0] == START and full.origins.daily[-1] == END
    assert len(full.origins.month_end) == 13
    origins = set(rows["origin"].to_pylist())
    assert origins <= set(full.origins.daily)
    har = rows.filter(pc.equal(rows["model"], "har"))
    month_end = har.filter(pc.greater_equal(har["horizon"], 63))
    assert set(month_end["origin"].to_pylist()) <= set(full.origins.month_end)
    assert set(month_end["horizon"].to_pylist()) == {63}


def test_no_har_value_is_served_where_the_blend_toward_v_bar_applies(
    full: W.WalkForwardResult,
) -> None:
    """§6.6: above ``blend_start_h`` a HAR forecast is blended toward V̄ (§6.10), which is
    not built (norn#55). The regression's unblended value would be a plausible wrong
    number, so 126 and 252 are fitted, their coefficients kept, and nothing served."""
    assert W.served_har_horizons(W.WALK_FORWARD_V1) == (1, 5, 21, 63)
    for table in (full.rows, full.absent):
        har = table.filter(pc.equal(table["model"], "har"))
        assert set(har["horizon"].to_pylist()) <= {1, 5, 21, 63}
    fitted = set(full.har_coefficients["horizon"].to_pylist())
    assert {126, 252} <= fitted


def test_training_end_is_on_or_before_the_origin_on_every_row(full: W.WalkForwardResult) -> None:
    """ADR 0005 decision 4, row by row (and the check the writer will call)."""
    W.check_integrity(full.rows)
    checked = 0
    for r in full.rows.select(["origin", "training_start", "training_end"]).to_pylist():
        if r["training_end"] is not None:
            assert r["training_start"] <= r["training_end"] <= r["origin"], r
            checked += 1
    assert checked > 10_000


def test_parameters_are_the_latest_refits(full: W.WalkForwardResult) -> None:
    """At origin t, a row uses the refit on the latest month-end on or before t; under
    step 1, the last accepted refit, at most fallback_max_age_months old, the latest
    one having been refused with the row's code; under step 2 the latest was refused
    with the row's code and nothing young enough was accepted."""
    month_ends = list(full.origins.month_end)
    refits: dict[tuple[int, str, int | None, date], dict[str, Any]] = {
        (r["security_id"], r["model"], r["horizon"], r["refit"]): r for r in full.refits.to_pylist()
    }
    seen = {0: 0, 1: 0, 2: 0}
    for r in full.rows.to_pylist():
        if r["model"] == "ewma" or r["origin"] < month_ends[0]:
            continue
        horizon = None if r["model"] != "har" else r["horizon"]
        latest = _latest_month_end(month_ends, r["origin"])
        refit = refits.get((r["security_id"], r["model"], horizon, latest))
        step = r["fallback_step"] or 0
        seen[step] += 1
        if step == 0:
            assert r["training_end"] == latest, r
            assert refit is not None and refit["accepted"], r
        elif r["fallback_reason"] == FallbackReason.NONPOSITIVE_FORECAST.value:
            assert step == 2 and refit is not None and refit["accepted"], r
        else:
            assert refit is not None and not refit["accepted"], r
            assert refit["reason"] == r["fallback_reason"], r
            if step == 1:
                assert r["training_end"] < latest
                assert W.fallback_age_months(r["training_end"], latest) <= 3
                origin = refits[(r["security_id"], r["model"], horizon, r["training_end"])]
                assert origin["accepted"]
            else:
                assert r["training_end"] is None
    assert seen[0] > 0 and seen[1] > 0 and seen[2] > 0


def test_refits_fall_on_month_ends_with_bounded_windows(
    full: W.WalkForwardResult, calendar: W.Calendar
) -> None:
    assert set(full.refits["refit"].to_pylist()) <= set(full.origins.month_end)
    for p in full.params.to_pylist():
        first, last = W.fit_window(calendar, p["training_end"])
        assert first <= p["training_start"] <= last == p["training_end"]
        assert 504 <= p["n_obs"] <= 2520
    for c in full.har_coefficients.to_pylist():
        first, _ = W.fit_window(calendar, c["training_end"])
        assert first <= c["training_start"]
        assert c["n_rows"] >= 40


def test_the_planted_failed_fit_falls_back_by_the_rule(full: W.WalkForwardResult) -> None:
    """1009's GJR-skew-t is refused ``nonstationary`` at every refit and never accepted:
    from the first refit with enough history, every row is the EWMA state (step 2),
    flagged with that code. Its GARCH-t is not planted to fail and is served."""
    rows = full.rows.filter(pc.equal(full.rows["security_id"], 1009)).to_pylist()
    ewma = {r["origin"]: r["value"] for r in rows if r["model"] == "ewma"}
    gjr = [r for r in rows if r["model"] == "gjr_skewt" and r["origin"] >= date(2024, 1, 31)]
    assert gjr and all(
        (r["fallback_step"], r["fallback_reason"]) == (2, "nonstationary") for r in gjr
    )
    assert all(r["value"] == ewma[r["origin"]] for r in gjr)
    garch_t = [r for r in rows if r["model"] == "garch_t" and r["origin"] >= date(2024, 1, 31)]
    assert any(not r["fallback"] for r in garch_t)
    refused = full.refits.filter(
        pc.and_(
            pc.equal(full.refits["security_id"], 1009), pc.equal(full.refits["model"], "gjr_skewt")
        )
    )
    assert refused.num_rows == 13
    assert set(refused["reason"].to_pylist()) == {"nonstationary"}


def test_short_histories_are_served_by_the_rule(full: W.WalkForwardResult) -> None:
    """1010 (first bar 2023-09-01) never reaches 504 returns: GARCH rows are the EWMA
    state under ``short_history``. 1011 (first bar 2024-10-01) has no EWMA state for its
    first 63 returns: those GARCH rows are absent (step 3) and counted."""
    rows = full.rows.filter(pc.equal(full.rows["security_id"], 1010)).to_pylist()
    garch_rows = [r for r in rows if r["model"] in ("garch_t", "gjr_skewt")]
    assert garch_rows and all(
        (r["fallback_step"], r["fallback_reason"]) == (2, "short_history") for r in garch_rows
    )
    absent = full.absent.filter(pc.equal(full.absent["security_id"], 1011)).to_pylist()
    step3 = [a for a in absent if a["model"] == "garch_t"]
    assert step3 and all(a["fallback_step"] == 3 and a["reason"] == "short_history" for a in step3)
    assert full.absent_counts()[("garch_t", "short_history")] >= len(step3)


def test_a_full_run_is_deterministic(source: FixtureSource, full: W.WalkForwardResult) -> None:
    again = W.run(source, START, END, security_ids=(1001, 1009), batch_size=1)
    mine = full.rows.filter(pc.is_in(full.rows["security_id"], value_set=pa.array([1001, 1009])))
    assert again.rows.equals(mine)


def _subset(table: pa.Table, ids: tuple[int, ...]) -> pa.Table:
    return table.filter(pc.is_in(table["security_id"], value_set=pa.array(ids, pa.int64())))


def test_chunk_invariance(source: FixtureSource, full: W.WalkForwardResult) -> None:
    """ADR 0005 decision 9: [a, m] then (m, b], m a month-end, the first run's state
    handed to the second, equal one run over [a, b]: every row, absence and refit, to
    the bit, and the final state."""
    first = W.run(source, START, SPLIT, security_ids=CHUNK_IDS, batch_size=3)
    assert first.state.as_of == SPLIT
    second = W.run(source, date(2024, 7, 1), END, security_ids=CHUNK_IDS, state=first.state)
    for name in ("rows", "absent", "refits"):
        joined = pa.concat_tables([getattr(first, name), getattr(second, name)])
        assert joined.equals(_subset(getattr(full, name), CHUNK_IDS)), name
    for name in ("params", "har_coefficients"):
        joined = pa.concat_tables([getattr(first, name), getattr(second, name)]).to_pylist()
        unique = {tuple(sorted(r.items())) for r in joined}
        whole = {
            tuple(sorted(r.items())) for r in _subset(getattr(full, name), CHUNK_IDS).to_pylist()
        }
        assert unique == whole, name
    assert second.state.series == {
        sid: full.state.series[sid] for sid in CHUNK_IDS if sid in full.state.series
    }
