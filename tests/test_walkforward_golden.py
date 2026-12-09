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

import dataclasses
from datetime import date
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import READS_DIR
from norn import walkforward as W
from norn.data import FixtureSource
from norn.errors import ExitCode, FallbackReason, InputError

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
    assert set(month_end["horizon"].to_pylist()) == {63, 126, 252}


def test_every_month_end_refit_has_its_v_bar(full: W.WalkForwardResult) -> None:
    """§6.10: V̄ is set at each month-end refit, accepted or not, and recorded."""
    refits = full.refits.filter(pc.equal(full.refits["model"], "garch_t"))
    pairs = set(zip(refits["security_id"].to_pylist(), refits["refit"].to_pylist(), strict=True))
    a = full.anchors
    assert set(zip(a["security_id"].to_pylist(), a["month_end"].to_pylist(), strict=True)) == pairs
    assert a.num_rows == len(pairs)
    for r in a.to_pylist():
        if r["reason"] is None:
            assert r["training_end"] == r["month_end"] and r["long_run_var_shrunk"] > 0.0


def test_v_bar_is_the_bucket_median_shrunk_by_the_rule(full: W.WalkForwardResult) -> None:
    """§6.10, recomputed here from the anchors' own moments: the run walks every
    security, so each bucket's members are all in the table. The funds, the ETF and the
    secondary class have no bucket: ``no_peer``, V̄ = V^LR."""
    cfg = W.WALK_FORWARD_V1.long_run
    rows = [r for r in full.anchors.to_pylist() if r["reason"] is None]
    groups: dict[tuple[Any, Any], list[dict[str, Any]]] = {}
    for r in rows:
        if r["bucket"] is not None:
            groups.setdefault((r["month_end"], r["bucket"]), []).append(r)
    assert groups
    shrunk = 0
    for members in groups.values():
        n = len(members)
        own = np.array([m["own_variance"] for m in members])
        logs = np.log(own)
        noise = np.array([m["sampling_variance"] for m in members])
        tau2 = max(0.0, float(np.var(logs, ddof=1) - noise.mean()))
        for m in members:
            assert m["n_peers"] == n
            if n < cfg.peer_min:
                assert m["no_peer"] and m["long_run_var_shrunk"] == m["own_variance"]
                continue
            shrunk += 1
            assert not m["no_peer"]
            assert m["peer_variance"] == float(np.median(own))
            assert m["tau2"] == pytest.approx(tau2, rel=1e-12, abs=1e-15)
            v = m["sampling_variance"]
            s = 1.0 if tau2 == 0.0 else min(1.0, max(cfg.shrink_lr_min, v / (v + tau2)))
            assert m["intensity"] == pytest.approx(s, rel=1e-12)
            expected = np.exp((1 - s) * np.log(m["own_variance"]) + s * np.log(np.median(own)))
            assert m["long_run_var_shrunk"] == pytest.approx(expected, rel=1e-12)
    assert shrunk > 0
    for sid in (1015, 1044, 1045):  # a secondary class and two funds
        for r in (r for r in rows if r["security_id"] == sid):
            assert r["no_peer"] and r["bucket"] is None and r["intensity"] == 0.0
            assert r["long_run_var_shrunk"] == r["own_variance"]


def test_a_subset_run_sees_the_whole_bucket(full: W.WalkForwardResult) -> None:
    """The peers are every bucket member, walked or not: one security's anchors equal
    its anchors in the full run."""
    alone = W.run(FixtureSource(READS_DIR), START, date(2024, 3, 28), security_ids=[1001])
    mine = full.anchors.filter(
        pc.and_(
            pc.equal(full.anchors["security_id"], 1001),
            pc.less_equal(full.anchors["month_end"], pa.scalar(date(2024, 3, 28), pa.date32())),
        )
    )
    assert alone.anchors.num_rows == 3
    assert alone.anchors.equals(mine)


def test_a_member_whose_returns_are_not_read_is_refused_exit_3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A median over the members that happened to be read is not the bucket's: a member
    the pre-pass cannot read stops the run (exit 3), naming it."""
    real = W.read_inputs

    def dropping(*args: Any, **kwargs: Any) -> W.WalkForwardInputs:
        got = real(*args, **kwargs)
        kept = [s for s in got.series if s.security_id != 1006]
        return dataclasses.replace(got, series=kept)

    monkeypatch.setattr(W, "read_inputs", dropping)
    with pytest.raises(InputError, match=r"size-bucket members \[1006\] have no returns") as caught:
        W.run(FixtureSource(READS_DIR), START, date(2024, 3, 28), security_ids=[1001])
    assert caught.value.exit_code == ExitCode.INPUT == 3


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
