"""The CMAs' and the aggregates' track record (A8-6, norn#88; methodology §9.1, §9.6).

What could silently be wrong: a realized figure over months other than the 12·Y after the
origin, or on returns a member's delisting is missing from; a window scored while a
delisting return is pending, or before it has closed; a closed ETF's class dropped, or its
window refused; a figure read against the wrong unit (an annual rate against a log
return, a variance over h sessions against one a year); a standard error that ignores the
overlap, or one stated where there is none; aggregates read a year at a time that differ
from the same aggregates read at once.

A hand example fixes the record's arithmetic. ``short_cma@1`` is the fixture's CMA model
with one horizon of one year, so that its windows close within the fixture's data.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from golden import READS_DIR, golden_cma_model
from norn import cma as C
from norn import cma_run as CR
from norn import cma_scoring as CS
from norn import report as RP
from norn import scoring as S
from norn.aggregates import aggregate_targets, aggregates, target_history
from norn.data import FixtureSource
from norn.errors import InputError
from norn.evaluation import generic as G
from norn.evaluation import track_record as TR
from norn.model import ModelVersion, UsCmaConfig
from norn.run import SourceSpec
from test_targets import _fu_return_for_1006

D = date
AS_OF = D(2025, 1, 31)
SHA = "0" * 40

# ---------------------------------------------------------------------------------------
# The record's arithmetic, by hand
# ---------------------------------------------------------------------------------------

#: Thirteen month-ends (the day does not matter to the record).
MONTHS = [D(2010 + k // 12, k % 12 + 1, 28) for k in range(13)]


def _vintage(k: int, forecast: float, realized: float | None, **given: Any) -> TR.Vintage:
    base = TR.Vintage(
        series="ours",
        level="asset_class",
        entity="us_equity",
        origin=MONTHS[k],
        horizon=252,
        quantity="return",
        forecast=forecast,
        provenance="backfilled",
        matured_on=D(MONTHS[k].year + 1, MONTHS[k].month, 28),
        realized=realized,
    )
    return replace(base, **given)


def _record(vintages: list[TR.Vintage]) -> dict[tuple[str, str], dict[str, Any]]:
    record = TR.TrackRecord({"ours": "bench"})
    record.add(vintages)
    return {(r["series_code"], r["entity_code"]): r for r in record.record()}


def test_a_records_errors_are_realized_less_forecast() -> None:
    # Forecast 0.05 always; realized 0.05 + e, e = 0.02 on the first six, −0.01 on the next
    # seven: the mean error is (0.12 − 0.07)/13, the RMSE √((6·4 + 7·1)·10⁻⁴/13).
    e = [0.02] * 6 + [-0.01] * 7
    row = _record([_vintage(k, 0.05, 0.05 + e[k]) for k in range(13)])[("ours", "us_equity")]
    assert row["n_origins"] == 13 and row["n_windows"] == 2  # ⌈13/12⌉
    assert row["mean_error"] == pytest.approx(0.05 / 13, rel=1e-12)
    assert row["rmse"] == pytest.approx(math.sqrt(31e-4 / 13), rel=1e-12)
    assert row["mean_forecast"] == pytest.approx(0.05)
    assert row["mean_realized"] == pytest.approx(0.05 + 0.05 / 13, rel=1e-12)
    # Both standard errors at 12·Y − 1 = 11 lags, of the mean of 13.
    assert row["hac_lags"] == 11
    omega = G.newey_west(e, lags=11)
    assert row["mean_error_nw_se"] == pytest.approx(math.sqrt(omega / 13), rel=1e-9)
    hh = G.hansen_hodrick(e, lags=11)
    expected = None if hh <= 0 else pytest.approx(math.sqrt(hh / 13), rel=1e-9)
    assert row["mean_error_hh_se"] == expected
    assert row["benchmark"] == "bench" and row["n_common"] == 0 and row["benchmark_rmse"] is None


def test_no_standard_error_with_no_more_vintages_than_lags() -> None:
    row = _record([_vintage(k, 0.05, 0.01 * k) for k in range(11)])[("ours", "us_equity")]
    assert row["mean_error_nw_se"] is None and row["mean_error_hh_se"] is None
    assert row["rmse"] is not None and row["n_windows"] == 1


def test_pending_and_refused_vintages_are_counted_and_not_scored() -> None:
    rows = _record(
        [
            _vintage(0, 0.05, 0.06),
            _vintage(1, 0.05, None, pending=True),
            _vintage(2, 0.05, None),
            _vintage(0, 0.02, 0.06, series="bench"),
            _vintage(1, 0.02, None, series="bench", pending=True),
        ]
    )
    ours = rows[("ours", "us_equity")]
    assert (ours["n_origins"], ours["n_pending"], ours["n_refused"]) == (1, 1, 1)
    # One origin in common: 0.01 against 0.04, squared 1e-4 − 16e-4.
    assert ours["n_common"] == 1
    assert ours["rmse_common"] == pytest.approx(0.01)
    assert ours["benchmark_rmse"] == pytest.approx(0.04)
    assert ours["sq_error_difference"] == pytest.approx(-15e-4)
    assert rows[("bench", "us_equity")]["benchmark"] is None


def test_live_and_backfilled_vintages_are_never_compared() -> None:
    record = TR.TrackRecord({"ours": "bench"})
    record.add([_vintage(0, 0.05, 0.06), _vintage(0, 0.02, 0.06, series="bench",
                                                  provenance="live")])  # fmt: skip
    assert {r["provenance"]: r["n_common"] for r in record.record()} == {"backfilled": 0, "live": 0}
    assert record.counts()["live"]["forecasts_scored"] == 1


def test_two_forecasts_of_one_figure_are_refused() -> None:
    with pytest.raises(InputError, match="two forecasts"):
        _record([_vintage(0, 0.05, 0.06), _vintage(0, 0.04, 0.06)])
    with pytest.raises(InputError, match="whole years"):
        _record([_vintage(0, 0.05, 0.06, horizon=126)])


def test_accuracy_rows_hold_each_vintages_error_and_no_test() -> None:
    record = TR.TrackRecord({"ours": "bench"})
    record.add(
        [
            _vintage(0, 0.05, 0.06, input_dq=True, fallback=False),
            _vintage(0, 0.02, 0.06, series="bench"),
            _vintage(1, 0.05, None, pending=True),
        ]
    )
    rows = record.rows().to_pylist()
    ours = [r for r in rows if r["series_code"] == "ours"]
    got = {(r["origin_month"], r["slice"], r["measure"]): r for r in ours}
    jan, feb = D(2010, 1, 1), D(2010, 2, 1)
    for slice_ in ("all", "input_flagged", "fallback_without"):
        assert got[(jan, slice_, "return_error")]["value"] == pytest.approx(0.01)
        assert got[(jan, slice_, "return_error")]["n_flagged_input"] == 1
        assert got[(jan, slice_, "return_realized")]["value"] == pytest.approx(0.06)
        versus = got[(jan, slice_, "return_sq_error_vs_benchmark")]
        assert versus["value"] == pytest.approx(-15e-4) and versus["n"] == 1
    waiting = got[(feb, "all", "return_error")]
    assert waiting["value"] is None and (waiting["n"], waiting["n_pending"]) == (0, 1)
    assert {r["measure"] for r in rows if r["series_code"] == "bench"} == {
        "return_error",
        "return_realized",
    }
    assert not [r for r in rows if r["measure"].startswith(("dm_", "kupiec"))]


# ---------------------------------------------------------------------------------------
# A scored run on the fixture
# ---------------------------------------------------------------------------------------

FIRST = D(2023, 7, 31)


def short_model() -> ModelVersion:
    base = golden_cma_model()
    assert isinstance(base.config, UsCmaConfig)
    config = replace(
        base.config,
        forecast_origin_start=D(2023, 7, 3),
        asset_classes=replace(base.config.asset_classes, class_warmup_sessions=63),
        cma=replace(base.config.cma, cma_horizons=(1,)),
    )
    return replace(base, name="short_cma", config=config)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("cma")
    source = SourceSpec(fixture=READS_DIR)
    now = datetime(2025, 2, 1, tzinfo=UTC)
    got = CR.compute(
        short_model(), D(2023, 7, 3), D(2024, 2, 29), source, out, "research", SHA, now
    )
    return out / got.run_id


def _scored(
    run_dir: Path, source: FixtureSource | None = None, as_of: date = AS_OF
) -> CS.CmaScored:
    model = short_model()
    run = S.read_run(run_dir, {model.spec: model})
    origins = [o for o in run.origins() if o < as_of]
    asked = {model.spec: S.ModelMonths([run], S._months(origins), origins)}
    return CS.score_cma(source or FixtureSource(READS_DIR), asked, as_of)


@pytest.fixture(scope="module")
def scored(run_dir: Path) -> CS.CmaScored:
    return _scored(run_dir)


def _one(scored: CS.CmaScored, series: str, entity: str, origin: date, quantity: str) -> TR.Vintage:
    got = [
        v
        for v in scored.vintages["short_cma@1"]
        if (v.series, v.entity, v.origin, v.quantity) == (series, entity, origin, quantity)
    ]
    assert len(got) == 1, (series, entity, origin, quantity)
    return got[0]


def _months_of(total: list[tuple[date, float]]) -> list[float]:
    by: dict[tuple[int, int], float] = {}
    for d, r in total:
        by[(d.year, d.month)] = by.get((d.year, d.month), 0.0) + math.log1p(r)
    return [by[k] for k in sorted(by)]


def test_equitys_realized_figures_are_the_markets_twelve_months_after(
    scored: CS.CmaScored,
) -> None:
    """The market from 2023-08 to 2024-07, summed month by month here from the input
    aggregate, with fu's return for 1005 (its last bar 06-14, landing on 06-17) entered as
    methodology §4.3 says."""
    source = FixtureSource(READS_DIR)
    agg = aggregates(source, D(2023, 8, 1), D(2024, 7, 31))
    returns = dict(zip(agg.sessions, agg.total_returns("market").tolist(), strict=True))
    k = agg.sessions.index(D(2024, 6, 17))
    s = agg.returns.filter(pc.equal(agg.returns["aggregate"], "market"))[
        "contributing_cap"
    ].to_pylist()[k]
    mc = next(r["market_cap"] for r in agg.delistings.to_pylist() if r["security_id"] == 1005)
    returns[D(2024, 6, 17)] = (s * returns[D(2024, 6, 17)] + mc * -0.55) / (s + mc)
    months = _months_of(sorted(returns.items()))
    assert len(months) == 12
    v = _one(scored, "ac_cma_building_block_exval", "us_equity", FIRST, "return")
    assert v.realized == pytest.approx(sum(months), rel=1e-10)
    vol = _one(scored, "ac_vol_long_gjr_skewt", "us_equity", FIRST, "volatility")
    assert vol.realized == pytest.approx(math.sqrt(12) * np.std(months, ddof=1), rel=1e-10)
    # The market aggregate's volatility is the class's.
    of_market = _one(scored, "agg_vol_long_gjr_skewt", "us_market", FIRST, "volatility")
    assert of_market.realized == vol.realized and of_market.forecast == vol.forecast


def test_a_forecast_is_read_in_the_realized_figures_units(
    scored: CS.CmaScored, run_dir: Path
) -> None:
    """The return is the figure's log rate μ, and the volatility √(252 V/h)."""
    cma = pq.read_table(run_dir / "cma.parquet").to_pylist()
    mu, vol = next(
        (json.loads(r["assumptions"])["mu_log"], json.loads(r["assumptions"])["volatility"])
        for r in cma
        if r["series_code"] == "ac_cma_yield_rolldown"
        and r["asset_class_code"] == "ust_long"
        and r["origin_date"] == FIRST
    )
    assert _one(
        scored, "ac_cma_yield_rolldown", "ust_long", FIRST, "return"
    ).forecast == pytest.approx(mu, rel=1e-12)
    got = _one(scored, "ac_vol_long_sample", "ust_long", FIRST, "volatility")
    assert got.forecast == pytest.approx(math.sqrt(vol["variance"]), rel=1e-12)


def test_a_treasury_buckets_realized_return_is_its_twelve_months(scored: CS.CmaScored) -> None:
    classes = C.asset_class_returns(
        FixtureSource(READS_DIR),
        D(2023, 8, 1),
        D(2024, 7, 31),
        short_model().config.asset_classes,  # type: ignore[union-attr]
    )
    months = classes.series("ust_long").r
    assert months.size == 12
    v = _one(scored, "ac_cma_yield_rolldown", "ust_long", FIRST, "return")
    assert v.realized == pytest.approx(float(months.sum()), rel=1e-12)


def test_a_closed_etfs_class_has_zero_after_its_last_bar(scored: CS.CmaScored) -> None:
    """1043, the REIT proxy, closed on 2024-09-30: its window from 2023-10-31 holds eleven
    months and then October's zero."""
    source = FixtureSource(READS_DIR)
    prices = source.prices(D(2023, 11, 1), D(2024, 10, 31), [1043]).table
    rows = list(zip(prices["trade_date"].to_pylist(), prices["total_return"].to_pylist(),
                    strict=True))  # fmt: skip
    assert max(d for d, _ in rows) == D(2024, 9, 30)
    months = [*_months_of(rows), 0.0]
    assert len(months) == 12
    v = _one(scored, "ac_cma_trailing", "reits", D(2023, 10, 31), "volatility")
    assert v.realized == pytest.approx(math.sqrt(12) * np.std(months, ddof=1), rel=1e-10)


def test_a_pending_members_window_is_pending_until_fus_return_arrives(
    scored: CS.CmaScored, run_dir: Path
) -> None:
    """1006's last bar is 2024-08-30 with no return from fu: every window of the market
    holding the session after it is pending, US equity's with it, and a Treasury bucket's
    is not. With the return loaded the next score resolves them."""
    held = D(2023, 9, 29)  # its window runs to September 2024
    for series, entity, quantity in (
        ("ac_cma_building_block_exval", "us_equity", "return"),
        ("agg_vol_long_gjr_skewt", "us_market", "volatility"),
    ):
        v = _one(scored, series, entity, held, quantity)
        assert v.pending and v.realized is None
        assert not _one(scored, series, entity, FIRST, quantity).pending
    assert not _one(scored, "ac_cma_cash", "cash", held, "return").pending
    rows = pa.concat_tables(scored.targets).to_pylist()
    market = {r["origin_date"]: r for r in rows if r["entity_code"] == "us_market"}
    assert market[held]["pending_reason"] == "member_pending"
    assert market[held]["realized_variance"] is None and not market[FIRST]["pending"]

    source = FixtureSource(READS_DIR)
    _fu_return_for_1006(source)
    after = _scored(run_dir, source)
    assert not any(v.pending for v in after.vintages["short_cma@1"])
    was = _one(scored, "ac_cma_building_block_exval", "us_equity", FIRST, "return")
    assert _one(after, was.series, was.entity, FIRST, "return") == was
    resolved = _one(after, was.series, was.entity, held, "return")
    assert resolved.realized is not None


def test_a_window_is_scored_only_once_it_has_closed(run_dir: Path) -> None:
    """The window from 2023-07-31 closes on 2024-07-31, both its twelfth month-end and
    session t + 252: nothing the day before, and from August nothing yet."""
    before = _scored(run_dir, as_of=D(2024, 7, 30))
    assert not before.vintages and not before.targets and before.not_matured > 0
    at = _scored(run_dir, as_of=D(2024, 7, 31))
    assert {v.origin for v in at.vintages["short_cma@1"]} == {FIRST}
    assert {v.matured_on for v in at.vintages["short_cma@1"]} == {D(2024, 7, 31)}


def test_the_later_of_the_last_month_end_and_session_t_plus_h_closes_a_window() -> None:
    windows, _ = CS.Windows.read(FixtureSource(READS_DIR), D(2023, 1, 3), AS_OF)
    days = windows.calendar.sessions
    for origin in (D(2023, 2, 28), D(2023, 9, 29), D(2023, 12, 29)):
        got = windows.end(origin, 252)
        assert got is not None
        last_month, closed = got
        assert (last_month.year, last_month.month) == (origin.year + 1, origin.month)
        assert closed == max(last_month, days[days.index(origin) + 252])
    # Twelve months after 2024-01-31 have closed by the as-of; session t + 252 has not.
    assert D(2025, 1, 31) in windows.month_ends
    assert windows.end(D(2024, 1, 31), 252) is None
    with pytest.raises(InputError, match="month-end"):
        windows.end(D(2024, 1, 30), 252)


def test_nothing_after_the_windows_moves_a_score(scored: CS.CmaScored, run_dir: Path) -> None:
    """Prices after the as-of are not read: they change no realized figure."""
    source = FixtureSource(READS_DIR)
    as_of = D(2024, 7, 31)
    clean = _scored(run_dir, as_of=as_of)
    prices = source.table("prices")
    late = pc.greater(prices["trade_date"], pa.scalar(as_of, pa.date32()))
    i = prices.schema.get_field_index("total_return")
    moved = pc.if_else(late, pc.add(prices["total_return"], 0.01), prices["total_return"])
    source.replace("prices", prices.set_column(i, "total_return", moved))
    assert _scored(run_dir, source, as_of).vintages == clean.vintages
    # And a later as-of gives the windows already closed the same figures.
    later = {(v.series, v.entity, v.quantity): v for v in scored.vintages["short_cma@1"]
             if v.origin == FIRST}  # fmt: skip
    assert later == {(v.series, v.entity, v.quantity): v for v in clean.vintages["short_cma@1"]}


def test_the_aggregates_a_year_at_a_time_give_the_targets_of_one_read() -> None:
    source = FixtureSource(READS_DIR)
    start, end = D(2023, 3, 1), AS_OF
    whole = aggregates(source, start, end)
    history, members = target_history(source, start, end)
    assert history.sessions == whole.sessions and history.weights.num_rows < 200
    fu = source.delisting_returns([1005, 1006], start, end).table
    requests = [
        (name, origin, h)
        for name in ("market", "size_1", "size_3", "size_5")
        for origin, h in ((D(2023, 9, 29), 252), (D(2023, 12, 20), 21), (D(2024, 6, 3), 63))
    ]
    one = aggregate_targets(whole, fu, requests, AS_OF)
    two = aggregate_targets(history, fu, requests, AS_OF, members=members)
    assert one.table.equals(two.table)
    assert one.table["n_members"].to_pylist()[0] > 0


# ---------------------------------------------------------------------------------------
# What a score run and a report write
# ---------------------------------------------------------------------------------------


def test_a_score_run_writes_the_record_and_the_aggregates_targets(
    run_dir: Path, tmp_path: Path, scored: CS.CmaScored
) -> None:
    model = short_model()
    source = SourceSpec(fixture=READS_DIR)
    got = S.score(
        [run_dir], AS_OF, source, tmp_path, "research", git_sha=SHA, models={model.spec: model}
    )
    assert got.targets is not None and set(got.targets["outputs"]) == {"aggregate_target"}
    targets = pq.read_table(Path(got.targets["artifact"]) / "aggregate_target.parquet")
    assert targets.num_rows == 6 * 6  # six aggregates at the six closed windows
    manifest = json.loads((Path(got.targets["artifact"]) / "manifest.json").read_text())
    assert manifest["model"] is None
    assert manifest["counts"]["pending"] == {"member_pending": sum(targets["pending"].to_pylist())}

    accuracy = pq.read_table(Path(got.models[0]["artifact"]) / "accuracy.parquet").to_pylist()
    levels = {r["level"] for r in accuracy}
    assert levels == {"asset_class", "aggregate"}
    assert {r["origin_month"] for r in accuracy} == {D(2023, m, 1) for m in range(7, 13)}
    # The aggregates' variance is scored on daily returns too: V over the window's covered
    # sessions against the target's realized variance.
    row = next(r for r in targets.to_pylist() if r["entity_code"] == "us_size_1"
               and r["origin_date"] == FIRST)  # fmt: skip
    forecast = _one(scored, "agg_vol_long_gjr_skewt", "us_size_1", FIRST, "volatility").forecast
    qlike = next(
        r["value"]
        for r in accuracy
        if (r["measure"], r["slice"], r["entity_code"]) == ("qlike", "all", "us_size_1")
        and r["origin_month"] == D(2023, 7, 1)
    )
    ratio = row["realized_variance"] / forecast**2
    assert qlike == pytest.approx(ratio - math.log(ratio) - 1.0, rel=1e-9)
    made = json.loads((Path(got.models[0]["artifact"]) / "manifest.json").read_text())
    names = {x["code"] for x in made["limitations"]}
    assert "track_record" in names and "regimes_not_sliced" not in names
    again = S.score(
        [run_dir], AS_OF, source, tmp_path, "research", git_sha=SHA, models={model.spec: model}
    )
    assert [m["status"] for m in again.models] == ["written_before"]


def test_a_cma_models_report_is_a_record_without_a_verdict(run_dir: Path, tmp_path: Path) -> None:
    model = short_model()
    got = RP.report(
        [run_dir],
        AS_OF,
        SourceSpec(fixture=READS_DIR),
        tmp_path,
        git_sha=SHA,
        models={model.spec: model},
    )
    doc = RP.check_report(got.path)
    assert got.verdicts == [] and doc["comparisons"] == [] and doc["promotion"] == []
    assert doc["evaluation"]["test"] == "none"
    record = doc["without_significance"]["cma"]["record"]
    row = next(r for r in record if r["series_code"] == "ac_cma_yield_rolldown"
               and r["entity_code"] == "ust_long")  # fmt: skip
    assert row["benchmark"] == "ac_cma_trailing" and row["n_common"] == row["n_origins"] == 6
    assert row["mean_error_nw_se"] is None  # six vintages, eleven lags
    assert not {k for r in record for k in r if k.startswith("p_") or k in ("p", "verdict")}
    text = (got.path / "report.md").read_text(encoding="utf-8")
    assert "| ac_cma_yield_rolldown | ust_long | 252 | return |" in text
    assert "## Verdicts" not in text


def test_a_run_with_no_closed_window_is_refused(run_dir: Path, tmp_path: Path) -> None:
    model = short_model()
    for make in (
        lambda: S.score([run_dir], D(2024, 3, 15), SourceSpec(fixture=READS_DIR), tmp_path,
                        "research", git_sha=SHA, models={model.spec: model}),
        lambda: RP.report([run_dir], D(2024, 3, 15), SourceSpec(fixture=READS_DIR), tmp_path,
                          git_sha=SHA, models={model.spec: model}),
    ):  # fmt: skip
        with pytest.raises(InputError, match="nothing has matured"):
            make()
