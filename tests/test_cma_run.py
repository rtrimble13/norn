"""``us_cma_v1``'s run (A5-3, norn#21; methodology §8, ``norn.cma_run``).

What could silently be wrong: a run whose figures at a month depend on where the run
started (the history read from the run's first origin, or a walk that does not cold
start as a longer one would); an ETF's or the market's state that is not the source
model's served row; a long-horizon variance stored per year where fafnir holds the
cumulative one; a CMA's arithmetic form or bands from another class's variance, or out
of fafnir's order; a cross-check weight that is not renormalized over the matrix; a
trailing history over a window with a month missing, or past t.
"""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import FIRST_ORIGIN, LAST_ORIGIN, READS_DIR, golden_cma_model
from norn import cma as C
from norn import cma_run as CR
from norn import run as RUN
from norn import walkforward as W
from norn.data import FixtureSource
from norn.errors import InputError, TrailingRefusal, UsageError
from norn.library import cma_series_by_class, load_model_file, model_file_text
from norn.model import UsCmaConfig
from norn.realized import Returns

T = date(2024, 6, 28)


def _config() -> UsCmaConfig:
    config = golden_cma_model().config
    assert isinstance(config, UsCmaConfig)
    return config


@pytest.fixture(scope="module")
def full() -> CR.Computed:
    return CR.compute_tables(
        FixtureSource(READS_DIR), _config(), FIRST_ORIGIN, LAST_ORIGIN, live=False
    )


def _rows(table: pa.Table, **match: object) -> list[dict[str, object]]:
    return [r for r in table.to_pylist() if all(r[k] == v for k, v in match.items())]


# -- The run as a whole --------------------------------------------------------------------


def test_one_month_gives_the_rows_a_longer_run_gives_at_that_month(full: CR.Computed) -> None:
    one = CR.compute_tables(FixtureSource(READS_DIR), _config(), date(2024, 6, 3), T, live=False)
    assert one.origins == [T]
    assert set(one.made.tables) == set(full.made.tables)
    for name, table in full.made.tables.items():
        at_t = table.filter(pc.equal(table["origin_date"], pa.scalar(T, pa.date32())))
        assert at_t.num_rows > 0, name
        assert one.made.tables[name].equals(at_t), name


def test_the_origins_are_the_month_ends_and_a_range_without_one_is_refused(
    full: CR.Computed,
) -> None:
    assert full.origins[0] == date(2024, 1, 31) and full.origins[-1] == date(2025, 1, 31)
    assert len(full.origins) == 13
    with pytest.raises(InputError, match="no month-end session"):
        CR.compute_tables(
            FixtureSource(READS_DIR), _config(), date(2024, 6, 3), date(2024, 6, 20), live=False
        )
    with pytest.raises(UsageError, match="first origin"):
        CR.compute_tables(FixtureSource(READS_DIR), _config(), date(2023, 12, 1), T, live=False)


# -- The CMAs ---------------------------------------------------------------------------


def _figures(full: CR.Computed) -> dict[tuple[str, str, date, int], dict[str, float]]:
    out: dict[tuple[str, str, date, int], dict[str, float]] = {}
    for r in full.made.tables["cma"].to_pylist():
        key = (r["series_code"], r["asset_class_code"], r["origin_date"], r["horizon_sessions"])
        out.setdefault(key, {})[r["statistic"]] = r["value"]
    return out


def test_every_figure_holds_fafnirs_order_and_its_forms(full: CR.Computed) -> None:
    figures = _figures(full)
    assert figures
    for key, s in figures.items():
        assert "exp_return_geo" in s, key
        geo = s["exp_return_geo"]
        if "volatility" in s:
            mu, s2 = math.log1p(geo), s["volatility"] ** 2
            assert s["exp_return_arith"] == pytest.approx(math.expm1(mu + s2 / 2), rel=1e-12)
            assert s["outcome_p05"] <= s["outcome_p25"] <= geo <= s["outcome_p75"]
            assert s["outcome_p75"] <= s["outcome_p95"] and geo <= s["exp_return_arith"]
        if "assumption_low" in s:
            assert s["assumption_low"] <= geo <= s["assumption_high"], key


def test_equitys_ex_valuation_total_stands_and_its_full_total_is_refused_short(
    full: CR.Computed,
) -> None:
    series = {k[0] for k in _figures(full) if k[1] == "us_equity"}
    # The fixture's 35 months hold no EY10 (120 months) and no 36-month trailing window.
    assert series == {CR.BUILDING_BLOCK_EXVAL}
    assert full.made.refused["valuation_history_short"] == 3 * len(full.origins)


def test_each_classes_series_are_the_ones_the_registry_offers_it(full: CR.Computed) -> None:
    """What a published version serves by default is chosen by class (norn#107): a class
    the run gives a figure the map lacks would be served its past average, unseen."""
    made: dict[str, set[str]] = {}
    for series, code, _, _ in _figures(full):
        if series != CR.TRAILING:
            made.setdefault(code, set()).add(series)
    by_class = cma_series_by_class(_config())
    # The fixture's history is too short for equity's valuation term.
    assert made.pop("us_equity") == {CR.BUILDING_BLOCK_EXVAL}
    assert by_class.pop("us_equity") == (CR.BUILDING_BLOCK, CR.BUILDING_BLOCK_EXVAL)
    assert made == {c: set(codes) for c, codes in by_class.items() if codes}


def test_a_cmas_variance_is_its_own_classes_long_horizon(full: CR.Computed) -> None:
    figures = _figures(full)
    long = full.made.tables["aggregate_forecast"]
    for r in long.to_pylist():
        if r["level"] != "asset_class":
            continue
        h, code = r["horizon_sessions"], r["entity_code"]
        series = {
            "us_equity": CR.BUILDING_BLOCK_EXVAL,
            "cash": CR.CASH,
        }.get(code, CR.YIELD_ROLLDOWN if code.startswith("ust_") else None)
        if series is None:
            continue  # an ETF class has no CMA in v1, only its benchmark
        got = figures[(series, code, r["origin_date"], h)]
        assert got["volatility"] ** 2 * h / C.SESSIONS_PER_YEAR == pytest.approx(
            r["variance"], rel=1e-12
        )


def test_the_long_horizons_are_cumulative_and_us_equity_is_the_markets(
    full: CR.Computed,
) -> None:
    long = full.made.tables["aggregate_forecast"].to_pylist()
    by = {(r["entity_code"], r["origin_date"], r["horizon_sessions"]): r for r in long}
    for (code, t, h), r in by.items():
        if code == "us_equity":
            assert r["variance"] == by[("us_market", t, h)]["variance"]
        if r["series_code"] == CR.VOL_LONG_SAMPLE:
            assert r["long_run_variance"] is None and r["blend_weight"] is None
            # The same s²_Y at every Y: the cumulative variance grows with h alone.
            assert r["variance"] / h == pytest.approx(by[(code, t, 756)]["variance"] / 756)
        else:
            assert r["blend_weight"] == pytest.approx(1.0 - 0.998 ** (h - 63), rel=1e-12)
            assert r["long_run_variance"] > 0.0
    levels = {(r["series_code"], r["level"]) for r in long}
    assert levels == {
        (CR.VOL_LONG_GJR, "asset_class"),
        (CR.VOL_LONG_SAMPLE, "asset_class"),
        (CR.AGG_VOL_LONG_GJR, "aggregate"),
    }
    assert {r["entity_code"] for r in long if r["level"] == "aggregate"} == {
        "us_market", *(f"us_size_{b}" for b in range(1, 6))
    }  # fmt: skip


def test_an_etf_proxys_state_is_the_source_models_served_row(full: CR.Computed) -> None:
    source = FixtureSource(READS_DIR)
    config = _config()
    classes = C.asset_class_returns(source, config.history_start, T, config.asset_classes)
    served = CR.walk_proxies(source, classes, [T], config)
    walked = W.run(source, T, T, security_ids=[1046])
    row = _rows(walked.rows, security_id=1046, model="gjr_skewt", horizon=1, origin=T)
    assert len(row) == 1
    state = served.states["intl_developed"][T]
    assert state.variance_next == row[0]["value"]
    assert state.series_code == config.long_volatility.source_series


def test_the_cross_check_lists_every_stated_class_and_renormalizes_over_the_matrix(
    full: CR.Computed,
) -> None:
    config = _config()
    stated = dict(config.reverse_optimization.ro_reference_weights)
    implied = full.made.tables["cma_implied"].to_pylist()
    for t in full.origins:
        rows = [r for r in implied if r["origin_date"] == t]
        assert {r["asset_class_code"] for r in rows} == set(stated)
        held = [r for r in rows if r["in_matrix"]]
        assert math.fsum(r["weight"] for r in held) == pytest.approx(1.0, abs=1e-12)
        for r in rows:
            assert r["reference_weight"] == stated[r["asset_class_code"]]
            assert r["delta"] == config.reverse_optimization.ro_delta
            if not r["in_matrix"]:
                assert r["weight"] is None and r["implied_excess"] is None
    # The closed ETF leaves the matrix once its delisting is known (2024-10-01).
    reits = {r["origin_date"]: r["in_matrix"] for r in implied if r["asset_class_code"] == "reits"}
    assert reits[date(2024, 9, 30)] and not reits[date(2024, 10, 31)]
    assert full.made.refused["delisted"] == 4


def test_the_covariance_is_each_origins_matrix_of_its_present_classes(
    full: CR.Computed,
) -> None:
    cov = full.made.tables["asset_class_covariance"]
    for t in full.origins:
        rows = _rows(cov, origin_date=t, series_code="ac_cov_lw")
        n = rows[0]["n_classes"]
        assert len(rows) == n * (n + 1) // 2
        assert "cash" not in {r["row_class_code"] for r in rows}


# -- The trailing history (§8.9) --------------------------------------------------------


def _months(n: int, gap: int | None = None) -> C.ClassReturns:
    ends = []
    y, m = 2010, 1
    for _ in range(n):
        ends.append(date(y, m, 28))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    rng = np.random.default_rng(7)
    r = rng.normal(0.006, 0.04, n)
    if gap is not None:
        r[gap] = math.nan
    return C.ClassReturns("x", tuple(ends), r, tuple(None for _ in range(n)))


def test_trailing_is_twelve_times_the_mean_and_variance_of_the_last_12y_months() -> None:
    rets = _months(50)
    got = C.trailing(rets, rets.month_end[45], 3)
    assert isinstance(got, C.Trailing)
    window = rets.r[10:46]
    assert got.mu == pytest.approx(12 * window.mean(), rel=1e-12)
    assert got.variance == pytest.approx(12 * window.var(ddof=1), rel=1e-12)
    assert (got.n_months, got.first_month) == (36, rets.month_end[10])
    assert got.horizon_sessions == 756


def test_trailing_reads_nothing_after_t() -> None:
    rets = _months(50)
    later = C.ClassReturns("x", rets.month_end, rets.r.copy(), rets.reason)
    later.r[46:] = 9.0
    a, b = C.trailing(rets, rets.month_end[45], 3), C.trailing(later, rets.month_end[45], 3)
    assert a == b


def test_trailing_refuses_a_short_history_and_a_missing_month_never_filled() -> None:
    short = C.trailing(_months(35), _months(35).month_end[34], 3)
    assert isinstance(short, C.TrailingRefused)
    assert short.reason is TrailingRefusal.SHORT_HISTORY
    # A missing first month: the history from the first return is one month short.
    first = _months(36, gap=0)
    assert C.trailing(first, first.month_end[35], 3).reason is TrailingRefusal.SHORT_HISTORY  # type: ignore[union-attr]
    holed = _months(50, gap=30)
    got = C.trailing(holed, holed.month_end[45], 3)
    assert isinstance(got, C.TrailingRefused) and got.reason is TrailingRefusal.MISSING_MONTH
    with pytest.raises(InputError, match="not a month-end"):
        C.trailing(holed, date(2011, 1, 3), 3)


# -- The aggregates' inputs --------------------------------------------------------------


def test_an_aggregate_is_covered_from_its_first_return_and_eligible_on_63() -> None:
    n = 200
    r = np.full(n, math.nan)
    r[20:] = 0.001
    valid = ~np.isnan(r)
    no = np.zeros(n, dtype=bool)
    ret = Returns(r, r, valid, no, no, no, no, np.zeros(n, dtype=np.int8), no)
    wf = CR._source_config(_config())
    got = CR.aggregate_inputs(-1, ret, wf)
    assert got is not None and got.aggregate and got.bars is None
    assert got.first_index == 20 and not got.covered[19] and got.covered[20]
    assert not got.ewma_eligible[20 + 61] and got.ewma_eligible[20 + 62]
    empty = Returns(np.full(n, math.nan), np.full(n, math.nan), no, no, no, no, no,
                    np.zeros(n, dtype=np.int8), no)  # fmt: skip
    assert CR.aggregate_inputs(-1, empty, wf) is None


# -- The command -------------------------------------------------------------------------


def test_a_cma_run_keeps_no_state_and_has_no_chunked_backfill(tmp_path: Path) -> None:
    model = golden_cma_model()
    source = RUN.SourceSpec(fixture=READS_DIR)
    with pytest.raises(UsageError, match="keeps no state"):
        RUN.compute(model, T, T, source, tmp_path, "research", state_dir=tmp_path,
                    allow_dirty=True)  # fmt: skip
    with pytest.raises(UsageError, match="keeps no state"):
        RUN.backfill(model, T, T, source, tmp_path, state_dir=tmp_path)


def test_a_cma_model_file_reads_back_as_its_version(tmp_path: Path) -> None:
    model = golden_cma_model()
    path = tmp_path / "golden_cma-1.json"
    path.write_text(model_file_text(model), encoding="utf-8")
    assert load_model_file(path) == model


def test_a_cma_run_is_reproduced_with_its_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from norn import reproduce

    monkeypatch.setenv("NORN_GIT_SHA", "0" * 40)
    model = golden_cma_model()
    source = RUN.SourceSpec(fixture=READS_DIR)
    made = RUN.compute(model, T, T, source, tmp_path / "out", "backfill")
    assert made.state is None and made.manifest["model"]["name"] == "golden_cma"
    assert {o["dataset"] for o in made.manifest["outputs"]} == {
        "cma", "cma_implied", "asset_class_covariance", "aggregate_forecast",
    }  # fmt: skip
    again = reproduce.reproduce(made.artifact / "manifest.json", source, model=model)
    assert again.report["same_run_id"] and again.report["leaving_state"] is None
