"""Return forecasts against their targets (test strategy §6; norn#88, A8-6; ADR 0007;
methodology §9.5). Hand-built forecasts whose figures are written out, then the golden
return run scored and reported."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from golden import EXPECTED_DIR, READS_DIR
from norn import library as L
from norn import report as R
from norn import scoring as S
from norn.errors import InputError
from norn.evaluation import generic as G
from norn.evaluation import model as M
from norn.evaluation import returns as RT
from norn.evaluation.model import Target
from norn.run import SourceSpec

D = date
O1, O2, O3 = D(2024, 1, 31), D(2024, 2, 29), D(2024, 3, 28)
H = 21
COVERED = np.ones(H, dtype=bool)
BASELINES = {"capm": (RT.ZERO_EXCESS, "mean"), "mean": (RT.ZERO_EXCESS,)}
ZERO = 0.004

#: y by origin and security (1, 2, 3); security 4 is pending, 5 refused.
Y = {O1: (0.03, -0.01, 0.02), O2: (-0.02, 0.01, 0.00), O3: (0.05, 0.00, 0.01)}
#: M̂ by series, origin and security; "mean" has no forecast of security 3.
FORECAST = {
    "capm": {O1: (0.02, 0.00, 0.01), O2: (0.00, 0.01, 0.02), O3: (0.03, 0.02, 0.01)},
    "mean": {O1: (-0.01, 0.01), O2: (0.01, 0.02), O3: (0.00, 0.03)},
}


def _rows() -> list[dict[str, Any]]:
    out = []
    for series, by_origin in FORECAST.items():
        for o, values in by_origin.items():
            for sid, m in [*enumerate(values, 1), (4, 0.01), (5, 0.01)]:
                out.append(
                    {
                        "series_code": series,
                        "level": "security",
                        "entity_code": None,
                        "security_id": sid,
                        "origin_date": o,
                        "horizon_sessions": H,
                        "provenance": "backfilled",
                        "input_dq": sid == 2,
                        "fallback": False,
                        "expected": m,
                        "sd": 0.015,
                        "zero": ZERO,
                    }
                )
    return out


def _lookup() -> dict[M.Key, Target]:
    out: dict[M.Key, Target] = {}
    for o, values in Y.items():
        for sid, y in enumerate(values, 1):
            out[("security", None, sid, o, H)] = Target(D(2024, 5, 1), False, y, 1e-4, COVERED)
        out[("security", None, 4, o, H)] = Target(D(2024, 5, 1), True, None, None, None)
        out[("security", None, 5, o, H)] = Target(D(2024, 5, 1), False, None, 1e-4, COVERED)
    return out


@pytest.fixture(scope="module")
def pairs() -> RT.ReturnPairs:
    return RT.pair_returns(pa.Table.from_pylist(_rows()), _lookup())


def _one(rows: list[dict[str, Any]], **where: Any) -> dict[str, Any]:
    found = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(found) == 1, where
    return found[0]


def test_a_months_measures_by_hand(pairs: RT.ReturnPairs) -> None:
    rows = RT.return_rows(pairs, baselines=BASELINES).to_pylist()

    def value(measure: str, series: str = "capm", slice_: str = "all") -> Any:
        return _one(
            rows, series_code=series, slice=slice_, origin_month=D(2024, 1, 1), measure=measure
        )

    # January, CAPM: errors 0.01, −0.01, 0.01.
    r = value("msfe")
    assert r["value"] == pytest.approx(1e-4)
    assert (r["n"], r["n_pending"], r["n_refused"], r["n_flagged_input"]) == (3, 1, 1, 1)
    assert value("mae")["value"] == pytest.approx(0.01)
    # Excess of forecast 0.016, −0.004, 0.006; of realized 0.026, −0.014, 0.016.
    assert value("hit_rate")["value"] == 1.0
    assert value("ic")["value"] == pytest.approx(np.corrcoef([2, 0, 1], [3, -1, 2])[0, 1])
    assert value("rank_ic")["value"] == pytest.approx(1.0)
    assert value("interval_coverage_68")["value"] == 1.0
    # Against F: (0.026² + 0.014² + 0.016²) = 1.128e-3; against the mean, over securities
    # 1 and 2: 2e-4 of (0.04² + 0.02²) = 2e-3.
    r2 = value(f"oos_r2_vs_{RT.ZERO_EXCESS}")
    assert r2["value"] == pytest.approx(1 - 3e-4 / 1.128e-3) and r2["n"] == 3
    r2 = value("oos_r2_vs_mean")
    assert r2["value"] == pytest.approx(1 - 2e-4 / 2e-3) and r2["n"] == 2
    # Two securities are too few to correlate; the mean series is not compared with itself.
    assert value("ic", "mean")["value"] is None
    assert not [r for r in rows if r["series_code"] == "mean" and r["measure"] == "oos_r2_vs_mean"]


def test_the_tests_are_over_origins(pairs: RT.ReturnPairs) -> None:
    losses = RT.ReturnLosses(BASELINES)
    losses.add(pairs)
    rows = losses.comparisons(0.05)
    f, d_zero, d_mean = [], [], []
    for o, y in Y.items():
        ya, m = np.array(y), np.array(FORECAST["capm"][o])
        ours, theirs = (ya - m) ** 2, (ya - ZERO) ** 2
        f.append(np.mean(theirs - (ours - (ZERO - m) ** 2)))
        d_zero.append(np.mean(ours - theirs))
        d_mean.append(np.mean(ours[:2] - (ya[:2] - np.array(FORECAST["mean"][o])) ** 2))
    # h = 21 at month-ends: the floor is 0 lags; ⌊4(3/100)^(2/9)⌋ = 1.
    cw = _one(rows, challenger="capm", benchmark=RT.ZERO_EXCESS, slice="all")
    want = G.clark_west_adjusted(f, lags=1)
    assert (cw["test"], cw["hac_lags"], cw["n_origins"]) == ("clark_west", 1, 3)
    assert (cw["statistic"], cw["p"]) == pytest.approx((want.statistic, want.p_value))
    assert cw["mean_difference"] == pytest.approx(np.mean(d_zero))
    dm = _one(rows, challenger="capm", benchmark="mean", slice="all")
    want_dm = G.diebold_mariano(d_mean, lags=1, horizon=1)
    assert dm["test"] == "diebold_mariano"
    assert (dm["statistic"], dm["p"]) == pytest.approx((want_dm.statistic, want_dm.p_less))
    assert dm["oos_r2"] == pytest.approx(1 - dm["msfe_challenger"] / dm["msfe_benchmark"])
    # A run's statistics carry the same figures, by name.
    stats = {(r["series_code"], r["name"]): r["value"] for r in losses.table().to_pylist()}
    assert stats[("capm", "clark_west_p_vs_zero_excess_h21_backfilled")] == cw["p"]
    assert stats[("capm", "diebold_mariano_p_vs_mean_h21_backfilled")] == dm["p"]
    assert stats[("capm", "pending_share_h21_backfilled")] == pytest.approx(0.2)


def test_clark_wests_f_from_a_cross_section_is_the_series_test() -> None:
    rng = np.random.default_rng(3)
    y, m, b = rng.normal(size=(3, 40))
    f = (y - b) ** 2 - ((y - m) ** 2 - (b - m) ** 2)
    assert G.clark_west_adjusted(f, lags=3) == G.clark_west(y, m, b, lags=3)


def test_an_origin_in_two_months_and_a_bad_forecast_are_refused(pairs: RT.ReturnPairs) -> None:
    losses = RT.ReturnLosses(BASELINES)
    losses.add(pairs)
    losses.add(pairs)
    with pytest.raises(InputError, match="two months"):
        losses.comparisons(0.05)
    bad = [{**r, "sd": 0.0} for r in _rows()]
    with pytest.raises(InputError, match="positive sd"):
        RT.pair_returns(pa.Table.from_pylist(bad), _lookup())


# ---------------------------------------------------------------------------------------
# The golden return run
# ---------------------------------------------------------------------------------------

AS_OF = D(2025, 1, 31)
RET_RUN = EXPECTED_DIR / "golden_ret.1"


@pytest.fixture(scope="module")
def models() -> dict[str, Any]:
    files = [EXPECTED_DIR / f"golden_{n}-1.json" for n in ("vol", "cma", "ret")]
    return {m.spec: m for m in map(L.load_model_file, files)}


def test_the_golden_return_run_is_scored_at_its_month_ends(
    tmp_path: Path, models: dict[str, Any]
) -> None:
    result = S.score(
        [RET_RUN], AS_OF, SourceSpec(fixture=READS_DIR), tmp_path, "research",
        git_sha="0" * 40, models=models,
    )  # fmt: skip
    (one,) = result.models
    assert one["months"] == [f"2024-{m:02d}" for m in range(1, 13)]
    path = Path(one["artifact"])
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["model"]["name"] == "golden_ret"
    assert {x["code"] for x in manifest["limitations"]} >= {"return_measures_partial"}
    (file,) = [e["path"] for e in manifest["outputs"] if e["dataset"] == "accuracy"]
    accuracy = pq.read_table(path / file).to_pylist()

    # One cell, by hand from the run's rows and the targets the run wrote.
    assert result.targets is not None
    of = Path(result.targets["artifact"])
    targets = {
        (r["security_id"], r["horizon_sessions"]): r["realized_log_return"]
        for f in sorted(of.rglob("security_target/**/*.parquet"))
        for r in pq.read_table(f).to_pylist()
        if r["origin_date"] == O1 and not r["pending"]
    }
    rows = [
        r
        for f in sorted(RET_RUN.rglob("security_monthend/**/*.parquet"))
        for r in pq.read_table(f).to_pylist()
        if r["origin_date"] == O1
        and r["series_code"] == "sec_ret_capm"
        and r["horizon_sessions"] == 63
    ]
    pairs = [
        (targets[(r["security_id"], 63)], r["exp_log_return"], r["rf_component"])
        for r in rows
        if targets.get((r["security_id"], 63)) is not None
    ]
    y, m, zero = np.array(pairs).T
    got = _one(
        accuracy,
        series_code="sec_ret_capm",
        horizon_sessions=63,
        slice="all",
        origin_month=D(2024, 1, 1),
        measure=f"oos_r2_vs_{RT.ZERO_EXCESS}",
    )
    assert got["n"] == len(pairs)
    want = 1 - ((y - m) ** 2).sum() / ((y - zero) ** 2).sum()
    assert got["value"] == pytest.approx(want, abs=1e-6)  # stored returns are float32
    # The slices are the variance model's reviews: every bucket is there.
    assert {f"size_{k}" for k in range(1, 6)} <= {r["slice"] for r in accuracy}


def test_a_month_of_a_return_run_is_whole_with_its_month_end(models: dict[str, Any]) -> None:
    run = S.read_run(RET_RUN, models)
    sessions = [D(2024, 1, d) for d in (29, 30, 31)] + [D(2024, 2, d) for d in (1, 28, 29)]
    sessions += [D(2024, 3, 1)]
    months = [D(2024, 1, 1), D(2024, 2, 1)]
    S.check_whole_months([run], months, sessions, sessions[-1], D(2024, 1, 2))
    sessions[2] = D(2024, 1, 30)
    del sessions[1]  # a calendar whose January ends on the 30th, an origin the run lacks
    with pytest.raises(InputError, match="2024-01-30"):
        S.check_whole_months([run], months, sessions, sessions[-1], D(2024, 1, 2))


def test_the_report_of_a_return_model(tmp_path: Path, models: dict[str, Any]) -> None:
    got = R.report(
        [RET_RUN], AS_OF, SourceSpec(fixture=READS_DIR), tmp_path,
        git_sha="0" * 40, models=models, months=(D(2024, 1, 1), D(2024, 6, 1)),
    )  # fmt: skip
    doc = R.check_report(got.path)
    assert doc["evaluation"]["loss"] == "squared_error"
    assert doc["evaluation"]["benchmarks"]["sec_ret_capm"] == [
        "zero_excess",
        "sec_ret_shrunk_mean",
    ]
    verdicts = {(v["challenger"], v["benchmark"], v["horizon_sessions"]) for v in doc["verdicts"]}
    assert ("sec_ret_capm", "sec_ret_shrunk_mean", 63) in verdicts
    assert ("sec_ret_shrunk_mean", "zero_excess", 126) in verdicts
    for r in doc["comparisons"]:
        if r["verdict"] == "beats":
            assert r["oos_r2"] > 0 and r["p"] < 0.05
        assert r["hac_lags"] is None or r["hac_lags"] >= math.ceil(r["horizon_sessions"] / 21) - 1
    # Without a market history no rule is met.
    assert {p["result"] for p in doc["promotion"]} <= {"does_not_meet", "not_evaluated"}
    assert doc["measures"] and doc["without_significance"]["volatility"] == []
    md = (got.path / "report.md").read_text(encoding="utf-8")
    assert "R² out of sample" in md and "## Measures" in md
