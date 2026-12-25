"""The evaluation report a promotion rests on (norn#35, A8-5; ADR 0003 decisions 6-7,
ADR 0007; methodology §9.3, §9.8).

Hand-built forecasts fix the whole-period comparison: the pooled Diebold–Mariano test
over the months, its lags, the slices and the provenances apart. The golden run fixes
the report: it rests on what it names, it is the same bytes twice, and over one month
it agrees with the score run's stored test.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from golden import EXPECTED_DIR, READS_DIR, golden_model
from norn import report as R
from norn import scoring as S
from norn.artifacts.writer import sha256_file
from norn.cli import main
from norn.errors import ExitCode, InputError, UsageError
from norn.evaluation import generic as G
from norn.evaluation import model as M
from norn.evaluation.model import Target
from norn.run import SourceSpec
from test_evaluation_model import LOOKUP, O1, O2, O3, _forecasts, _frow

D = date
LN2 = math.log(2.0)
GOLDEN_RUN = EXPECTED_DIR / "golden_vol.1"
MODEL_FILE = EXPECTED_DIR / "golden_vol-1.json"
AS_OF = D(2025, 1, 31)
BENCH = {"vol_garch": "vol_ewma"}

# The March example of test_evaluation_model, moved a month on: April's d̄_t are
# March's, origin for origin.
A1, A2, A3 = D(2024, 4, 1), D(2024, 4, 2), D(2024, 4, 3)
APRIL = {O1: A1, O2: A2, O3: A3, D(2024, 3, 7): D(2024, 4, 4)}


def _april() -> tuple[pa.Table, dict[M.Key, Target]]:
    rows = _forecasts().to_pylist()
    for r in rows:
        r["origin_date"] = APRIL[r["origin_date"]]
    lookup = {
        (lv, e, s, APRIL[o], h): replace(t, matured_on=APRIL[t.matured_on])
        for (lv, e, s, o, h), t in LOOKUP.items()
    }
    return pa.Table.from_pylist(rows), lookup


def _one(rows: list[dict[str, Any]], **where: Any) -> dict[str, Any]:
    hit = [r for r in rows if all(r[k] == v for k, v in where.items())]
    assert len(hit) == 1, (where, hit)
    return hit[0]


def test_a_period_pools_the_months_origin_by_origin() -> None:
    losses = M.period_losses(_forecasts(), LOOKUP, benchmark_of=BENCH)
    april, lookup = _april()
    losses.merge(M.period_losses(april, lookup, benchmark_of=BENCH))
    rows = M.comparisons(losses, cadence="daily", alpha=0.05)
    r = _one(rows, challenger="vol_garch", slice="all", provenance="live")
    # d̄_t over the six origins (test_evaluation_model's March, twice):
    d = [(LN2 - 1) / 2, (0.5 - LN2) / 2, -0.5] * 2
    # T = 6; ℓ = max(h − 1 = 0, ⌊4(0.06)^{2/9}⌋ = 2) = 2.
    assert r["hac_lags"] == 2
    expected = G.diebold_mariano(d, lags=2, horizon=1)
    assert r["dm_stat"] == pytest.approx(expected.statistic, rel=1e-12)
    assert r["dm_p_less"] == pytest.approx(expected.p_less, rel=1e-12)
    # Mean L_Q′ over the twelve pairs: garch (5 + 2 ln2)/6, ewma (6.5 + 2 ln2)/6 a month.
    assert r["qlike_prime_challenger"] == pytest.approx((5 + 2 * LN2) / 6, rel=1e-14)
    assert r["qlike_prime_benchmark"] == pytest.approx((6.5 + 2 * LN2) / 6, rel=1e-14)
    assert r["mean_difference"] == pytest.approx(-0.25, rel=1e-14)
    assert (r["n_origins"], r["n_pairs"], r["n_scored"], r["n_pending"], r["n_refused"]) == (
        6, 12, 12, 2, 2,
    )  # fmt: skip
    assert r["verdict"] == ("beats" if expected.p_less < 0.05 else "does_not_beat")
    assert r["benchmark"] == "vol_ewma" and r["horizon_sessions"] == 1
    # A benchmark is compared with nothing.
    assert not [x for x in rows if x["challenger"] == "vol_ewma"]


def test_a_period_is_not_the_mean_of_its_months() -> None:
    """The test over the period is one test over every origin, not a pooled monthly
    figure: over March alone T = 3 and ℓ = 1."""
    march = M.comparisons(
        M.period_losses(_forecasts(), LOOKUP, benchmark_of=BENCH), cadence="daily", alpha=0.05
    )
    r = _one(march, challenger="vol_garch", slice="all", provenance="live")
    expected = G.diebold_mariano([(LN2 - 1) / 2, (0.5 - LN2) / 2, -0.5], lags=1, horizon=1)
    assert (r["hac_lags"], r["n_origins"]) == (1, 3)
    assert r["dm_stat"] == pytest.approx(expected.statistic, rel=1e-12)
    # It agrees with the month's stored test.
    stored = [
        x
        for x in M.variance_accuracy(
            _forecasts(), LOOKUP, benchmark_of=BENCH, cadence="daily"
        ).to_pylist()
        if x["series_code"] == "vol_garch" and x["slice"] == "all"
    ]
    assert _one(stored, measure="dm_stat_vs_benchmark")["value"] == pytest.approx(r["dm_stat"])
    assert _one(stored, measure="dm_p_vs_benchmark")["value"] == pytest.approx(r["dm_p_less"])


def test_live_and_backfilled_apart_and_the_fallback_slices() -> None:
    """March live, April backfilled with security 1's rows served by the fallback."""
    april, lookup = _april()
    rows = april.to_pylist()
    for r in rows:
        r["provenance"] = "backfilled"
        r["fallback"] = r["security_id"] == 1
    losses = M.period_losses(_forecasts("live"), LOOKUP, benchmark_of=BENCH)
    losses.merge(M.period_losses(pa.Table.from_pylist(rows), lookup, benchmark_of=BENCH))
    out = M.comparisons(losses, cadence="daily", alpha=0.05)
    live = _one(out, challenger="vol_garch", slice="all", provenance="live")
    back = _one(out, challenger="vol_garch", slice="all", provenance="backfilled")
    assert live["n_pairs"] == back["n_pairs"] == 6  # each its own, never twelve
    assert live["n_origins"] == back["n_origins"] == 3
    assert live["dm_stat"] == pytest.approx(back["dm_stat"], rel=1e-12)
    without = _one(out, challenger="vol_garch", slice="fallback_without", provenance="backfilled")
    with_ = _one(out, challenger="vol_garch", slice="fallback_with", provenance="backfilled")
    assert (without["n_pairs"], with_["n_pairs"]) == (3, 3)  # security 2, security 1
    # Security 2's d at A1, A2, A3: 0, ½ − ln2, −ln2 (garch 1|1, 1|1, ½|0 against ewma
    # 1|1, 2|1, 1|0, as σ̂²|RV).
    assert without["mean_difference"] == pytest.approx((0.5 - 2 * LN2) / 3, rel=1e-12)
    # Security 1's: ln2 − 1, 0, ln4 + 1 − (ln2 + 2) = ln2 − 1 (garch 2|2, 1|1, 4|4
    # against ewma 1|2, 1|1, 2|4).
    assert with_["mean_difference"] == pytest.approx((2 * LN2 - 2) / 3, rel=1e-12)
    assert not [r for r in out if r["provenance"] == "live" and r["slice"] == "fallback_with"]


def test_an_h_session_comparison_uses_at_least_h_minus_1_lags() -> None:
    origins = [D(2024, 1, 2) + (D(2024, 1, 3) - D(2024, 1, 2)) * k for k in range(40)]
    rows, lookup = [], {}
    for k, o in enumerate(origins):
        for sid in (1, 2):
            rv = 1.0 + 0.3 * math.sin(k + sid)
            lookup[("security", None, sid, o, 5)] = Target(o, False, 0.0, rv * 5, np.ones(5, bool))
            rows.append(_frow("vol_ewma", sid, o, 1.0, "live", h=5))
            rows.append(_frow("vol_garch", sid, o, rv * (1 + 0.05 * math.cos(k)), "live", h=5))
    for r in rows:
        r["input_dq"] = False
    out = M.comparisons(
        M.period_losses(pa.Table.from_pylist(rows), lookup, benchmark_of=BENCH),
        cadence="daily",
        alpha=0.05,
    )
    r = _one(out, challenger="vol_garch", slice="all", provenance="live")
    assert r["hac_lags"] >= 4 and r["n_origins"] == 40
    assert r["verdict"] in M.VERDICTS


def test_a_period_refuses_an_origin_twice_and_another_benchmark() -> None:
    losses = M.period_losses(_forecasts(), LOOKUP, benchmark_of=BENCH)
    with pytest.raises(InputError, match="two months"):
        losses.merge(M.period_losses(_forecasts(), LOOKUP, benchmark_of=BENCH))
    with pytest.raises(InputError, match="same series"):
        losses.merge(M.period_losses(_forecasts(), LOOKUP, benchmark_of={}))
    for alpha in (0.0, 0.5, 1.2):
        with pytest.raises(InputError):
            M.comparisons(losses, cadence="daily", alpha=alpha)


def test_a_comparison_that_does_not_exist_is_not_testable() -> None:
    """Identical forecasts (every fallback row is the benchmark's): no variation, no test."""
    rows = [r for r in _forecasts().to_pylist() if r["series_code"] == "vol_ewma"]
    rows += [{**r, "series_code": "vol_garch"} for r in rows]
    out = M.comparisons(
        M.period_losses(pa.Table.from_pylist(rows), LOOKUP, benchmark_of=BENCH),
        cadence="daily",
        alpha=0.05,
    )
    r = _one(out, challenger="vol_garch", slice="all", provenance="live")
    assert (r["dm_stat"], r["dm_p_less"], r["verdict"]) == (None, None, "not_testable")
    assert r["mean_difference"] == 0.0


# ---------------------------------------------------------------------------------------
# The report over the golden run
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def model() -> Any:
    return golden_model()


def _report(out: Path, model: Any, **kw: Any) -> R.ReportResult:
    return R.report(
        [GOLDEN_RUN],
        AS_OF,
        SourceSpec(fixture=READS_DIR),
        out,
        git_sha="0" * 40,
        models={model.spec: model},
        **{"months": (D(2024, 12, 1), D(2025, 1, 1)), **kw},
    )


def test_the_report_names_what_it_rests_on_and_is_written_once(tmp_path: Path, model: Any) -> None:
    first = _report(tmp_path, model)
    assert first.written == "written"
    doc = R.check_report(first.path)
    manifest = json.loads((GOLDEN_RUN / "manifest.json").read_text())
    assert doc["model"] == manifest["model"]
    assert doc["runs"] == [
        {
            "run_id": manifest["run_id"],
            "manifest_sha256": sha256_file(GOLDEN_RUN / "manifest.json"),
            "provenance": "backfilled",
            "run_type": "backfill",
            "first_origin": "2024-01-02",
            "last_origin": "2025-01-31",
        }
    ]
    assert doc["as_of"] == "2025-01-31"
    assert doc["origins"]["months"] == ["2024-12", "2025-01"]
    assert (doc["origins"]["first"], doc["origins"]["last"]) == ("2024-12-02", "2025-01-30")
    counts = doc["counts"]
    assert set(counts) == {"by_provenance", "targets_pending", "forecasts_not_matured"}
    assert counts["by_provenance"]["backfilled"]["forecasts_scored"] > 0
    assert counts["forecasts_not_matured"] > 0
    assert doc["evaluation"]["alpha"] == 0.05
    assert doc["evaluation"]["benchmarks"] == {
        "sec_vol_garch_t": "sec_vol_ewma",
        "sec_vol_gjr_skewt": "sec_vol_ewma",
        "sec_vol_har_rv": "sec_vol_ewma",
    }
    assert all(i.get("read_at") is None for i in doc["inputs"]) and doc["inputs"]
    # Without a market history the rule cannot be met, and the long horizons claim nothing.
    assert {p["result"] for p in doc["promotion"]} <= {"does_not_meet", "not_evaluated"}
    assert "regimes_not_sliced" in {x["code"] for x in doc["limitations"]}
    assert doc["without_significance"]["volatility"] == []  # none matured since December
    assert doc["without_significance"]["cma"]["significance"] == "none claimed"
    slices = {(r["challenger"], r["slice"]) for r in doc["comparisons"]}
    assert ("sec_vol_garch_t", "fallback_without") in slices
    assert {r["provenance"] for r in doc["comparisons"]} == {"backfilled"}
    assert all(r["hac_lags"] is None or r["hac_lags"] >= r["horizon_sessions"] - 1
               for r in doc["comparisons"])  # fmt: skip
    md = (first.path / "report.md").read_text(encoding="utf-8")
    assert md.startswith("# Evaluation report: golden_vol@1")
    files = {p.name: p.read_bytes() for p in first.path.iterdir()}
    assert set(files) == {"report.json", "report.md"}
    # The same inputs: the same report, written once.
    again = _report(tmp_path, model)
    assert (again.report_id, again.written) == (first.report_id, "written_before")
    other = tmp_path / "other"
    remade = _report(other, model)
    assert remade.report_id == first.report_id
    assert {p.name: p.read_bytes() for p in remade.path.iterdir()} == files
    # Another level, another provenance: another report.
    assert _report(tmp_path, model, alpha=0.01, dry_run=True).report_id != first.report_id
    live = _report(tmp_path, model, provenance_of={manifest["run_id"]: "live"}, dry_run=True)
    assert live.report_id != first.report_id and live.written == "dry_run"
    assert not (tmp_path / live.report_id).exists()
    # An edited report is refused.
    edited = json.loads((first.path / "report.json").read_text())
    edited["evaluation"]["alpha"] = 0.1
    (other / first.report_id / "report.json").write_text(json.dumps(edited))
    with pytest.raises(InputError, match="not its content"):
        R.check_report(other / first.report_id)


def test_long_horizons_are_a_track_record_without_a_test(tmp_path: Path, model: Any) -> None:
    got = _report(tmp_path, model, months=(D(2024, 4, 1), D(2024, 5, 1)))
    doc = R.check_report(got.path)
    rows = {
        (r["challenger"], r["horizon_sessions"]): r
        for r in doc["without_significance"]["volatility"]
        if r["slice"] == "all"
    }
    # 126 sessions from both month-ends have passed, 252 from neither.
    assert set(rows) == {
        ("sec_vol_garch_t", 126),
        ("sec_vol_gjr_skewt", 126),
        ("sec_vol_har_rv", 63),
        ("sec_vol_har_rv", 126),
    }
    for (_, h), r in rows.items():
        assert not {"dm_stat", "dm_p_less", "verdict"} & set(r)
        # Two month-ends one step apart: at 63 and 126 sessions their windows overlap.
        assert (r["n_origins"], r["n_windows"]) == (2, 1), h
        assert r["qlike_prime_challenger"] is not None and r["n_pairs"] > 0
    tested = {(v["challenger"], v["horizon_sessions"]) for v in doc["verdicts"]}
    assert not tested & set(rows)
    assert not {(p["challenger"], p["horizon_sessions"]) for p in doc["promotion"]} & set(rows)
    md = (got.path / "report.md").read_text(encoding="utf-8")
    assert "| sec_vol_har_rv | 126 | all | backfilled | 2 | 1 |" in md


def test_over_one_month_the_report_is_the_score_runs_test(tmp_path: Path, model: Any) -> None:
    month = (D(2025, 1, 1), D(2025, 1, 1))
    doc = R.check_report(_report(tmp_path / "report", model, months=month).path)
    scored = S.score(
        [GOLDEN_RUN],
        AS_OF,
        SourceSpec(fixture=READS_DIR),
        tmp_path / "score",
        "research",
        git_sha="0" * 40,
        models={model.spec: model},
        months=month,
    ).summary()
    run = Path(scored["models"][0]["artifact"])
    manifest = json.loads((run / "manifest.json").read_text())
    accuracy = pa.concat_tables(
        pq.read_table(run / e["path"]) for e in manifest["outputs"] if e["dataset"] == "accuracy"
    ).to_pylist()
    stored = {
        (a["series_code"], a["horizon_sessions"], a["slice"], a["measure"]): a["value"]
        for a in accuracy
        if a["measure"] in ("dm_stat_vs_benchmark", "dm_p_vs_benchmark")
    }
    compared = 0
    for r in doc["comparisons"]:
        key = (r["challenger"], r["horizon_sessions"], r["slice"])
        if "/" in r["slice"]:
            continue  # the crossed cells are the report's alone
        if r["dm_stat"] is None:
            assert stored[(*key, "dm_stat_vs_benchmark")] is None
            continue
        assert stored[(*key, "dm_stat_vs_benchmark")] == pytest.approx(r["dm_stat"], rel=1e-12)
        assert stored[(*key, "dm_p_vs_benchmark")] == pytest.approx(r["dm_p_less"], rel=1e-12)
        compared += 1
    assert compared > 10


def test_a_report_is_of_one_model_version(tmp_path: Path, model: Any) -> None:
    with pytest.raises(UsageError, match="given twice"):
        R.report(
            [GOLDEN_RUN, GOLDEN_RUN], AS_OF, SourceSpec(fixture=READS_DIR), tmp_path,
            git_sha="0" * 40, models={model.spec: model},
        )  # fmt: skip
    with pytest.raises(UsageError, match=r"\(0, 0.5\)"):
        _report(tmp_path, model, alpha=0.5)


def test_norn_report_on_the_command_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--format", "json", "report", "--as-of", "2025-01-31",
            "--artifact", str(GOLDEN_RUN), "--fixture", str(READS_DIR),
            "--out", str(tmp_path), "--allow-dirty", "--from", "2025-01", "--to", "2025-01",
            "--model-file", str(MODEL_FILE),
        ]
    )  # fmt: skip
    payload = json.loads(capsys.readouterr().out)
    assert code == ExitCode.OK, payload
    assert payload["command"] == "report" and payload["status"] == "ok"
    assert payload["written"] == "written"
    assert Path(payload["report"]).is_file()
    assert {v["challenger"] for v in payload["verdicts"]} == {
        "sec_vol_garch_t", "sec_vol_gjr_skewt", "sec_vol_har_rv",
    }  # fmt: skip
