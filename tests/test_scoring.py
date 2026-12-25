"""The score run, thresholds and ``norn diagnose`` (norn#34, A8-4; ADR 0007 decisions 7-8;
methodology §6.5, §6.11, §9).

Hand-built examples fix the judging and the whole-run statistics; the golden fixture's
run (``golden_vol.1``) fixes how forecasts are read back from a run's files: the term
structure from the refit a row names, the EWMA state under a fallback, HAR's stored
horizons, and VaR's constants.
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
import pytest

from golden import EXPECTED_DIR, READS_DIR, golden_model
from norn import scoring as S
from norn.artifacts.manifest import diagnostics_block
from norn.artifacts.writer import sha256_file
from norn.cli import main
from norn.data import FixtureSource
from norn.errors import ExitCode, InputError, ThresholdBreach
from norn.evaluation import model as M
from norn.evaluation.model import Target
from norn.model import GARCH_V1
from norn.run import SourceSpec
from norn.volatility.garch import fitted_horizon_variance, horizon_variance

D = date
GOLDEN_RUN = EXPECTED_DIR / "golden_vol.1"
MODEL_FILE = EXPECTED_DIR / "golden_vol-1.json"
AS_OF = D(2025, 1, 31)
YES = np.array([True])


@pytest.fixture(scope="module")
def model() -> Any:
    return golden_model()


@pytest.fixture(scope="module")
def run(model: Any) -> S.ScoredRun:
    return S.read_run(GOLDEN_RUN, {model.spec: model})


@pytest.fixture(scope="module")
def sessions() -> list[date]:
    cal = FixtureSource(READS_DIR).calendar(D(2023, 12, 1), AS_OF).table
    return sorted(
        d for d, o in zip(cal["date"].to_pylist(), cal["is_open"].to_pylist(), strict=True) if o
    )


# ---------------------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------------------


def _rows(*rows: tuple[str, str, float | None]) -> pa.Table:
    return M._diagnostic_table(
        [
            {
                "series_code": "s",
                "origin_date": None,
                "scope": scope,
                "name": name,
                "level": "security",
                "entity_code": None,
                "value": value,
            }
            for scope, name, value in rows
        ]
    )


def test_judging_above_below_null_and_unthresholded() -> None:
    judged = M.judge(
        _rows(
            ("fit", "nonconverged_share", 0.06),  # above 0.05: breached
            ("fit", "nonconverged_share", 0.05),  # at it: not
            ("evaluation", "kupiec_p_99_h1_live", 0.004),  # below 0.01: breached
            ("evaluation", "kupiec_p_99_h1_backfilled", 0.5),
            ("evaluation", "mz_beta_gap_h21_live", None),  # no value: never breached
            ("evaluation", "qlike_h5_live", 3.0),  # no threshold
            ("output", "fallback_share", 0.3),
        ),
        M.DIAGNOSTICS_V1,
    ).to_pylist()
    assert [r["breached"] for r in judged] == [True, False, True, False, False, False, True]
    assert [r["threshold"] for r in judged] == [0.05, 0.05, 0.01, 0.01, 0.5, None, 0.25]
    found = M.breaches(M.judge(_rows(("fit", "nonconverged_share", 0.06)), M.DIAGNOSTICS_V1))
    assert found == [
        {
            "series_code": "s",
            "origin_date": None,
            "scope": "fit",
            "name": "nonconverged_share",
            "level": "security",
            "entity_code": None,
            "value": 0.06,
            "threshold": 0.05,
        }
    ]


def test_an_evaluation_name_carries_horizon_and_provenance() -> None:
    assert M.evaluation_name("pending_share", 21, "live") == "pending_share_h21_live"
    assert M.base_name("evaluation", "christoffersen_p_95_h1_backfilled") == "christoffersen_p_95"
    assert M.base_name("fit", "phi_q50") == "phi_q50"
    with pytest.raises(InputError):
        M.base_name("evaluation", "pending_share")
    with pytest.raises(InputError):
        M.evaluation_name("qlike", 1, "any")


def test_the_configuration_round_trips_and_its_hash_moves_with_a_threshold() -> None:
    doc = M.DIAGNOSTICS_V1.as_dict()
    assert M.diagnostics_from_dict(json.loads(json.dumps(doc))) == M.DIAGNOSTICS_V1
    looser = replace(
        M.DIAGNOSTICS_V1,
        thresholds=tuple(
            replace(t, value=0.5) if t.name == "pending_share" else t
            for t in M.DIAGNOSTICS_V1.thresholds
        ),
    )
    assert (
        diagnostics_block(looser.as_dict())["config_hash"] != diagnostics_block(doc)["config_hash"]
    )
    for bad in (
        {**doc, "extra": 1},
        {**doc, "thresholds": [{"scope": "fit", "name": "x", "breach": "near", "value": 1}]},
        {**doc, "thresholds": [{"scope": "model", "name": "x", "breach": "above", "value": 1}]},
        {**doc, "fit": {"lb_lags": [10]}},
        {**doc, "thresholds": [doc["thresholds"][0], doc["thresholds"][0]]},
    ):
        with pytest.raises(InputError):
            M.diagnostics_from_dict(bad)


# ---------------------------------------------------------------------------------------
# Whole-run statistics
# ---------------------------------------------------------------------------------------

S5 = [D(2024, 3, d) for d in (4, 5, 6, 7, 8)]


def _forecast(sid: int, origin: date, var: float, **kw: Any) -> dict[str, Any]:
    return {
        "series_code": "ch",
        "level": "security",
        "entity_code": None,
        "security_id": sid,
        "origin_date": origin,
        "provenance": "live",
        "input_dq": False,
        "fallback": False,
        "horizon_sessions": 1,
        "session_variance": [var],
        **kw,
    }


def test_whole_run_statistics_by_hand() -> None:
    # Five forecasts of 1.0: RV 1, 2, 3 (scored), one pending, one refused.
    lookup = {
        ("security", None, 1, S5[0], 1): Target(S5[1], False, 0.0, 1.0, YES, 0.0),
        ("security", None, 1, S5[1], 1): Target(S5[2], False, 0.0, 2.0, YES, 0.0),
        ("security", None, 2, S5[0], 1): Target(S5[1], False, 0.0, 3.0, YES, 0.0),
        ("security", None, 3, S5[0], 1): Target(S5[1], True, None, None, None),
        ("security", None, 4, S5[0], 1): Target(S5[1], False, 0.0, None, YES, 0.0),
    }
    forecasts = [
        _forecast(1, S5[0], 1.0),
        _forecast(1, S5[1], 2.0),
        _forecast(2, S5[0], 4.0),
        _forecast(3, S5[0], 1.0),
        _forecast(4, S5[0], 1.0),
    ]
    rows = {
        r["name"]: r["value"]
        for r in M.evaluation_diagnostics(
            pa.Table.from_pylist(forecasts), None, lookup, sessions=S5
        ).to_pylist()
    }
    assert rows["n_forecasts_h1_live"] == 5
    assert rows["pending_share_h1_live"] == pytest.approx(0.2)
    assert rows["refused_share_h1_live"] == pytest.approx(0.2)
    # MZ of RV (1, 2, 3) on σ̂² (1, 2, 4): slope 9/14 by OLS.
    assert rows["mz_beta_h1_live"] == pytest.approx(9 / 14)
    assert rows["mz_beta_gap_h1_live"] == pytest.approx(5 / 14)
    qlike = np.mean([0.0, 0.0, 0.75 - math.log(0.75) - 1.0])
    assert rows["qlike_h1_live"] == pytest.approx(qlike)


def test_a_var_hit_reads_the_excess_return() -> None:
    # VaR 0.02 about the risk-free return. x = −0.02005 is a hit; its total return,
    # x + ρ = −0.01995, would not be one.
    lookup = {
        ("security", None, 1, S5[0], 1): Target(S5[1], False, -0.01995, 1e-4, YES, -0.02005),
        ("security", None, 1, S5[1], 1): Target(S5[2], False, 0.01, 1e-4, YES, 0.0099),
    }
    law = {"tail": 0.05, "var": 0.02, "es": 0.025, "nu": 5.0, "skew_lambda": None}
    var = [{**_forecast(1, o, 1e-4), **law} for o in S5[:2]]
    for r in var:
        r.pop("session_variance")
    table = pa.Table.from_pylist(var)
    out = M.var_accuracy(table, lookup, sessions=S5).to_pylist()
    hit = next(r for r in out if r["measure"] == "var_hit_rate_95" and r["slice"] == "all")
    assert hit["value"] == pytest.approx(0.5)
    rows = {
        r["name"]: r["value"]
        for r in M.evaluation_diagnostics(
            pa.Table.from_pylist([_forecast(1, S5[0], 1e-4)]), table, lookup, sessions=S5
        ).to_pylist()
    }
    assert rows["var_hit_rate_95_h1_live"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------------------
# Forecasts read back from a run's files
# ---------------------------------------------------------------------------------------


def _state_row(run: S.ScoredRun, sid: int, origin: date) -> dict[str, Any]:
    t = run.dataset("security_state")
    assert t is not None
    rows = [r for r in t.to_pylist() if r["security_id"] == sid and r["origin_date"] == origin]
    assert len(rows) == 1
    return rows[0]


def _find(rows: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    found = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    assert len(found) == 1, kw
    return found[0]


def test_forecasts_from_the_state_and_the_refit_each_row_names(
    run: S.ScoredRun, sessions: list[date]
) -> None:
    origins = {D(2024, 12, 2)}
    f = S.vol_forecasts([run], origins, sessions, AS_OF)
    state = run.dataset("security_state")
    params = run.dataset("security_param")
    assert state is not None and params is not None
    # A GARCH-t row filtered with a refit's parameters: σ²_{t+k|t} by §6.5's closed form.
    rows = [
        r for r in state.to_pylist()
        if r["origin_date"] == D(2024, 12, 2) and r["sec_vol_garch_t__refit"] is not None
        and not r["sec_vol_garch_t__fallback"]
    ]  # fmt: skip
    row = rows[0]
    sid = row["security_id"]
    fit = _find(
        [p for p in params.to_pylist() if p["horizon_sessions"] is None],
        security_id=sid,
        series_code="sec_vol_garch_t",
        training_end=row["sec_vol_garch_t__refit"],
    )
    phi = fit["alpha"] + fit["beta"]
    v1 = row["sec_vol_garch_t__var_h1"]
    # 63 sessions from 2024-12-02 is past the as-of: not matured, so not read.
    assert not [r for r in f.variance.to_pylist() if r["horizon_sessions"] == 63]
    for h in (1, 5, 10, 21):
        sv = _find(
            f.variance.to_pylist(),
            series_code="sec_vol_garch_t",
            security_id=sid,
            horizon_sessions=h,
        )["session_variance"]
        assert len(sv) == h
        assert sum(sv) == pytest.approx(
            fitted_horizon_variance(v1, phi, fit["omega"], h), rel=1e-12
        )
    # VaR and ES: the fit's constants; −q σ and e σ, positive losses, under its law.
    one = [r for r in f.var.to_pylist() if r["horizon_sessions"] == 1]
    var95 = _find(one, series_code="sec_vol_garch_t", security_id=sid, tail=0.05)
    assert var95["var"] == pytest.approx(-fit["z_q95"] * math.sqrt(v1))
    assert var95["es"] == pytest.approx(fit["z_es95"] * math.sqrt(v1))
    assert var95["nu"] == fit["nu"]
    # EWMA: flat at σ²_{t+1|t}, Normal VaR.
    ewma = _find(
        f.variance.to_pylist(), series_code="sec_vol_ewma", security_id=sid, horizon_sessions=5
    )
    e1 = row["sec_vol_ewma__var_h1"]
    assert ewma["session_variance"] == [e1] * 5
    ev = _find(one, series_code="sec_vol_ewma", security_id=sid, tail=0.01)
    assert ev["var"] == pytest.approx(2.3263478740408408 * math.sqrt(e1))
    assert ev["es"] == pytest.approx(2.665214220345808 * math.sqrt(e1)) and ev["nu"] is None
    # HAR: its stored V(5) spread evenly; no VaR.
    har = _find(
        f.variance.to_pylist(), series_code="sec_vol_har_rv", security_id=sid, horizon_sessions=5
    )
    assert har["session_variance"] == pytest.approx([row["sec_vol_har_rv__var_h5"] / 5] * 5)
    assert not [r for r in f.var.to_pylist() if r["series_code"] == "sec_vol_har_rv"]
    assert not [
        r
        for r in f.variance.to_pylist()
        if r["series_code"] == "sec_vol_har_rv" and r["horizon_sessions"] == 10
    ]
    # A row served from the EWMA state (no refit): flat, Normal VaR, flagged fallback.
    served = [
        r for r in state.to_pylist()
        if r["origin_date"] == D(2024, 12, 2) and r["sec_vol_garch_t__refit"] is None
        and r["sec_vol_garch_t__fallback"]
    ]  # fmt: skip
    if served:
        s0 = served[0]
        fb = _find(
            f.variance.to_pylist(),
            series_code="sec_vol_garch_t",
            security_id=s0["security_id"],
            horizon_sessions=21,
        )
        assert fb["fallback"] and fb["session_variance"] == [s0["sec_vol_garch_t__var_h1"]] * 21
        fv = _find(
            one,
            series_code="sec_vol_garch_t",
            security_id=s0["security_id"],
            tail=0.05,
        )
        assert fv["var"] == pytest.approx(
            1.6448536269514722 * math.sqrt(s0["sec_vol_garch_t__var_h1"])
        )


def test_month_end_horizons_are_what_is_served(run: S.ScoredRun, sessions: list[date]) -> None:
    # 2024-05-31 is a month-end, 126 sessions before the as-of's; 2024-05-30 is not.
    origins = {D(2024, 5, 30), D(2024, 5, 31)}
    f = S.vol_forecasts([run], origins, sessions, AS_OF).variance.to_pylist()
    long = [r for r in f if r["horizon_sessions"] == 126]
    assert long and {r["origin_date"] for r in long} == {D(2024, 5, 31)}
    params = run.dataset("security_param")
    assert params is not None
    fits = [p for p in params.to_pylist() if p["horizon_sessions"] is None]
    for code in ("sec_vol_garch_t", "sec_vol_gjr_skewt"):
        rows = [r for r in long if r["series_code"] == code]
        assert any(r["fallback"] for r in rows) and not all(r["fallback"] for r in rows)
        for r in rows:
            sid = r["security_id"]
            state = _state_row(run, sid, D(2024, 5, 31))
            anchor = _find(fits, security_id=sid, series_code=code, refit_date=D(2024, 5, 31))
            phi, omega = 1.0, 0.0
            if (refit := state[f"{code}__refit"]) is not None:
                fit = _find(fits, security_id=sid, series_code=code, training_end=refit)
                phi = fit["alpha"] + fit["beta"] + (fit["gamma"] or 0.0) * (fit["kappa"] or 0.0)
                omega = fit["omega"]
            want = horizon_variance(
                state[f"{code}__var_h1"], phi, omega, 126, anchor["long_run_var_shrunk"], GARCH_V1
            )
            assert len(r["session_variance"]) == 126
            assert sum(r["session_variance"]) == pytest.approx(want, rel=1e-12)
        # Where the refit refused V̄, nothing is served, so nothing is scored.
        month_end = [p for p in fits if p["refit_date"] == D(2024, 5, 31)]
        none = {
            p["security_id"]
            for p in month_end
            if p["series_code"] == code and p["long_run_var_shrunk"] is None
        }
        assert not none & {r["security_id"] for r in rows}
    # The EWMA benchmark is flat, never blended.
    for r in long:
        if r["series_code"] == "sec_vol_ewma":
            v1 = _state_row(run, r["security_id"], D(2024, 5, 31))["sec_vol_ewma__var_h1"]
            assert r["session_variance"] == [v1] * 126
    # HAR's stored horizons, with the flag each was stored with.
    stored = run.dataset("security_monthend")
    assert stored is not None
    want_har = {
        (r["security_id"], r["horizon_sessions"]): (r["variance"], bool(r["flags"] & 1))
        for r in stored.to_pylist()
        if r["origin_date"] == D(2024, 5, 31) and r["horizon_sessions"] <= 126
    }
    har = [r for r in f if r["series_code"] == "sec_vol_har_rv" and r["horizon_sessions"] >= 63]
    got = {(r["security_id"], r["horizon_sessions"]): r for r in har}
    assert set(got) == set(want_har)
    for key, (v, fell) in want_har.items():
        assert got[key]["session_variance"] == pytest.approx([v / key[1]] * key[1])
        assert got[key]["fallback"] == fell


def test_ten_day_var_is_on_windows_that_do_not_overlap(
    run: S.ScoredRun, sessions: list[date], model: Any
) -> None:
    origins = {o for o in run.origins() if o < D(2024, 4, 1)}
    f = S.vol_forecasts([run], origins, sessions, AS_OF).var.to_pylist()
    ten = [r for r in f if r["horizon_sessions"] == 10]
    first = sessions.index(model.config.forecast_origin_start)
    assert {r["origin_date"] for r in ten} == {
        o for o in origins if (sessions.index(o) - first) % 10 == 0
    }
    # The one-day constants times √V(10); EWMA's V(10) is ten times σ².
    r = next(r for r in ten if r["series_code"] == "sec_vol_ewma" and r["tail"] == 0.05)
    v1 = _state_row(run, r["security_id"], r["origin_date"])["sec_vol_ewma__var_h1"]
    assert r["var"] == pytest.approx(1.6448536269514722 * math.sqrt(10 * v1))
    assert r["es"] == pytest.approx(2.0627128075074253 * math.sqrt(10 * v1))
    # The grid is counted from the model's first origin, so the sessions must reach it.
    with pytest.raises(InputError, match="after the model's first origin"):
        S.vol_forecasts([run], origins, sessions[first + 1 :], AS_OF)


def test_thresholds_judge_one_day_var_and_horizons_to_63_sessions() -> None:
    config = M.DIAGNOSTICS_V1
    assert config.threshold("evaluation", "kupiec_p_95_h1_live") is not None
    assert config.threshold("evaluation", "kupiec_p_95_h10_live") is None
    assert config.threshold("evaluation", "mz_beta_gap_h63_live") is not None
    assert config.threshold("evaluation", "mz_beta_gap_h126_live") is None


def test_a_target_not_matured_is_left_and_counted(run: S.ScoredRun, sessions: list[date]) -> None:
    # Origin 2025-01-27: four sessions to the as-of, so 1 matures and 5 does not.
    f = S.vol_forecasts([run], {D(2025, 1, 27)}, sessions, AS_OF)
    assert {r["horizon_sessions"] for r in f.variance.to_pylist()} == {1}
    assert f.not_matured > 0


def test_a_refit_in_no_run_given_is_refused(run: S.ScoredRun, sessions: list[date]) -> None:
    with pytest.raises(InputError, match="pass the run that made that refit"):
        S.vol_forecasts([run], {D(2024, 12, 2)}, sessions, AS_OF, params_from=[])


def test_a_month_is_scored_whole_and_an_origin_has_one_run_per_provenance(
    run: S.ScoredRun, sessions: list[date], model: Any
) -> None:
    months = [D(2024, 12, 1)]
    S.check_whole_months([run], months, sessions, AS_OF, model.config.forecast_origin_start)
    short = replace(
        run,
        manifest={
            **run.manifest,
            "origins": {
                **run.manifest["origins"],
                "dates": [d for d in run.manifest["origins"]["dates"] if d != "2024-12-10"],
            },
        },
    )
    with pytest.raises(InputError, match="2024-12-10"):
        S.check_whole_months([short], months, sessions, AS_OF, model.config.forecast_origin_start)
    with pytest.raises(InputError, match="both backfilled"):
        S.check_whole_months([run, run], months, sessions, AS_OF, D(2024, 1, 2))
    live = replace(run, provenance="live")
    S.check_whole_months([run, live], months, sessions, AS_OF, D(2024, 1, 2))


def test_a_run_of_another_configuration_is_refused(model: Any) -> None:
    other = replace(model, config=replace(model.config, fallback_max_age_months=4))
    with pytest.raises(InputError, match="not the configuration the run used"):
        S.read_run(GOLDEN_RUN, {model.spec: other})


# ---------------------------------------------------------------------------------------
# norn diagnose
# ---------------------------------------------------------------------------------------


def _hashes(path: Path) -> dict[str, str]:
    return {
        str(p.relative_to(path)): sha256_file(p) for p in sorted(path.rglob("*")) if p.is_file()
    }


def _strict(tmp_path: Path) -> Path:
    """v1 with the output fallback share's threshold at 10%, which the fixture's GARCH
    series pass (they are short of history for part of the year)."""
    strict = replace(
        M.DIAGNOSTICS_V1,
        thresholds=tuple(
            replace(t, value=0.10) if (t.scope, t.name) == ("output", "fallback_share") else t
            for t in M.DIAGNOSTICS_V1.thresholds
        ),
    )
    f = tmp_path / "strict.json"
    f.write_text(json.dumps(strict.as_dict()))
    return f


def test_diagnose_judges_a_compute_run_from_its_files(tmp_path: Path, model: Any) -> None:
    before = _hashes(GOLDEN_RUN)
    diagnosis = S.diagnose(GOLDEN_RUN, models={model.spec: model})
    assert diagnosis.judged_under == "current"  # the run recorded no configuration
    rows = diagnosis.judged.to_pylist()
    names = {(r["scope"], r["name"]) for r in rows}
    assert ("output", "fallback_share") in names
    assert ("fit", "nonconverged_share") in names and ("fit", "phi_q50") in names
    assert all(r["breached"] is not None for r in rows)
    assert S.check(diagnosis)["breaches"] == []
    # The fallback share is the state rows served by the fallback rule, of those with a
    # value: GARCH-t's, counted from the file.
    state = S.read_run(GOLDEN_RUN, {model.spec: model}).dataset("security_state")
    assert state is not None
    flags = [
        bool(f)
        for v, f in zip(
            state["sec_vol_garch_t__var_h1"].to_pylist(),
            state["sec_vol_garch_t__fallback"].to_pylist(),
            strict=True,
        )
        if v is not None
    ]
    garch = _find(
        [r for r in rows if r["scope"] == "output"],
        series_code="sec_vol_garch_t",
        name="fallback_share",
    )
    assert garch["value"] == pytest.approx(sum(flags) / len(flags))
    # Re-judged under a stricter configuration: breached, exit 5, nothing written.
    strict = S.diagnose(
        GOLDEN_RUN, config=S.load_diagnostics(_strict(tmp_path)), models={model.spec: model}
    )
    assert strict.judged_under == "file"
    with pytest.raises(ThresholdBreach) as caught:
        S.check(strict)
    assert caught.value.exit_code == ExitCode.THRESHOLD
    assert {b["series_code"] for b in caught.value.context["breaches"]} == {
        "sec_vol_garch_t",
        "sec_vol_gjr_skewt",
    }
    assert _hashes(GOLDEN_RUN) == before


def test_norn_diagnose_exits_5_listing_the_breaches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--format", "json", "diagnose", str(GOLDEN_RUN), "--model-file", str(MODEL_FILE)]
    assert main(argv) == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["breaches"] == []
    assert main([*argv, "--diagnostics", str(_strict(tmp_path))]) == ExitCode.THRESHOLD
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "threshold_breached"
    assert payload["error"]["judged_under"] == "file"
    assert {b["name"] for b in payload["error"]["breaches"]} == {"fallback_share"}


# ---------------------------------------------------------------------------------------
# A score run
# ---------------------------------------------------------------------------------------


def _score(out: Path, model: Any, **kw: Any) -> S.ScoreResult:
    return S.score(
        [GOLDEN_RUN],
        AS_OF,
        SourceSpec(fixture=READS_DIR),
        out,
        "backfill",
        git_sha="0" * 40,
        models={model.spec: model},
        months=(D(2024, 12, 1), D(2025, 1, 1)),
        **kw,
    )


def test_a_score_run_writes_targets_and_accuracy_once(tmp_path: Path, model: Any) -> None:
    first = _score(tmp_path, model).summary()
    assert first["targets"]["status"] == "written"
    assert first["targets"]["outputs"]["security_target"] > 0
    (scored,) = first["models"]
    assert scored["status"] == "written"
    assert scored["runs_scored"] == [
        json.loads((GOLDEN_RUN / "manifest.json").read_text())["run_id"]
    ]
    assert scored["months"] == ["2024-12", "2025-01"]
    manifest = json.loads((Path(scored["artifact"]) / "manifest.json").read_text())
    (named,) = [i for i in manifest["inputs"] if i["read"] == "norn_run"]
    assert named["manifest_sha256"] == sha256_file(GOLDEN_RUN / "manifest.json")
    assert named["provenance"] == "backfilled"
    assert manifest["diagnostics"] == diagnostics_block(M.DIAGNOSTICS_V1.as_dict())
    assert manifest["purpose"] == "score"
    targets = json.loads((Path(first["targets"]["artifact"]) / "manifest.json").read_text())
    assert targets["model"] is None and targets["purpose"] == "score"
    assert {o["dataset"] for o in targets["outputs"]} == {"security_target"}
    assert {o["dataset"] for o in manifest["outputs"]} == {"accuracy", "diagnostic"}
    # The same as-of over the same runs and data: the same runs, written once.
    again = _score(tmp_path, model).summary()
    assert again["targets"]["run_id"] == first["targets"]["run_id"]
    assert again["targets"]["status"] == "written_before"
    assert again["models"][0]["run_id"] == scored["run_id"]
    assert again["models"][0]["status"] == "written_before"
    # Another provenance for the run is another score run.
    other = _score(tmp_path, model, provenance_of={named["run_id"]: "live"}).summary()
    assert other["models"][0]["run_id"] != scored["run_id"]
    # A rescoring run is another run, and says so.
    rescore = _score(tmp_path, model, purpose="rescore_pending").summary()
    assert rescore["purpose"] == "rescore_pending"
    assert rescore["targets"]["run_id"] != first["targets"]["run_id"]
    again_manifest = Path(rescore["models"][0]["artifact"]) / "manifest.json"
    assert json.loads(again_manifest.read_text())["purpose"] == "rescore_pending"


def test_norn_score_on_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "--format", "json", "score", "--as-of", "2025-01-31",
            "--artifact", str(GOLDEN_RUN), "--fixture", str(READS_DIR),
            "--out", str(tmp_path), "--run-type", "research", "--allow-dirty",
            "--from", "2025-01", "--to", "2025-01", "--model-file", str(MODEL_FILE),
        ]
    )  # fmt: skip
    payload = json.loads(capsys.readouterr().out)
    assert code == ExitCode.OK, payload
    assert payload["models"][0]["months"] == ["2025-01"]
    assert payload["not_matured"] > 0
