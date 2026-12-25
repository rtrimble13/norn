"""Model versions, the series library, model files and the registry export (A6-6).

What can silently go wrong here: a configuration number that changes an output but is
not in the hashed document (two different models under one hash); a document that
reads back as a different configuration; a published version edited in place; a model
file edited by hand and run under the name it records; a registry file fafnir's sync
would refuse, or accept with a wrong model hash.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from golden import golden_inputs, golden_ret_model
from norn import library as L
from norn import model as M
from norn import realized as R
from norn.artifacts.manifest import git_commit
from norn.artifacts.registry import (
    config_hash,
    registry_rule_errors,
    registry_schema,
    schema_errors,
)
from norn.cli import main
from norn.errors import ExitCode, InputError, OutputInvariantError

SHA = "0123456789abcdef0123456789abcdef01234567"

#: us_vol_v1@1's hash while it is a draft. A draft may still change, so this pin moves
#: with any change to its configuration or series: update it deliberately, in the same
#: commit, and say why. Once published it never moves again (ADR 0008 decision 5).
US_VOL_V1_1_DRAFT_HASH = "2c5694cd1f4863d3a7cde583b920558796b712b77d20097263a7c8dfb25ce035"
#: ``us_cma_v1@1``'s draft hash: a change to its configuration or series is seen here. It
#: moved on 2026-12-25 with the ETF classes' CMAs (§8.11) and two more classes.
US_CMA_V1_1_DRAFT_HASH = "9c80084a60c954a2b359cfb4ba48546107e019a840e93a5b5df91cb77cabc581"
US_RET_V1_1_DRAFT_HASH = "f6681f2a919e19340d63d638471320c7fa568cb56bea7de970efc0431c496908"


def _leaves(obj: Any) -> int:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return sum(_leaves(getattr(obj, f.name)) for f in dataclasses.fields(obj))
    return 1


def _plain_leaves(obj: Any) -> int:
    if isinstance(obj, dict):
        return sum(_plain_leaves(v) for v in obj.values())
    return 1


# ---------------------------------------------------------------------------------------
# The configuration as a document
# ---------------------------------------------------------------------------------------


def test_the_document_holds_every_configuration_field_and_reads_back_exactly() -> None:
    doc = M.config_to_dict(M.WALK_FORWARD_V1)
    assert _plain_leaves(doc) == _leaves(M.WALK_FORWARD_V1)
    back = M.config_from_dict(json.loads(json.dumps(doc)))
    assert back == M.WALK_FORWARD_V1
    assert M.config_to_dict(back) == doc


def test_every_configuration_number_moves_the_hash() -> None:
    """A number left out of the document would let two models share a hash."""
    base = M.US_VOL_V1_1.computed_hash()
    cfg = M.WALK_FORWARD_V1
    changed = [
        replace(cfg, fallback_max_age_months=4),
        replace(cfg, garch=replace(cfg.garch, phi_cap=0.99)),
        replace(cfg, har=replace(cfg.har, har_min_obs=cfg.har.har_min_obs + 1)),
        replace(cfg, long_run=replace(cfg.long_run, peer_min=6)),
        replace(cfg, aggregates=replace(cfg.aggregates, halt_carry_max_days=6)),
        replace(
            cfg, realized=replace(cfg.realized, ewma=replace(cfg.realized.ewma, ewma_lambda=0.95))
        ),
    ]
    hashes = {replace(M.US_VOL_V1_1, config=c).computed_hash() for c in changed}
    assert base not in hashes and len(hashes) == len(changed)


def test_the_canonical_form_of_an_integral_float_reads_back_as_a_float() -> None:
    doc = json.loads(json.dumps(M.config_to_dict(M.WALK_FORWARD_V1)))
    doc["garch"]["fit_scale"] = 100  # how canonical JSON writes 100.0
    got = M.config_from_dict(doc)
    assert isinstance(got.garch.fit_scale, float) and got == M.WALK_FORWARD_V1


def _doc() -> dict[str, Any]:
    return json.loads(json.dumps(M.config_to_dict(M.WALK_FORWARD_V1)))


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d.pop("fallback_max_age_months"), "lacks"),
        (lambda d: d.update(extra=1), "unknown keys"),
        (lambda d: d["garch"].update(fit_window_max="2520"), "must be an integer"),
        (lambda d: d["garch"].update(fit_maxiter=1000.5), "must be an integer"),
        (lambda d: d["aggregates"].update(size_buckets=True), "must be an integer"),
        (lambda d: d["garch"].update(phi_cap="0.995"), "must be a number"),
        (lambda d: d["garch"].update(param_cov_type="sandwich"), "must be one of"),
        (lambda d: d.update(forecast_origin_start="2001-1-2"), "YYYY-MM-DD"),
        (lambda d: d["har"].update(har_lags=[1, 5]), "exactly 3"),
        (lambda d: d["aggregates"].update(sectors="no"), "true or false"),
        # A section's own check: one fit window across garch, har and universe.
        (lambda d: d["har"].update(fit_window_max=2000), "inconsistent"),
    ],
)
def test_a_configuration_that_does_not_read_back_is_refused(edit: Any, match: str) -> None:
    doc = _doc()
    edit(doc)
    with pytest.raises(InputError, match=match) as caught:
        M.config_from_dict(doc)
    assert caught.value.exit_code == ExitCode.INPUT


# ---------------------------------------------------------------------------------------
# Model versions
# ---------------------------------------------------------------------------------------


def test_us_vol_v1_1_is_a_draft_with_its_benchmark_and_its_pinned_hash() -> None:
    model = M.resolve_model("us_vol_v1@1")
    assert model is M.US_VOL_V1_1 and model.status == "draft"
    assert model.config is M.WALK_FORWARD_V1
    assert model.start_date == M.WALK_FORWARD_V1.forecast_origin_start
    assert [(s.code, s.role) for s in model.series] == [
        ("sec_vol_ewma", "benchmark"),
        ("sec_vol_garch_t", "challenger"),
        ("sec_vol_gjr_skewt", "challenger"),
        ("sec_vol_har_rv", "challenger"),
    ]
    assert model.computed_hash() == config_hash(model.document()) == US_VOL_V1_1_DRAFT_HASH


def test_us_cma_v1_1_is_a_draft_on_its_configuration_with_its_benchmarks() -> None:
    model = M.resolve_model("us_cma_v1@1")
    assert model is M.US_CMA_V1_1 and model.status == "draft"
    assert model.model_family == "cma" and model.config is M.US_CMA_CONFIG_V1
    # One date with us_vol_v1's (Appendix A's forecast_origin_start).
    assert model.start_date == M.WALK_FORWARD_V1.forecast_origin_start
    roles = dict((s.code, s.role) for s in model.series)
    assert {c for c, r in roles.items() if r == "benchmark"} == {"ac_cma_trailing", "ac_cov_lw"}
    for s in model.series:
        d = L.SERIES[s.code]
        assert d.cadence == "month_end" and d.level in ("asset_class", "aggregate")
        assert d.benchmark is None or roles[d.benchmark] == "benchmark"
    assert model.computed_hash() == config_hash(model.document()) == US_CMA_V1_1_DRAFT_HASH
    doc = L.registry_document(model, SHA)
    assert schema_errors(doc, registry_schema()) == []
    assert registry_rule_errors(doc) == []
    # The realized definitions travel with the volatility model's file, not this one.
    assert [s["code"] for s in doc["series"]] == [s.code for s in model.series]
    assert doc["models"][0]["config"]["reverse_optimization"]["ro_delta"] == 2.5


def test_us_ret_v1_1_is_a_draft_that_names_the_models_it_reads() -> None:
    model = M.resolve_model("us_ret_v1@1")
    assert model is M.US_RET_V1_1 and model.status == "draft"
    assert model.model_family == "return" and model.config is M.US_RET_CONFIG_V1
    assert model.start_date == M.WALK_FORWARD_V1.forecast_origin_start
    assert [(s.code, s.role) for s in model.series] == [
        ("sec_ret_shrunk_mean", "benchmark"),
        ("sec_ret_capm", "benchmark"),
    ]
    for s in model.series:
        d = L.SERIES[s.code]
        assert (d.cadence, d.level, d.target) == ("month_end", "security", "return")
        assert d.horizons == d.stored_horizons == (21, 63, 126, 252)
    assert model.computed_hash() == config_hash(model.document()) == US_RET_V1_1_DRAFT_HASH
    doc = L.registry_document(model, SHA)
    assert schema_errors(doc, registry_schema()) == []
    assert registry_rule_errors(doc) == []
    config = doc["models"][0]["config"]
    assert (config["variance_model"], config["cma_model"]) == ("us_vol_v1@1", "us_cma_v1@1")
    # The aggregates its peers and its market come from are the variance model's.
    vol = L.registry_document(M.US_VOL_V1_1, SHA)
    assert doc["aggregates"] == vol["aggregates"]


def test_a_published_version_edited_in_place_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    published = replace(
        M.US_VOL_V1_1, status="published", published_hash=M.US_VOL_V1_1.computed_hash()
    )
    monkeypatch.setitem(M.MODELS, "us_vol_v1@1", published)
    assert M.resolve_model("us_vol_v1@1") is published
    edited = replace(published, config=replace(M.WALK_FORWARD_V1, fallback_max_age_months=4))
    monkeypatch.setitem(M.MODELS, "us_vol_v1@1", edited)
    with pytest.raises(InputError, match="published version is immutable") as caught:
        M.resolve_model("us_vol_v1@1")
    assert caught.value.exit_code == ExitCode.INPUT


@pytest.mark.parametrize("spec", ["us_vol_v1", "us_vol_v1@", "@1", "nope@1", "us_vol_v1@2"])
def test_an_unknown_model_is_refused(spec: str) -> None:
    with pytest.raises(InputError):
        M.resolve_model(spec)


def test_a_model_version_states_its_series_in_position_order_with_a_benchmark() -> None:
    refs = M.US_VOL_V1_1.series
    with pytest.raises(InputError, match="positions"):
        replace(M.US_VOL_V1_1, series=(refs[1], refs[0], *refs[2:]))
    with pytest.raises(InputError, match="benchmark"):
        replace(
            M.US_VOL_V1_1,
            series=tuple(replace(s, role="challenger") for s in refs),
        )
    with pytest.raises(InputError, match="published version carries its hash"):
        replace(M.US_VOL_V1_1, status="published")


# ---------------------------------------------------------------------------------------
# The series library
# ---------------------------------------------------------------------------------------


def test_every_realized_estimate_is_a_definition_with_its_own_code() -> None:
    estimates = R.estimates(M.REALIZED_V1)
    codes = [L.realized_code(e) for e in estimates]
    assert len(set(codes)) == len(estimates)
    assert L.realized_code("yang_zhang_21") == "sec_rv_yz_21"  # fafnir's example code
    for d in L.realized_series():
        assert d.target == "realized" and d.horizons == () and d.benchmark is None
        assert d.definition_version == "1"
    with pytest.raises(ValueError):
        L.realized_code("garch_t")


def test_the_model_names_only_series_the_library_defines_and_challengers_name_the_benchmark() -> (
    None
):
    for ref in M.US_VOL_V1_1.series:
        d = L.SERIES[ref.code]
        assert d.definition_version == ref.definition_version
        assert (d.benchmark is None) == (ref.role == "benchmark")
    har = L.SERIES["sec_vol_har_rv"]
    assert har.stored_horizons == (63, 126, 252) and set(har.stored_horizons) <= set(har.horizons)


# ---------------------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------------------


def _write(tmp_path: Path, body: dict[str, Any]) -> Path:
    path = tmp_path / "model.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _file_body() -> dict[str, Any]:
    body: dict[str, Any] = json.loads(L.model_file_text(M.US_VOL_V1_1))
    return body


def test_a_model_file_reads_back_as_the_version_it_names(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text(L.model_file_text(M.US_VOL_V1_1), encoding="utf-8")
    assert L.load_model_file(path) == M.US_VOL_V1_1
    assert L.model_file_text(L.load_model_file(path)) == path.read_text(encoding="utf-8")


def test_a_model_file_edited_by_hand_is_refused(tmp_path: Path) -> None:
    body = _file_body()
    body["config"]["garch"]["phi_cap"] = 0.99
    with pytest.raises(InputError, match="was edited") as caught:
        L.load_model_file(_write(tmp_path, body))
    assert caught.value.exit_code == ExitCode.INPUT


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda b: b.update(model_file_version=2), "not a model file"),
        (lambda b: b.update(owner="x"), "unknown keys"),
        (lambda b: b.update(status="production"), "draft or published"),
        (lambda b: b.update(start_date="2001-01-03"), "stated once"),
        (lambda b: b["series"][1].update(code="sec_vol_egarch"), "defines no series"),
        (lambda b: b["series"][1].update(definition_version="2"), "definition_version"),
        (lambda b: b.update(model_family="cma"), "volatility"),
    ],
)
def test_a_model_file_that_is_not_one_is_refused(tmp_path: Path, edit: Any, match: str) -> None:
    body = _file_body()
    edit(body)
    with pytest.raises(InputError, match=match):
        L.load_model_file(_write(tmp_path, body))


# ---------------------------------------------------------------------------------------
# The registry file
# ---------------------------------------------------------------------------------------


def test_the_registry_file_meets_fafnirs_schema_and_its_stated_rules() -> None:
    doc = L.registry_document(M.US_VOL_V1_1, SHA)
    assert schema_errors(doc, registry_schema()) == []
    assert registry_rule_errors(doc) == []
    model = doc["models"][0]
    assert model["config_hash"] == US_VOL_V1_1_DRAFT_HASH == config_hash(model)
    status = {s["code"]: s["status"] for s in doc["series"]}
    assert {status[s.code] for s in M.US_VOL_V1_1.series} == {"candidate"}  # a draft
    assert {status[d.code] for d in L.realized_series()} == {"research"}


def test_a_published_version_exports_its_benchmark_active() -> None:
    published = replace(
        M.US_VOL_V1_1, status="published", published_hash=M.US_VOL_V1_1.computed_hash()
    )
    status = {s["code"]: s["status"] for s in L.registry_document(published, SHA)["series"]}
    assert status["sec_vol_ewma"] == "active" and status["sec_vol_garch_t"] == "candidate"
    assert status["sec_rv_yz_21"] == "active"


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d["models"][0]["series"][0].update(position=4), "positions"),
        (lambda d: d["models"][0]["config"]["garch"].update(phi_cap=0.9), "config_hash"),
        (lambda d: d["series"].pop(0), "benchmark sec_vol_ewma"),
        (lambda d: d["series"][3].update(horizons=[5, 1, 21, 63, 126, 252]), "ascending"),
        (lambda d: d["series"][3].update(stored_horizons=[10]), "among horizons"),
        (lambda d: d["series"].append(dict(d["series"][0])), "twice"),
    ],
)
def test_a_registry_file_that_breaks_a_stated_rule_is_caught(edit: Any, match: str) -> None:
    doc = L.registry_document(M.US_VOL_V1_1, SHA)
    edit(doc)
    assert any(match in p for p in registry_rule_errors(doc)), registry_rule_errors(doc)


# ---------------------------------------------------------------------------------------
# The aggregates and asset classes a registry file states (the entities a run names)
# ---------------------------------------------------------------------------------------


def test_each_file_states_the_aggregates_its_run_builds_and_the_two_agree() -> None:
    vol = L.registry_document(M.US_VOL_V1_1, SHA)
    cma = L.registry_document(M.US_CMA_V1_1, SHA)
    codes = ["us_market", *(f"us_size_{b}" for b in range(1, 6))]
    assert [a["code"] for a in vol["aggregates"]] == codes
    # The CMA run walks its long-volatility source's aggregates (§8.5): one sync of the
    # two files leaves each aggregate unchanged by the other.
    assert cma["aggregates"] == vol["aggregates"]
    assert "asset_classes" not in vol
    market, *buckets = vol["aggregates"]
    assert market["kind"] == "market" and market["universe"] == "common_stock"
    assert [a["definition"]["bucket"] for a in buckets] == [1, 2, 3, 4, 5]
    assert {a["kind"] for a in buckets} == {"size_bucket"}
    assert {a["weighting"] for a in vol["aggregates"]} == {"cap_prior_close"}


def test_an_aggregates_rule_that_changes_changes_the_rows() -> None:
    three = replace(M.AGGREGATES_V1, size_buckets=3, halt_carry_max_days=200)
    rows = L.aggregate_rows(three)
    assert [a["code"] for a in rows] == ["us_market", "us_size_1", "us_size_2", "us_size_3"]
    assert {a["definition"]["halt_carry_max_days"] for a in rows} == {200}
    assert rows[1]["definition"]["buckets"] == 3


def test_the_cma_file_states_each_class_by_its_proxy() -> None:
    doc = L.registry_document(M.US_CMA_V1_1, SHA)
    config = M.US_CMA_CONFIG_V1.asset_classes
    rows = {c["code"]: c for c in doc["asset_classes"]}
    assert list(rows) == [c.code for c in config.classes]
    assert rows["us_equity"]["construction"] == "aggregate"
    assert rows["us_equity"]["proxy_aggregate"] == "us_market"
    assert rows["cash"]["construction"] == "risk_free"
    assert rows["cash"]["curve_series"] == ["DTB3"]
    treasury = {
        c: (r["duration_bucket"], r["curve_series"])
        for c, r in rows.items()
        if r["construction"] == "treasury_curve"
    }
    assert treasury == {
        "ust_short": ("short", ["DGS1", "DGS2"]),
        "ust_intermediate": ("intermediate", ["DGS3", "DGS5"]),
        "ust_long": ("long", ["DGS10", "DGS20"]),
    }
    etfs = {
        c: r["proxy_security_id"] for c, r in rows.items() if r["construction"] == "proxy_security"
    }
    assert etfs == {c.code: c.security_id for c in config.classes if c.proxy == "etf"}
    assert all(r["status"] == "active" for r in rows.values())
    assert schema_errors(doc, registry_schema()) == []
    assert registry_rule_errors(doc) == []


@pytest.mark.parametrize(
    ("years", "tenors"),
    [
        (2, ["DGS1", "DGS2"]),
        (5, ["DGS3", "DGS5"]),
        (7, ["DGS5", "DGS7"]),
        (20, ["DGS10", "DGS20"]),
        (30, ["DGS20", "DGS30"]),
    ],
)
def test_a_bucket_names_the_tenors_its_yield_and_roll_down_read(
    years: int, tenors: list[str]
) -> None:
    # y_M and y_{M-1} (§8.3), linear in maturity between the tenors present.
    assert L._bracketing_tenors(years) == tenors


def test_a_key_maturity_off_the_curve_is_refused() -> None:
    with pytest.raises(OutputInvariantError, match="outside the Treasury curve"):
        L._bracketing_tenors(31)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d["aggregates"].pop(0), "proxy aggregate us_market"),
        (lambda d: d["aggregates"].append(dict(d["aggregates"][1])), "aggregate code"),
        (lambda d: d["asset_classes"].append(dict(d["asset_classes"][0])), "asset class code"),
    ],
)
def test_an_entity_rule_the_sync_enforces_is_caught(edit: Any, match: str) -> None:
    doc = L.registry_document(M.US_CMA_V1_1, SHA)
    edit(doc)
    assert any(match in p for p in registry_rule_errors(doc)), registry_rule_errors(doc)


def test_registry_export_writes_the_same_bytes_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", SHA)
    outs = []
    for name in ("a.json", "b.json"):
        out = tmp_path / name
        assert (
            main(
                [
                    "--format",
                    "json",
                    "registry",
                    "export",
                    "--model",
                    "us_vol_v1@1",
                    "--out",
                    str(out),
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "ok" and payload["config_hash"] == US_VOL_V1_1_DRAFT_HASH
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    assert json.loads(outs[0])["generated_by"]["git_sha"] == SHA


def test_registry_export_takes_a_model_file_and_refuses_an_edited_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", SHA)
    good = tmp_path / "m.json"
    good.write_text(L.model_file_text(M.US_VOL_V1_1), encoding="utf-8")
    out = tmp_path / "r.json"
    assert (
        main(
            ["--format", "json", "registry", "export", "--model-file", str(good), "--out", str(out)]
        )
        == 0
    )
    capsys.readouterr()
    body = _file_body()
    body["config"]["har"]["har_min_obs"] += 1
    bad = _write(tmp_path, body)
    code = main(
        [
            "--format",
            "json",
            "registry",
            "export",
            "--model-file",
            str(bad),
            "--out",
            str(tmp_path / "x.json"),
        ]
    )
    assert code == ExitCode.INPUT
    assert "was edited" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not (tmp_path / "x.json").exists()


def test_registry_export_needs_exactly_one_model() -> None:
    with pytest.raises(SystemExit) as caught:
        main(["registry", "export", "--out", "x.json"])
    assert caught.value.code == ExitCode.USAGE


def test_registry_export_names_a_return_models_input_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A return model's aggregates are its variance model's: one read from a file is
    given, and without it the export refuses rather than state another's."""
    monkeypatch.setenv("NORN_GIT_SHA", SHA)
    for m in (golden_ret_model(), *golden_inputs().values()):
        (tmp_path / f"{m.name}.json").write_text(L.model_file_text(m), encoding="utf-8")
    out = tmp_path / "r.json"
    args = ["--format", "json", "registry", "export", "--out", str(out)]
    args += ["--model-file", str(tmp_path / "golden_ret.json")]
    assert main(args) == ExitCode.INPUT
    assert "--input-model-file" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not out.exists()
    assert main([*args, "--input-model-file", str(tmp_path / "golden_vol.json")]) == ExitCode.OK
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert [s["code"] for s in doc["series"]] == ["sec_ret_shrunk_mean", "sec_ret_capm"]
    assert [a["code"] for a in doc["aggregates"]][:2] == ["us_market", "us_size_1"]


def test_an_export_fafnir_would_refuse_is_never_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(L, "registry_rule_errors", lambda doc: ["planted"])
    out = tmp_path / "r.json"
    with pytest.raises(OutputInvariantError, match="planted"):
        L.write_registry(M.US_VOL_V1_1, out, SHA)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------------------
# The commit a run names
# ---------------------------------------------------------------------------------------


def test_the_commit_comes_from_norn_git_sha_when_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", SHA)
    assert git_commit() == SHA
    monkeypatch.setenv("NORN_GIT_SHA", SHA[:12])
    with pytest.raises(InputError, match="40-character"):
        git_commit()


def test_a_dirty_checkout_is_refused_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from norn.artifacts import manifest

    monkeypatch.delenv("NORN_GIT_SHA", raising=False)

    def fake(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        out = SHA if "rev-parse" in cmd else " M src/norn/model.py"
        return subprocess.CompletedProcess(cmd, 0, stdout=out + "\n", stderr="")

    monkeypatch.setattr(manifest.subprocess, "run", fake)
    with pytest.raises(InputError, match="uncommitted changes") as caught:
        git_commit()
    assert caught.value.exit_code == ExitCode.INPUT
    assert git_commit(allow_dirty=True) == SHA


def test_no_checkout_and_no_norn_git_sha_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    from norn.artifacts import manifest

    monkeypatch.delenv("NORN_GIT_SHA", raising=False)

    def fake(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(manifest.subprocess, "run", fake)
    with pytest.raises(InputError, match="NORN_GIT_SHA"):
        git_commit(allow_dirty=True)
