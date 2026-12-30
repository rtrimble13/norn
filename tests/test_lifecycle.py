"""The lifecycle commands (A6-7, norn#30; ADR 0008 decisions 5 and 8-10, its A6-7 amendment).

What can silently go wrong: a published version or the production hash that moves when a
series is defined or a version made; a draft whose registry file fafnir's sync would
refuse (a status moved back, a benchmark it does not know); a version that drops the
benchmark its challengers are scored against, or names two series the walk-forward
computes as one; a research definition outside the hash, so two different series run
under one model hash; a published file rewritten; a production series retired while it
is still computed; and a purge that is not fafnir's.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import pytest

from golden import EXPECTED_DIR, READS_DIR
from norn import library as L
from norn import model as M
from norn.artifacts.registry import registry_rule_errors, registry_schema, schema_errors
from norn.cli import main
from norn.errors import ExitCode, InputError, OutputInvariantError, UsageError

SHA = "0123456789abcdef0123456789abcdef01234567"
GOLDEN_MODEL = EXPECTED_DIR / "golden_vol-1.json"


@pytest.fixture(autouse=True)
def _commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", SHA)


def _add(out: Path, code: str = "sec_vol_garch_t_short", **kw: Any) -> dict[str, Any]:
    args: dict[str, Any] = {
        "method": "garch_t",
        "horizons": (1, 5, 10, 21),
        "name": "GARCH-t, short horizons",
        "description": "GARCH(1,1)-t served to 21 sessions only.",
        "benchmark": "sec_vol_ewma",
        "out_dir": out,
        "git_sha": SHA,
    }
    args.update(kw)
    return L.add_series(code, **args)


def _write(model: M.ModelVersion, path: Path) -> Path:
    path.write_text(L.model_file_text(model), encoding="utf-8")
    return path


def _published(model: M.ModelVersion) -> M.ModelVersion:
    from dataclasses import replace

    return replace(model, status="published", published_hash=model.computed_hash())


def _valid(doc: dict[str, Any], stored: set[str] | None = None) -> None:
    assert schema_errors(doc, registry_schema()) == []
    assert registry_rule_errors(doc, stored or ()) == []


# ---------------------------------------------------------------------------------------
# The series library
# ---------------------------------------------------------------------------------------


def test_every_library_series_reads_what_norn_reads_by_duks_names() -> None:
    """A series' ``inputs.reads`` in the registry names ``duk`` reads that
    ``norn.data.READS`` lists, so the registry never says a series reads something no
    run reads (``calendar_days`` after 0.23.0 read ``panel_calendar``)."""
    from norn.data import READS

    duk_reads = {spec.duk_read for spec in READS}
    for code, series in L.SERIES.items():
        assert series.reads, code
        assert set(series.reads) <= duk_reads, (code, sorted(set(series.reads) - duk_reads))
        assert len(set(series.reads)) == len(series.reads), code
        assert "panel_calendar" in series.reads, code


# ---------------------------------------------------------------------------------------
# norn series add
# ---------------------------------------------------------------------------------------


def test_series_add_writes_a_definition_and_a_research_registry_file(tmp_path: Path) -> None:
    before = M.US_VOL_V1_1.computed_hash()
    golden = GOLDEN_MODEL.read_bytes()
    result = _add(tmp_path / "s")
    assert result["series_status"] == "research" and result["files"] == [
        "series.json",
        "registry.json",
    ]
    doc = json.loads((tmp_path / "s" / "registry.json").read_text(encoding="utf-8"))
    assert doc["models"] == []
    assert [(s["code"], s["status"]) for s in doc["series"]] == [
        ("sec_vol_garch_t_short", "research")
    ]
    _valid(doc, set(L.SERIES))  # its benchmark is one fafnir already holds
    defined = L.load_series_file(tmp_path / "s")
    assert defined.method == "garch_t" and defined.horizons == (1, 5, 10, 21)
    assert defined.definition_ref == L.SERIES["sec_vol_garch_t"].definition_ref
    # No model version changes: the production hash and the golden model file stand.
    assert M.US_VOL_V1_1.computed_hash() == before
    assert GOLDEN_MODEL.read_bytes() == golden


def test_series_add_dry_run_writes_nothing(tmp_path: Path) -> None:
    assert _add(tmp_path / "s", dry_run=True)["files"] == []
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"code": "sec_vol_ewma"}, InputError, "never reused"),
        ({"code": "Sec-Vol"}, InputError, "lower case"),
        ({"method": "egarch"}, InputError, "not one the walk-forward computes"),
        ({"horizons": (5, 1)}, InputError, "ascending"),
        ({"horizons": (1, 504)}, InputError, "derived up to 252"),
        ({"method": "har_rv", "horizons": (1, 5, 21)}, InputError, "month-end"),
        ({"method": "har_rv", "horizons": (1, 2, 63, 126, 252)}, InputError, "among"),
        ({"benchmark": "sec_vol_garch_t"}, InputError, "not a benchmark"),
        ({"target": "realized"}, InputError, "norn.realized"),
        ({"level": "aggregate"}, InputError, "aggregates"),
        ({"target": "return"}, InputError, "norn.returns"),
        ({"level": "asset_class"}, NotImplementedError, r"VM-A5 \(norn#21"),
    ],
)
def test_series_add_refuses_what_a_run_cannot_compute(
    tmp_path: Path, change: dict[str, Any], error: type[Exception], match: str
) -> None:
    code = change.pop("code", "sec_vol_new")
    with pytest.raises(error, match=match):
        _add(tmp_path / "s", code, **change)
    assert not (tmp_path / "s").exists()


def test_series_add_will_not_overwrite_another_definition(tmp_path: Path) -> None:
    _add(tmp_path / "s")
    with pytest.raises(InputError, match="holds the definition of sec_vol_garch_t_short"):
        _add(tmp_path / "s", "sec_vol_other")


def test_a_series_file_edited_to_claim_another_engine_path_is_refused(tmp_path: Path) -> None:
    _add(tmp_path / "s")
    path = tmp_path / "s" / "series.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["min_history_sessions"] = 63
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(InputError, match="min_history_sessions 63 is not what method garch_t"):
        L.load_series_file(path)


# ---------------------------------------------------------------------------------------
# norn model new
# ---------------------------------------------------------------------------------------


def test_model_new_writes_a_draft_and_its_registry_file_and_never_its_source(
    tmp_path: Path,
) -> None:
    _add(tmp_path / "s")
    source = _write(M.US_VOL_V1_1, tmp_path / "v1.json")
    held = source.read_bytes()
    args = ["--format", "json", "model", "new", "--from", str(source), "--version", "2"]
    args += ["--remove", "sec_vol_garch_t", "--add", str(tmp_path / "s")]
    args += ["--set", "garch.phi_cap=0.995", "--out", str(tmp_path / "v2.json")]
    assert main(args) == ExitCode.OK
    assert source.read_bytes() == held
    made = L.load_model_file(tmp_path / "v2.json")
    assert made.status == "draft" and made.spec == "us_vol_v1@2"
    assert [s.code for s in made.series] == [
        "sec_vol_ewma",
        "sec_vol_gjr_skewt",
        "sec_vol_har_rv",
        "sec_vol_garch_t_short",
    ]
    assert made.series[-1].role == "challenger" and made.series[-1].position == 3
    assert made.config.garch.phi_cap == 0.995
    assert made.predecessor == M.Predecessor("us_vol_v1", "1", M.US_VOL_V1_1.computed_hash())
    assert [d.code for d in made.research] == ["sec_vol_garch_t_short"]
    doc = json.loads((tmp_path / "v2.registry.json").read_text(encoding="utf-8"))
    _valid(doc)
    assert doc["models"][0]["config_hash"] == made.computed_hash()
    status = {s["code"]: s["status"] for s in doc["series"]}
    assert status["sec_vol_garch_t_short"] == "candidate" and "sec_vol_garch_t" not in status


def test_a_research_definition_is_in_the_hash(tmp_path: Path) -> None:
    """Two research series of one code but different definitions are two model hashes:
    the definition is in the configuration the hash covers."""
    _add(tmp_path / "a")
    _add(tmp_path / "b", horizons=(1, 5, 21))
    hashes = set()
    for d in ("a", "b"):
        made, _ = L.new_model(
            M.US_VOL_V1_1,
            version="2",
            out=tmp_path / f"{d}.json",
            remove=["sec_vol_garch_t"],
            add=[str(tmp_path / d)],
        )
        hashes.add(made.computed_hash())
        assert made.document()["config"][M.RESEARCH_SERIES][0]["code"] == "sec_vol_garch_t_short"
    assert len(hashes) == 2


def test_a_model_file_whose_research_definition_was_edited_is_refused(tmp_path: Path) -> None:
    _add(tmp_path / "s")
    made, _ = L.new_model(
        M.US_VOL_V1_1, version="2", out=tmp_path / "v2.json", remove=["sec_vol_garch_t"],
        add=[str(tmp_path / "s")],
    )  # fmt: skip
    path = _write(made, tmp_path / "v2.json")
    assert L.load_model_file(path) == made
    body = json.loads(path.read_text(encoding="utf-8"))
    body["config"][M.RESEARCH_SERIES][0]["horizons"] = [1, 5]
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(InputError, match="was edited"):
        L.load_model_file(path)


@pytest.mark.parametrize(
    ("kw", "error", "match"),
    [
        ({"remove": ["sec_vol_ewma"]}, InputError, "scored against it"),
        ({"add": ["S"]}, InputError, "both method garch_t"),
        ({"add": ["sec_vol_ewma"]}, InputError, "already in the version"),
        ({"remove": ["sec_vol_egarch"]}, InputError, "not a series of us_vol_v1@1"),
        ({"version": "1"}, InputError, "never edited"),
        ({"sets": ["garch.phi_cap=0.995"]}, InputError, "same model version"),
        ({"sets": ["garch.nope=1"]}, UsageError, "not a setting"),
        ({"sets": ["nope.phi_cap=1"]}, UsageError, "not a section"),
        ({"sets": ["garch.phi_cap"]}, UsageError, "PARAM=VALUE"),
        ({"sets": ["garch.fit_maxiter=lots"]}, UsageError, "not a int"),
        ({"sets": ["garch.fit_window_max=1260"]}, UsageError, "--set"),
    ],
)
def test_model_new_refuses(
    tmp_path: Path, kw: dict[str, Any], error: type[Exception], match: str
) -> None:
    _add(tmp_path / "s")
    assert M.US_VOL_V1_1.config.garch.phi_cap == 0.995  # the identical case sets it again
    kw = {"version": "2", **kw}
    kw["add"] = [str(tmp_path / "s") if a == "S" else a for a in kw.get("add", [])]
    with pytest.raises(error, match=match):
        L.new_model(M.US_VOL_V1_1, out=tmp_path / "v2.json", **kw)


def test_model_new_will_not_write_over_a_published_or_another_version(tmp_path: Path) -> None:
    made, _ = L.new_model(M.US_VOL_V1_1, version="2", out=tmp_path / "x.json", remove=["sec_vol_har_rv"])  # noqa: E501  # fmt: skip
    published = _write(_published(made), tmp_path / "pub.json")
    with pytest.raises(InputError, match="never rewritten"):
        L.new_model(M.US_VOL_V1_1, version="2", out=published, remove=["sec_vol_har_rv"])
    other = _write(made, tmp_path / "other.json")
    with pytest.raises(InputError, match="holds us_vol_v1@2, not us_vol_v1@3"):
        L.new_model(M.US_VOL_V1_1, version="3", out=other, remove=["sec_vol_gjr_skewt"])


def test_model_new_dry_run_writes_nothing(tmp_path: Path) -> None:
    args = ["--format", "json", "model", "new", "--from", "us_vol_v1@1", "--version", "2"]
    args += ["--remove", "sec_vol_har_rv", "--out", str(tmp_path / "v2.json"), "--dry-run"]
    assert main(args) == ExitCode.OK
    assert list(tmp_path.iterdir()) == []


def test_a_draft_from_a_published_version_never_moves_a_status_back(tmp_path: Path) -> None:
    """The published version's benchmark is active and its realized definitions are:
    the draft's registry file keeps them so, or fafnir's sync would refuse it."""
    v1 = _published(M.US_VOL_V1_1)
    made, _ = L.new_model(v1, version="2", out=tmp_path / "v2.json", remove=["sec_vol_har_rv"])
    assert made.status_floor == ((M.REALIZED_FLOOR, "active"), ("sec_vol_ewma", "active"))
    before = {s["code"]: s["status"] for s in L.registry_document(v1, SHA)["series"]}
    after = {s["code"]: s["status"] for s in L.registry_document(made, SHA)["series"]}
    order = M.STATUSES.index
    assert all(order(after[c]) >= order(before[c]) for c in after if c in before)
    assert after["sec_vol_ewma"] == "active" and after["sec_vol_garch_t"] == "candidate"
    # The floor is kept in the file and read back.
    assert L.load_model_file(_write(made, tmp_path / "v2.json")) == made


# ---------------------------------------------------------------------------------------
# norn model publish
# ---------------------------------------------------------------------------------------


def _draft(tmp_path: Path) -> Path:
    made, _ = L.new_model(M.US_VOL_V1_1, version="2", out=tmp_path / "v2.json", remove=["sec_vol_har_rv"])  # noqa: E501  # fmt: skip
    return _write(made, tmp_path / "v2.json")


def test_publish_needs_yes_or_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _draft(tmp_path)
    held = path.read_bytes()
    base = ["--format", "json", "model", "publish", str(path)]
    assert main(base) == ExitCode.USAGE
    assert "owner's decision" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert main([*base, "--dry-run"]) == ExitCode.OK
    assert path.read_bytes() == held
    assert main([*base, "--yes"]) == ExitCode.OK
    published = L.load_model_file(path)
    assert published.status == "published"
    assert (
        published.published_hash
        == published.computed_hash()
        == L.load_model_file(tmp_path / "v2.json").computed_hash()
    )


def test_a_published_file_is_never_rewritten(tmp_path: Path) -> None:
    path = _draft(tmp_path)
    L.publish_model(path, dry_run=False)
    held = path.read_bytes()
    with pytest.raises(InputError, match="never rewritten"):
        L.publish_model(path, dry_run=False)
    assert path.read_bytes() == held


def test_a_version_with_a_research_series_cannot_be_published(tmp_path: Path) -> None:
    _add(tmp_path / "s")
    made, _ = L.new_model(
        M.US_VOL_V1_1, version="2", out=tmp_path / "v2.json", remove=["sec_vol_garch_t"],
        add=[str(tmp_path / "s")],
    )  # fmt: skip
    path = _write(made, tmp_path / "v2.json")
    with pytest.raises(InputError, match="move each definition into norn.library"):
        L.publish_model(path, dry_run=False)


# ---------------------------------------------------------------------------------------
# norn series retire
# ---------------------------------------------------------------------------------------


@pytest.fixture
def chain(tmp_path: Path) -> dict[str, Path]:
    """A published production version, its registry file, and a draft made from it
    without HAR."""
    production = _write(_published(M.US_VOL_V1_1), tmp_path / "v1.json")
    registry = tmp_path / "v1.registry.json"
    L.write_registry(L.load_model_file(production), registry, SHA)
    made, _ = L.new_model(
        L.load_model_file(production), version="2", out=tmp_path / "v2.json",
        remove=["sec_vol_har_rv"],
    )  # fmt: skip
    return {"production": production, "registry": registry, "replacement": _write(made, tmp_path / "v2.json")}  # noqa: E501  # fmt: skip


def _retire(chain: dict[str, Path], status: str, replacement: bool, code: str = "sec_vol_har_rv") -> dict[str, Any]:  # noqa: E501  # fmt: skip
    return L.retire_series(
        code,
        registry_path=chain["registry"],
        status=status,
        production=L.load_model_file(chain["production"]),
        git_sha=SHA,
        replacement=L.load_model_file(chain["replacement"]) if replacement else None,
    )


def test_a_production_series_needs_its_replacement_and_is_only_deprecated(
    chain: dict[str, Path],
) -> None:
    with pytest.raises(InputError, match="given with --replacement-model"):
        _retire(chain, "deprecated", replacement=False)
    with pytest.raises(InputError, match="retired then"):
        _retire(chain, "retired", replacement=True)
    result = _retire(chain, "deprecated", replacement=True)
    assert (result["series_status_was"], result["series_status"]) == ("candidate", "deprecated")
    doc = result["registry"]
    assert doc["models"] == [] and [s["code"] for s in doc["series"]] == ["sec_vol_har_rv"]
    _valid(doc, set(L.SERIES))


def test_the_replacement_must_be_made_from_production_without_the_series(
    chain: dict[str, Path], tmp_path: Path
) -> None:
    with pytest.raises(InputError, match="still names sec_vol_gjr_skewt"):
        _retire(chain, "deprecated", replacement=True, code="sec_vol_gjr_skewt")
    # Made from the replacement, not from production, though it lacks HAR too.
    second = L.load_model_file(chain["replacement"])
    stray, _ = L.new_model(second, version="9", out=tmp_path / "s.json", remove=["sec_vol_gjr_skewt"])  # noqa: E501  # fmt: skip
    chain = {**chain, "replacement": _write(stray, tmp_path / "s.json")}
    with pytest.raises(InputError, match="not made from the production version"):
        _retire(chain, "deprecated", replacement=True)


def test_a_series_outside_production_retires_and_never_moves_back(
    chain: dict[str, Path], tmp_path: Path
) -> None:
    """A realized definition is in no model version: it retires at once."""
    result = _retire(chain, "retired", replacement=False, code="sec_rv_pk_21")
    assert (result["series_status_was"], result["series_status"]) == ("active", "retired")
    retired = tmp_path / "retired.json"
    retired.write_text(json.dumps(result["registry"]), encoding="utf-8")
    chain = {**chain, "registry": retired}
    for status in ("deprecated", "retired"):
        with pytest.raises(InputError, match="moves only forward"):
            _retire(chain, status, replacement=False, code="sec_rv_pk_21")
    with pytest.raises(InputError, match="no row for sec_vol_nope"):
        _retire(chain, "retired", replacement=False, code="sec_vol_nope")


def test_purge_is_refused_and_named(chain: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:  # noqa: E501  # fmt: skip
    args = ["--format", "json", "series", "retire", "sec_rv_pk_21", "--registry"]
    args += [str(chain["registry"]), "--status", "retired", "--production-model"]
    args += [str(chain["production"]), "--purge"]
    assert main(args) == ExitCode.USAGE
    assert "fafnir forecast purge" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_retire_writes_its_file_only_when_asked(
    chain: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "retire.json"
    args = ["--format", "json", "series", "retire", "sec_rv_pk_21", "--registry"]
    args += [str(chain["registry"]), "--status", "retired", "--production-model"]
    args += [str(chain["production"]), "--out", str(out)]
    assert main([*args, "--dry-run"]) == ExitCode.OK and not out.exists()
    capsys.readouterr()
    assert main(args) == ExitCode.OK
    assert json.loads(out.read_text(encoding="utf-8"))["series"][0]["status"] == "retired"


def test_a_registry_file_naming_an_unknown_benchmark_is_never_written() -> None:
    row = L.SERIES["sec_vol_garch_t"].row("research")
    with pytest.raises(OutputInvariantError, match="benchmark sec_vol_ewma is not in the file"):
        L.series_registry([row], SHA)


# ---------------------------------------------------------------------------------------
# A draft with a research series runs
# ---------------------------------------------------------------------------------------


def test_a_draft_with_a_research_series_computes_it_under_its_code(tmp_path: Path) -> None:
    from norn import run as RUN

    _add(tmp_path / "s")
    golden = L.load_model_file(GOLDEN_MODEL)
    made, _ = L.new_model(
        golden, version="2", out=tmp_path / "g2.json", remove=["sec_vol_garch_t"],
        add=[str(tmp_path / "s")],
    )  # fmt: skip
    result = RUN.compute(
        made, golden.start_date, golden.start_date.replace(day=31),
        RUN.SourceSpec(fixture=READS_DIR), tmp_path / "out", "research",
        state_dir=tmp_path / "state", batch_size=12,
    )  # fmt: skip
    state = next(
        pq.read_table(result.artifact / o["path"])
        for o in result.manifest["outputs"]
        if o["dataset"] == "security_state"
    )
    columns = state.column_names
    assert "sec_vol_garch_t_short__var_h1" in columns
    assert not any(c.startswith("sec_vol_garch_t__") for c in columns)
    assert state["sec_vol_garch_t_short__var_h1"].null_count < state.num_rows
    assert result.manifest["model"]["config_hash"] == made.computed_hash()


# ---------------------------------------------------------------------------------------
# Publishing a CMA version on the owner's review (norn#107)
# ---------------------------------------------------------------------------------------

#: The series each class serves when equity's default is its full total.
SERVES = (
    "ac_cma_building_block",
    "ac_cma_cash",
    "ac_cma_cash_excess",
    "ac_cma_credit_spread",
    "ac_cma_payout_growth",
    "ac_cma_real_yield",
    "ac_cma_yield_ratio",
    "ac_cma_yield_rolldown",
)
MEMO = "R.T., 2027-01-04, memo 12"


def _reviewed(serves: tuple[str, ...], **kw: Any) -> M.ModelVersion:
    from dataclasses import replace

    review = M.OwnerReview(MEMO, tuple(sorted(serves)))
    return replace(_published(M.US_CMA_V1_1), review=review, **kw)


def test_a_published_cma_version_serves_each_class_the_forecast_its_review_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(M.US_CMA_V1_1, tmp_path / "cma.json")
    held = path.read_bytes()
    args = ["--format", "json", "model", "publish", str(path), "--owner-review", MEMO]
    args += [x for code in SERVES for x in ("--serves", code)]
    assert main([*args, "--dry-run"]) == ExitCode.OK
    default = json.loads(capsys.readouterr().out)["default_series"]
    # The classes left without a forecast are named before anyone approves.
    none = {c for c, code in default.items() if code is None}
    assert none == {"ig_credit", "high_yield", "reits"}
    assert default["us_equity"] == "ac_cma_building_block"
    assert default["ust_long"] == "ac_cma_yield_rolldown"
    assert path.read_bytes() == held

    assert main([*args, "--yes"]) == ExitCode.OK
    published = L.load_model_file(path)
    assert published.review == M.OwnerReview(MEMO, SERVES)
    # The review changes no figure, so it is no other version.
    assert published.computed_hash() == M.US_CMA_V1_1.computed_hash()
    doc = L.registry_document(published, SHA)
    _valid(doc)
    active = {s["code"] for s in doc["series"] if s["status"] == "active"}
    assert active == {*SERVES, "ac_cma_trailing", "ac_cov_lw"}


@pytest.mark.parametrize(
    ("serves", "match"),
    [
        (SERVES[1:], "us_equity has none active, of ac_cma_building_block, "),
        ((*SERVES, "ac_cma_building_block_exval"), "us_equity has several active"),
        (SERVES[:-1], "ust_short has none active.*ust_long has none active"),
        ((*SERVES, "ac_ro_implied"), "names ac_ro_implied, no class's CMA"),
        ((*SERVES, "ac_cma_trailing"), "names ac_cma_trailing, no class's CMA"),
    ],
)
def test_a_review_that_leaves_a_class_a_past_average_or_two_forecasts_is_refused(
    tmp_path: Path, serves: tuple[str, ...], match: str
) -> None:
    with pytest.raises(InputError, match=match):
        L.registry_document(_reviewed(serves), SHA)
    path = _write(M.US_CMA_V1_1, tmp_path / "cma.json")
    held = path.read_bytes()
    with pytest.raises(InputError, match=match):
        L.publish_model(path, dry_run=False, record=MEMO, serves=serves)
    assert path.read_bytes() == held


def test_a_cma_version_is_not_published_without_a_review(tmp_path: Path) -> None:
    path = _write(M.US_CMA_V1_1, tmp_path / "cma.json")
    with pytest.raises(UsageError, match="published on the owner's review"):
        L.publish_model(path, dry_run=False, serves=SERVES)
    # Nor exported, or read back, when it was marked published some other way.
    bare = _published(M.US_CMA_V1_1)
    with pytest.raises(InputError, match="no owner's review"):
        L.registry_document(bare, SHA)
    with pytest.raises(InputError, match="no owner's review"):
        L.load_model_file(_write(bare, tmp_path / "bare.json"))


def test_a_default_an_earlier_version_made_active_cannot_be_doubled() -> None:
    """A status never moves back, so equity's old default stays active beside a new one."""
    exval = (*SERVES[1:], "ac_cma_building_block_exval")
    floor = (("ac_cma_building_block", "active"),)
    with pytest.raises(InputError, match="us_equity has several active"):
        L.registry_document(_reviewed(exval, status_floor=floor), SHA)


def test_a_review_makes_nothing_but_a_cma_active(tmp_path: Path) -> None:
    path = _draft(tmp_path)
    with pytest.raises(UsageError, match="by beating its benchmark"):
        L.publish_model(path, dry_run=False, record=MEMO, serves=["sec_vol_garch_t"])
    from dataclasses import replace

    review = M.OwnerReview(MEMO, ("sec_vol_garch_t",))
    with pytest.raises(InputError, match="by beating its benchmark"):
        replace(_published(M.US_VOL_V1_1), review=review)


# ---------------------------------------------------------------------------------------
# A default that rests on an evaluation, and versions published in a release
# ---------------------------------------------------------------------------------------

REPORT = "ab12" * 16


def test_an_evaluation_makes_the_challenger_it_names_the_default(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _draft(tmp_path)
    draft = L.load_model_file(path)
    args = ["--format", "json", "model", "publish", str(path), "--yes"]
    args += ["--evaluation", REPORT, "--serves", "sec_vol_garch_t"]
    assert main(args) == ExitCode.OK
    capsys.readouterr()
    published = L.load_model_file(path)
    assert published.evaluation == M.Evaluation(REPORT, ("sec_vol_garch_t",))
    # The evidence changes no figure, so it is no other version.
    assert published.computed_hash() == draft.computed_hash()
    doc = L.registry_document(published, SHA)
    _valid(doc)
    status = {s["code"]: s["status"] for s in doc["series"]}
    assert status["sec_vol_garch_t"] == status["sec_vol_ewma"] == "active"
    assert status["sec_vol_gjr_skewt"] == "candidate"


def test_an_evaluation_that_leaves_duk_two_defaults_or_none_is_refused(tmp_path: Path) -> None:
    from dataclasses import replace

    path = _draft(tmp_path)
    held = path.read_bytes()
    two = ["sec_vol_garch_t", "sec_vol_gjr_skewt"]
    with pytest.raises(InputError, match="refuses to choose"):
        L.publish_model(path, dry_run=False, report=REPORT, serves=two)
    with pytest.raises(UsageError, match="by beating its benchmark"):
        L.publish_model(path, dry_run=False, report=REPORT)
    with pytest.raises(UsageError, match="by beating its benchmark"):
        L.publish_model(path, dry_run=False, serves=two[:1])
    with pytest.raises(InputError, match="challengers it makes active"):
        L.publish_model(path, dry_run=False, report=REPORT, serves=["sec_vol_ewma"])
    with pytest.raises(InputError, match="by its report_id"):
        L.publish_model(path, dry_run=False, report="the pilot's", serves=two[:1])
    assert path.read_bytes() == held
    # An earlier version's default stays active, so a later one cannot name another.
    floor = (("sec_vol_garch_t", "active"),)
    later = replace(
        _published(M.US_VOL_V1_1),
        evaluation=M.Evaluation(REPORT, ("sec_vol_gjr_skewt",)),
        status_floor=floor,
    )
    with pytest.raises(InputError, match="refuses to choose"):
        L.registry_document(later, SHA)


def test_no_evaluation_makes_a_cma_or_a_draft_series_active(tmp_path: Path) -> None:
    from dataclasses import replace

    path = _write(M.US_CMA_V1_1, tmp_path / "cma.json")
    with pytest.raises(UsageError, match="no evaluation makes a CMA active"):
        L.publish_model(path, dry_run=True, record=MEMO, serves=SERVES, report=REPORT)
    made = M.Evaluation(REPORT, ("ac_cma_cash",))
    with pytest.raises(InputError, match="a CMA is not tested"):
        replace(_published(M.US_CMA_V1_1), evaluation=made)
    with pytest.raises(InputError, match="recorded on a published version"):
        replace(M.US_VOL_V1_1, evaluation=M.Evaluation(REPORT, ("sec_vol_garch_t",)))


def test_a_built_in_version_is_published_by_a_release_not_the_command() -> None:
    with pytest.raises(UsageError, match="published in a norn release"):
        L.publish_model(Path("us_vol_v1@1"), dry_run=True)


def test_a_published_built_in_version_reads_only_published_ones() -> None:
    """``us_ret_v1`` and ``us_cma_v1`` compute from the versions they name, which may
    still change while they are drafts, unseen in the reader's hash."""
    for m in M.MODELS.values():
        if m.status != "published" or isinstance(m.config, M.WalkForwardConfig):
            continue
        reads = (
            [m.config.variance_model, m.config.cma_model]
            if isinstance(m.config, M.UsRetConfig)
            else [m.config.long_volatility.source_model]
        )
        assert {M.MODELS[r].status for r in reads} == {"published"}, m.spec
