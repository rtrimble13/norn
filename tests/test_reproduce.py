"""``norn run reproduce`` (A6-5, norn#28; ADR 0006 decision 13 and its A6-5 amendment).

A reproduction computes a manifest's run again and compares. What can silently go
wrong: a difference in the outputs that is not reported (a value, a flag, a missing
value, a file), a reproduction that compares against an original that is not the one
its manifest describes, a model or diagnostics configuration other than the original's
let through, a changed input or starting state that goes unnamed, and a reproduction
that publishes anything. The committed golden artifacts are the originals: made by
another commit and version, so the code block differs and the outputs must not.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from golden import EXPECTED_DIR, READS_DIR
from norn import run as RUN
from norn.artifacts.writer import sha256_file
from norn.cli import main
from norn.errors import ExitCode, InputError, ReproductionMismatch, UsageError
from norn.library import load_model_file
from norn.reproduce import (
    _compare_leaving,
    compare_plain,
    compare_tables,
    input_changes,
    reproduce,
)

MODEL_FILE = EXPECTED_DIR / "golden_vol-1.json"
BATCH_SIZE = 12


@pytest.fixture(autouse=True)
def _commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", "0" * 40)


def _copy(name: str, where: Path) -> Path:
    """A copy of a committed artifact, to change; its manifest's path."""
    shutil.copytree(EXPECTED_DIR / name, where / name)
    return where / name / "manifest.json"


def _rewrite(manifest_path: Path, dataset: str, change: Any) -> None:
    """Change the first file of ``dataset`` with ``change(table)`` and record its new
    sha256, so the original is consistent and only its values differ."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(o for o in manifest["outputs"] if o["dataset"] == dataset)
    path = manifest_path.parent / entry["path"]
    pq.write_table(change(pq.read_table(path)), path)
    entry["sha256"] = sha256_file(path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _set(table: pa.Table, column: str, row: int, value: Any) -> pa.Table:
    values = table[column].to_pylist()
    values[row] = value
    i = table.column_names.index(column)
    return table.set_column(i, column, pa.array(values, table.schema.field(column).type))


def _realized(manifest_path: Path, reads: Path = READS_DIR) -> dict[str, Any]:
    return reproduce(
        manifest_path, RUN.SourceSpec(fixture=reads), model=None, batch_size=BATCH_SIZE
    ).summary()


# ---------------------------------------------------------------------------------------
# A reproduction that matches
# ---------------------------------------------------------------------------------------


def test_the_committed_model_run_reproduces(tmp_path: Path) -> None:
    """golden_vol@1's run, made by another commit, reproduces within tolerance; the code
    is reported as changed and the inputs as not; nothing is published."""
    state_dir, work = tmp_path / "state", tmp_path / "work"
    state_dir.mkdir()
    report = reproduce(
        EXPECTED_DIR / "golden_vol.1" / "manifest.json",
        RUN.SourceSpec(fixture=READS_DIR),
        model=load_model_file(MODEL_FILE),
        state_dir=state_dir,
        workers=min(4, os.cpu_count() or 1),
        batch_size=BATCH_SIZE,
        work_dir=work,
    ).summary()
    assert report["files_compared"] == 6 and report["rows_compared"] > 0
    assert report["differences"]["inputs"] == {}
    # The tests' commit is NORN_GIT_SHA's zeros; the version may be the same as the run's.
    assert "norn_git_sha" in report["differences"]["code"]
    assert report["same_run_id"] is False  # the code is part of the run id
    assert report["leaving_state"].startswith("not compared: no state")
    assert list(state_dir.iterdir()) == [] and list(work.iterdir()) == []


def test_the_committed_realized_set_reproduces() -> None:
    report = _realized(EXPECTED_DIR / "realized" / "manifest.json")
    assert report["files_compared"] == 2 and report["rows_compared"] == 12248
    assert report["differences"]["inputs"] == {}
    assert report["leaving_state"] is None


def test_a_changed_input_marker_is_named_and_is_not_a_mismatch(tmp_path: Path) -> None:
    """fafnir loads every night, so a marker that moved says why outputs might differ;
    only the comparison says whether they do."""
    reads = tmp_path / "reads"
    shutil.copytree(READS_DIR, reads)
    lineage = json.loads((reads / "prices.lineage.json").read_text(encoding="utf-8"))
    lineage["fafnir_version"] = "fixture-2"
    (reads / "prices.lineage.json").write_text(json.dumps(lineage), encoding="utf-8")
    report = _realized(EXPECTED_DIR / "realized" / "manifest.json", reads)
    assert report["differences"]["inputs"] == {
        "panel_prices": 'fafnir_version: "fixture", now "fixture-2"'
    }


# ---------------------------------------------------------------------------------------
# Mismatches (exit 6)
# ---------------------------------------------------------------------------------------


def test_a_value_beyond_the_tolerance_is_a_mismatch_naming_its_column_and_key(
    tmp_path: Path,
) -> None:
    manifest = _copy("realized", tmp_path)
    table = pq.read_table(manifest.parent / json.loads(manifest.read_text())["outputs"][0]["path"])
    row = pc.index(pc.is_valid(table["sec_rv_cc_63"]), True).as_py()
    old = table["sec_rv_cc_63"][row].as_py()
    _rewrite(manifest, "security_realized", lambda t: _set(t, "sec_rv_cc_63", row, old * 1.001))
    with pytest.raises(ReproductionMismatch) as caught:
        _realized(manifest)
    problems = caught.value.context["problems"]
    sid, origin = table["security_id"][row].as_py(), table["origin_date"][row].as_py()
    assert len(problems) == 1
    assert "sec_rv_cc_63: 1 values differ" in problems[0]
    assert f"security_id={sid}, origin_date={origin}" in problems[0]


def test_a_value_within_the_tolerance_is_not_a_mismatch() -> None:
    """float32 columns: the nearest representable neighbour is far beyond 1e-9, so a
    float64 column is the test of the tolerance itself (compare_tables, below)."""
    want = pa.table({"security_id": [1, 2], "x": [1.0, 0.0]})
    got = pa.table({"security_id": [1, 2], "x": [1.0 + 5e-10, 1e-17]})
    assert compare_tables("t", "security_param", want, got) == []
    worse = pa.table({"security_id": [1, 2], "x": [1.0 + 5e-9, 1e-14]})
    assert len(compare_tables("t", "security_param", want, worse)) == 1


def test_a_missing_value_and_a_flag_are_mismatches(tmp_path: Path) -> None:
    manifest = _copy("realized", tmp_path)

    def change(t: pa.Table) -> pa.Table:
        row = pc.index(pc.is_valid(t["sec_rv_yz_21"]), True).as_py()
        return _set(_set(t, "sec_rv_yz_21", row, None), "flags", 0, t["flags"][0].as_py() ^ 1)

    _rewrite(manifest, "security_realized", change)
    with pytest.raises(ReproductionMismatch) as caught:
        _realized(manifest)
    problems = caught.value.context["problems"]
    assert any("sec_rv_yz_21: 1 values missing in one run" in p for p in problems)
    assert any(".flags: 1 values differ" in p for p in problems)


def test_a_missing_row_and_a_changed_count_are_mismatches(tmp_path: Path) -> None:
    manifest = _copy("realized", tmp_path)
    _rewrite(manifest, "security_realized", lambda t: t.slice(1))
    body = json.loads(manifest.read_text(encoding="utf-8"))
    body["counts"]["nonconverged"] += 1
    manifest.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReproductionMismatch) as caught:
        _realized(manifest)
    problems = caught.value.context["problems"]
    assert any(p.startswith("manifest.counts:") for p in problems)
    assert any("rows against" in p for p in problems)


def test_another_model_configuration_is_refused_before_computing(tmp_path: Path) -> None:
    model = load_model_file(MODEL_FILE)
    other = replace(model, config=replace(model.config, forecast_origin_start=date(2024, 1, 3)))
    with pytest.raises(ReproductionMismatch) as caught:
        reproduce(
            EXPECTED_DIR / "golden_vol.1" / "manifest.json",
            RUN.SourceSpec(fixture=tmp_path / "no-reads"),  # never read
            model=other,
            state_dir=tmp_path,
        )
    assert caught.value.exit_code == ExitCode.REPRODUCTION_MISMATCH
    assert caught.value.context["problems"][0].startswith("model: the configuration hashes")


def test_another_diagnostics_configuration_is_refused_before_computing(tmp_path: Path) -> None:
    manifest = _copy("realized", tmp_path)
    body = json.loads(manifest.read_text(encoding="utf-8"))
    body["diagnostics"] = {"config": {"max_fallback_share": 0.1}, "config_hash": "0" * 64}
    manifest.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ReproductionMismatch) as caught:
        reproduce(manifest, RUN.SourceSpec(fixture=tmp_path / "no-reads"), model=None)
    assert caught.value.context["problems"][0].startswith("diagnostics:")


def test_the_model_must_be_the_manifests(tmp_path: Path) -> None:
    model = load_model_file(MODEL_FILE)
    realized = EXPECTED_DIR / "realized" / "manifest.json"
    with pytest.raises(UsageError, match="realized set's"):
        reproduce(realized, RUN.SourceSpec(fixture=READS_DIR), model=model, state_dir=tmp_path)
    with pytest.raises(UsageError, match="pass its model"):
        reproduce(
            EXPECTED_DIR / "golden_vol.1" / "manifest.json",
            RUN.SourceSpec(fixture=READS_DIR),
            model=None,
        )
    other = replace(model, version="2")
    with pytest.raises(UsageError, match="golden_vol@1's"):
        reproduce(
            EXPECTED_DIR / "golden_vol.1" / "manifest.json",
            RUN.SourceSpec(fixture=READS_DIR),
            model=other,
            state_dir=tmp_path,
        )


# ---------------------------------------------------------------------------------------
# The original must be the one its manifest describes (exit 3)
# ---------------------------------------------------------------------------------------


def test_a_changed_or_missing_original_file_is_refused(tmp_path: Path) -> None:
    manifest = _copy("realized", tmp_path)
    entry = json.loads(manifest.read_text(encoding="utf-8"))["outputs"][0]
    path = manifest.parent / entry["path"]
    data = bytearray(path.read_bytes())
    data[100] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(InputError, match="not the one its manifest describes"):
        _realized(manifest)
    path.unlink()
    with pytest.raises(InputError, match="is missing"):
        _realized(manifest)


def test_an_invalid_manifest_is_refused(tmp_path: Path) -> None:
    manifest = _copy("realized", tmp_path)
    body = json.loads(manifest.read_text(encoding="utf-8"))
    del body["origins"]
    manifest.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(InputError):
        _realized(manifest)


# ---------------------------------------------------------------------------------------
# What the runs read, and the state they leave
# ---------------------------------------------------------------------------------------


def _block(read: str, **marker: Any) -> dict[str, Any]:
    return {"read": read, "args": {"x": 1}, "read_at": "2025-01-31T23:00:00+00:00", **marker}


def test_input_changes_name_each_read_and_ignore_arguments_and_times() -> None:
    original = [
        _block("panel_prices", sources=[{"source": "fmp", "max_ingestion_run_id": 7}]),
        _block("norn_state", run_id="a", sha256="1" * 64),
        _block("panel_bars", relations=["b"]),
    ]
    again = [
        {**original[0], "args": {"x": 2}, "read_at": "2026-01-01T00:00:00+00:00"},
        _block("norn_state", run_id="b", sha256="2" * 64),
        _block("panel_rates", relations=["r"]),
    ]
    changes = input_changes(original, again)
    assert set(changes) == {"norn_state", "panel_bars", "panel_rates"}
    assert changes["norn_state"].startswith('run_id: "a", now "b"; sha256:')
    assert changes["panel_bars"] == "not read now"
    assert changes["panel_rates"] == "read only now"


def _state_file(path: Path, body: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    return path


def test_the_leaving_state_is_compared_when_the_original_left_it(tmp_path: Path) -> None:
    body = {"run_id": "r1", "series": {"1": {"sigma2": 1.0e-4, "n": 3}}}
    held = _state_file(tmp_path / "held" / "state.json.gz", body)
    assert _compare_leaving(held, held, "r1") == ("identical", [])
    near = {"run_id": "r2", "series": {"1": {"sigma2": 1.0e-4 * (1 + 1e-12), "n": 3}}}
    made = _state_file(tmp_path / "near" / "state.json.gz", near)
    assert _compare_leaving(held, made, "r1") == ("within tolerance", [])
    far = {"run_id": "r2", "series": {"1": {"sigma2": 2.0e-4, "n": 4}}}
    made = _state_file(tmp_path / "far" / "state.json.gz", far)
    verdict, found = _compare_leaving(held, made, "r1")
    assert verdict == "differs"
    assert found == ["state.series.1.n: 3, now 4", "state.series.1.sigma2: 0.0001, now 0.0002"]
    other, _ = _compare_leaving(held, made, "r9")
    assert other == "not compared: the state held is run r1's"
    gone, _ = _compare_leaving(tmp_path / "none" / "x" / "state.json.gz", made, "r1")
    assert gone.startswith("not compared: no state")


def test_compare_plain_holds_types_and_shapes() -> None:
    out: list[str] = []
    compare_plain("s", {"a": [1, 2], "b": 1}, {"a": [1], "b": 1.0, "c": None}, out)
    assert out == ["s: keys [] gone, ['c'] new", "s.a: 1 values against 2", "s.b: 1, now 1.0"]


# ---------------------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------------------


def test_the_command_reports_a_match(capsys: pytest.CaptureFixture[str]) -> None:
    manifest = EXPECTED_DIR / "realized" / "manifest.json"
    argv = ["--format", "json", "run", "reproduce", str(manifest), "--fixture", str(READS_DIR)]
    assert main([*argv, "--batch-size", str(BATCH_SIZE)]) == ExitCode.OK
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok" and out["command"] == "run reproduce"
    assert out["run_id"] == json.loads(manifest.read_text(encoding="utf-8"))["run_id"]
    assert out["differences"]["inputs"] == {}


def test_the_command_exits_6_on_a_mismatch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _copy("realized", tmp_path)
    _rewrite(
        manifest, "security_realized", lambda t: _set(t, "flags", 0, t["flags"][0].as_py() ^ 2)
    )
    argv = ["--format", "json", "run", "reproduce", str(manifest), "--fixture", str(READS_DIR)]
    assert main(argv) == ExitCode.REPRODUCTION_MISMATCH
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "error"
    assert out["error"]["code"] == "reproduction_mismatch"
    assert any(".flags: 1 values differ" in p for p in out["error"]["problems"])
    assert out["error"]["rows_compared"] == 12248


def test_the_command_finds_the_model_by_the_manifests_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """golden_vol@1 is not built in: the command says to pass --model-file."""
    manifest = EXPECTED_DIR / "golden_vol.1" / "manifest.json"
    argv = ["--format", "json", "run", "reproduce", str(manifest), "--fixture", str(READS_DIR)]
    assert main([*argv, "--state-dir", str(tmp_path)]) == ExitCode.INPUT
    error = json.loads(capsys.readouterr().out)["error"]
    assert "no built-in model golden_vol@1" in error["message"]
    assert "--model-file" in error["message"]
