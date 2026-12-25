"""The golden fixture's expected outputs (test strategy, test 9; A6-3, norn#26).

``scripts/make_golden_expected.py`` wrote them with ``norn compute``: the realized set
and ``golden_vol@1``'s run over the fixture's origins, ``golden_cma@1``'s over their
month-ends and ``golden_ret@1``'s, which reads the other two. fafnir copies them byte for
byte and never runs norn, so a change here that nobody regenerated would reach fafnir's
loader and ``duk forecast`` tests as stale numbers. Every run is made again and held to
the committed files: identical flags, counts, codes and identifiers, floats within 1e-9
relative; the run id, the code block, the times and the host aside (they name the
commit and the machine that made them).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from golden import (
    EXPECTED_DIR,
    FIRST_ORIGIN,
    LAST_ORIGIN,
    READS_DIR,
    golden_cma_model,
    golden_inputs,
    golden_model,
    golden_ret_model,
)
from norn import run as RUN
from norn.library import load_model_file, model_file_text

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_golden_expected import (  # noqa: E402
    BATCH_SIZE,
    CMA_MODEL_FILE,
    INPUT_RUNS,
    MODEL_FILE,
    RET_MODEL_FILE,
)

RTOL = 1e-9
#: Two values both below this are both zero: a trailing return of a flat price is 0 on one
#: path and 1e-17 on another, and a GARCH coefficient at its bound 1e-19, which no
#: relative tolerance accepts. The smallest stored quantity that is not zero, ω, is about
#: 1e-8, so nothing else is loosened.
ZERO = 1e-15
#: Fields that name the commit, the machine and the time a run was made.
ASIDE = ("run_id", "code", "started_at", "finished_at", "host")
REGENERATE = "regenerate with scripts/make_golden_expected.py, and say why in the commit"


def _manifest(directory: Path) -> dict[str, Any]:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def _comparable(manifest: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in manifest.items() if k not in ASIDE}
    out["outputs"] = [
        {k: v for k, v in o.items() if k not in ("path", "sha256")} for o in manifest["outputs"]
    ]
    out["inputs"] = [{k: v for k, v in i.items() if k != "read_at"} for i in manifest["inputs"]]
    return out


def _tables(directory: Path, manifest: dict[str, Any]) -> dict[str, pa.Table]:
    parts: dict[str, list[pa.Table]] = {}
    for entry in manifest["outputs"]:
        parts.setdefault(entry["dataset"], []).append(
            pq.read_table(directory / entry["path"]).drop(["run_id"])
        )
    return {k: pa.concat_tables(v) for k, v in sorted(parts.items())}


def _same(name: str, want: pa.Table, got: pa.Table) -> list[str]:
    """The columns of ``got`` that differ from ``want``: floats within RTOL, the rest
    exactly, nulls where they were."""
    if want.schema != got.schema or want.num_rows != got.num_rows:
        return [f"{name}: schema or rows differ"]
    bad = []
    for column in want.column_names:
        a, b = want[column], got[column]
        if pa.types.is_floating(a.type):
            if a.is_null().to_pylist() != b.is_null().to_pylist():
                bad.append(f"{name}.{column}: nulls")
                continue
            x = a.drop_null().to_numpy().astype(np.float64)
            y = b.drop_null().to_numpy().astype(np.float64)
            near = np.isclose(y, x, rtol=RTOL, atol=0.0)
            zero = (np.abs(x) < ZERO) & (np.abs(y) < ZERO)
            if not np.all(near | zero):
                off = ~(near | zero)
                worst = np.max(np.abs(y[off] - x[off]) / np.maximum(np.abs(x[off]), ZERO))
                bad.append(f"{name}.{column}: {int(off.sum())} values, max relative {worst:.3g}")
        elif not a.equals(b):
            bad.append(f"{name}.{column}")
    return bad


@pytest.mark.parametrize("name", [MODEL_FILE, CMA_MODEL_FILE, RET_MODEL_FILE])
def test_the_model_file_is_the_fixtures_model_version(name: str) -> None:
    path = EXPECTED_DIR / name
    models = {
        MODEL_FILE: golden_model,
        CMA_MODEL_FILE: golden_cma_model,
        RET_MODEL_FILE: golden_ret_model,
    }
    model = models[name]()
    assert path.read_text(encoding="utf-8") == model_file_text(model), REGENERATE
    assert load_model_file(path) == model


def test_the_checksums_hold() -> None:
    listed = {}
    for line in (EXPECTED_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    files = {
        p.relative_to(EXPECTED_DIR).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in EXPECTED_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    }
    assert files == listed


@pytest.mark.parametrize("name", ["realized", "golden_vol.1", "golden_cma.1", "golden_ret.1"])
def test_norn_compute_gives_the_expected_artifact(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", "0" * 40)
    files = {
        "golden_vol.1": MODEL_FILE,
        "golden_cma.1": CMA_MODEL_FILE,
        "golden_ret.1": RET_MODEL_FILE,
    }
    # The return run reads the committed runs of the other two, and its manifest names them.
    reads = [EXPECTED_DIR / n for n in INPUT_RUNS] if name == "golden_ret.1" else []
    model = load_model_file(EXPECTED_DIR / files[name]) if name in files else None
    got = RUN.compute(
        model, FIRST_ORIGIN, LAST_ORIGIN, RUN.SourceSpec(fixture=READS_DIR), tmp_path / "out",
        "backfill", state_dir=tmp_path / "state" if name == "golden_vol.1" else None,
        workers=min(4, os.cpu_count() or 1), batch_size=BATCH_SIZE,
        artifacts=reads, input_models=golden_inputs() if reads else None,
    )  # fmt: skip
    expected = EXPECTED_DIR / name
    want = _manifest(expected)
    assert _comparable(got.manifest) == _comparable(want), REGENERATE
    mine, theirs = _tables(got.artifact, got.manifest), _tables(expected, want)
    assert set(mine) == set(theirs)
    problems = [p for k in theirs for p in _same(k, theirs[k], mine[k])]
    assert problems == [], REGENERATE
