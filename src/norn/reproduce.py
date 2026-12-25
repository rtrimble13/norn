"""Re-run a manifest and compare (ADR 0006 decision 13; its A6-5 amendment).

``norn run reproduce MANIFEST`` computes the manifest's run again: the same model
version, run type and origins, from the starting state it names, into a scratch
directory that is removed afterwards. Nothing is published: neither an artifact nor a
state. It then compares the outputs with the original's:

- **The artifact.** Every file, matched by its path with the run id taken out, is
  compared value by value. Floats agree within ``RTOL`` relative, and two values both
  below ``ZERO`` in magnitude are both zero (ADR 0002's amendment, point 3); every other
  column, and where values are missing, is identical. The ``run_id`` column is left out.
- **The manifest.** The run type, provenance, model, origins, counts, flag bits and
  limitations are identical.
- **The state the run leaves**, where the original's is still under ``--state-dir``:
  the same values, by the same tolerance, its ``run_id`` aside.

Any difference there is a mismatch (exit 6), and so is a model or diagnostics
configuration other than the original's, which is refused before anything is computed.

**What the run read** is reported by name and is not, by itself, a mismatch. Each read's
lineage marker names the state of fafnir's tables behind it (fafnir ADR 0025 §3), so a
run reproduced after fafnir has loaded anything since names other markers, even where
the rows it read are the same. A changed marker, starting state or code says why the
outputs might differ; the comparison says whether they do. So the run id, which is
derived from all three, is reported beside the comparison too.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from norn.artifacts import datasets as D
from norn.artifacts.manifest import diagnostics_block, validate_manifest
from norn.artifacts.registry import canonical_json
from norn.artifacts.writer import sha256_file
from norn.data import READ_BATCH_SIZE
from norn.errors import InputError, NornError, ReproductionMismatch, UsageError
from norn.model import ModelVersion, WalkForwardConfig
from norn.run import NO_DIAGNOSTICS, SourceFactory, compute, identity
from norn.state import FILE_NAME as STATE_FILE
from norn.state import state_path

#: Floats agree within this, relative (ADR 0006 decision 13).
RTOL = 1e-9
#: Two values both below this are both zero (ADR 0002's amendment, point 3): a flat
#: price's trailing return is 0 on one path and 1e-17 on another, which no relative
#: tolerance accepts. The smallest stored quantity that is not zero, ω, is about 1e-8.
ZERO = 1e-15
#: The most differences listed of each kind; the rest are counted.
SHOWN = 20
#: The manifest's fields that describe the outputs, compared as they are.
MANIFEST_FIELDS = (
    "contract_version",
    "run_type",
    "provenance",
    "model",
    "origins",
    "counts",
    "flag_bits",
    "limitations",
)
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


# ---------------------------------------------------------------------------------------
# Comparing values
# ---------------------------------------------------------------------------------------


def close(a: float, b: float) -> bool:
    """``a`` and ``b`` agree: equal, within ``RTOL`` relative, both below ``ZERO``, or
    both NaN."""
    if a == b or (math.isnan(a) and math.isnan(b)):
        return True
    if abs(a) < ZERO and abs(b) < ZERO:
        return True
    return abs(a - b) <= RTOL * max(abs(a), abs(b))


def _row_key(table: pa.Table, dataset: str, i: int) -> str:
    keys = D.SPECS[dataset].key if dataset in D.SPECS else ()
    shown = {k: table[k][i].as_py() for k in keys if k in table.column_names}
    return ", ".join(f"{k}={v}" for k, v in shown.items()) or f"row {i}"


def compare_tables(name: str, dataset: str, want: pa.Table, got: pa.Table) -> list[str]:
    """How ``got`` differs from ``want``, column by column: floats by :func:`close`,
    everything else exactly, and missing values where they were. ``run_id`` is left
    out. The first differing row is named by its key."""
    want = want.drop_columns([c for c in ("run_id",) if c in want.column_names])
    got = got.drop_columns([c for c in ("run_id",) if c in got.column_names])
    if want.schema != got.schema:
        return [f"{name}: the columns differ: {want.schema.names} against {got.schema.names}"]
    if want.num_rows != got.num_rows:
        return [f"{name}: {got.num_rows} rows against {want.num_rows}"]
    problems = []
    for column in want.column_names:
        a, b = want[column], got[column]
        nulls_a = a.is_null().to_numpy(zero_copy_only=False)
        nulls_b = b.is_null().to_numpy(zero_copy_only=False)
        if not np.array_equal(nulls_a, nulls_b):
            i = int(np.flatnonzero(nulls_a != nulls_b)[0])
            problems.append(
                f"{name}.{column}: {int((nulls_a != nulls_b).sum())} values missing in one "
                f"run and not the other (first at {_row_key(want, dataset, i)})"
            )
            continue
        if pa.types.is_floating(a.type):
            x = a.to_numpy(zero_copy_only=False).astype(np.float64)
            y = b.to_numpy(zero_copy_only=False).astype(np.float64)
            ok = nulls_a | np.isclose(y, x, rtol=RTOL, atol=0.0, equal_nan=True)
            ok |= (np.abs(x) < ZERO) & (np.abs(y) < ZERO)
            if not ok.all():
                i = int(np.flatnonzero(~ok)[0])
                problems.append(
                    f"{name}.{column}: {int((~ok).sum())} values differ beyond {RTOL:g} "
                    f"relative (first at {_row_key(want, dataset, i)}: {x[i]!r}, now {y[i]!r})"
                )
        elif not a.equals(b):
            u, v = a.to_pylist(), b.to_pylist()
            off = [i for i, (p, q) in enumerate(zip(u, v, strict=True)) if p != q]
            problems.append(
                f"{name}.{column}: {len(off)} values differ (first at "
                f"{_row_key(want, dataset, off[0])}: {u[off[0]]!r}, now {v[off[0]]!r})"
            )
    return problems


def compare_plain(path: str, want: Any, got: Any, out: list[str]) -> None:
    """How the plain value ``got`` (a state file's JSON) differs from ``want``: floats by
    :func:`close`, the rest exactly. Appends to ``out``."""
    if isinstance(want, dict) and isinstance(got, dict):
        if set(want) != set(got):
            gone, new = sorted(set(want) - set(got)), sorted(set(got) - set(want))
            out.append(f"{path}: keys {gone} gone, {new} new")
        for key in sorted(set(want) & set(got)):
            compare_plain(f"{path}.{key}", want[key], got[key], out)
    elif isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            out.append(f"{path}: {len(got)} values against {len(want)}")
        else:
            for i, (p, q) in enumerate(zip(want, got, strict=True)):
                compare_plain(f"{path}[{i}]", p, q, out)
    elif isinstance(want, float) and isinstance(got, float):
        if not close(want, got):
            out.append(f"{path}: {want!r}, now {got!r}")
    elif want != got or type(want) is not type(got):
        out.append(f"{path}: {want!r}, now {got!r}")


def _listed(problems: Sequence[str], what: str) -> list[str]:
    if len(problems) <= SHOWN:
        return list(problems)
    return [*problems[:SHOWN], f"{what}: {len(problems) - SHOWN} more differences"]


# ---------------------------------------------------------------------------------------
# Comparing what the runs read and ran
# ---------------------------------------------------------------------------------------


def _by_read(inputs: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Each read's distinct markers: its lineage without its arguments or read time."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for block in inputs:
        marker = identity(block)
        out.setdefault(str(block["read"]), {})[canonical_json(marker)] = marker
    return {read: [m[k] for k in sorted(m)] for read, m in sorted(out.items())}


def input_changes(
    original: Sequence[Mapping[str, Any]], again: Sequence[Mapping[str, Any]]
) -> dict[str, str]:
    """Every read whose markers differ between two runs, by name, and how. The starting
    state is the read ``norn_state``."""
    want, got = _by_read(original), _by_read(again)
    changes = {}
    for read in sorted(set(want) | set(got)):
        a, b = want.get(read, []), got.get(read, [])
        if a == b:
            continue
        if not a or not b:
            changes[read] = "read only now" if not a else "not read now"
        elif len(a) == 1 and len(b) == 1:
            keys = sorted(set(a[0]) | set(b[0]))
            changed = [k for k in keys if a[0].get(k) != b[0].get(k)]
            changes[read] = "; ".join(
                f"{k}: {_short(a[0].get(k))}, now {_short(b[0].get(k))}" for k in changed
            )
        else:
            same = sum(1 for m in a if m in b)
            changes[read] = f"{len(a)} markers in the original, {len(b)} now, {same} the same"
    return changes


def _short(value: Any) -> str:
    text = json.dumps(value, sort_keys=True)
    return text if len(text) <= 160 else text[:157] + "..."


def code_changes(original: Mapping[str, str], again: Mapping[str, str]) -> dict[str, list[str]]:
    """The code block's fields that differ: ``{field: [original, now]}``."""
    return {
        k: [str(original.get(k)), str(again.get(k))]
        for k in sorted(set(original) | set(again))
        if original.get(k) != again.get(k)
    }


# ---------------------------------------------------------------------------------------
# The original
# ---------------------------------------------------------------------------------------


def read_original(manifest_path: Path) -> dict[str, Any]:
    """The manifest, valid by fafnir's contract, and every file it lists present with its
    sha256: the comparison is only as good as the original (exit 3 otherwise)."""
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"{manifest_path}: not a readable manifest ({exc})") from exc
    try:
        validate_manifest(manifest)
    except NornError as exc:
        raise InputError(f"{manifest_path}: {exc.message}", **exc.context) from exc
    for entry in manifest["outputs"]:
        path = manifest_path.parent / entry["path"]
        if not path.is_file():
            raise InputError(f"the original's file {entry['path']} is missing", path=str(path))
        if sha256_file(path) != entry["sha256"]:
            raise InputError(
                f"the original's file {entry['path']} is not the one its manifest describes "
                "(sha256)",
                path=str(path),
            )
    return dict(manifest)


def _plain_state(path: Path) -> dict[str, Any]:
    body = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
    assert isinstance(body, dict)
    return body


# ---------------------------------------------------------------------------------------
# Reproducing
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reproduction:
    """A reproduction that matched, and what differed in what it read and ran."""

    report: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return dict(self.report)


def reproduce(
    manifest_path: Path,
    source: SourceFactory,
    *,
    model: ModelVersion | None,
    state_dir: Path | None = None,
    allow_dirty: bool = False,
    workers: int = 0,
    batch_size: int = READ_BATCH_SIZE,
    work_dir: Path | None = None,
    artifacts: Sequence[Path] = (),
    input_models: Mapping[str, ModelVersion] | None = None,
) -> Reproduction:
    """Compute the run ``manifest_path`` describes again and compare. ``model`` is the
    manifest's model version (None for the realized set); ``state_dir`` holds the
    starting state it names; ``artifacts``, the runs a return model's run read, with the
    versions they name that are read from files, each run taken with the provenance the
    manifest records. Raises :class:`ReproductionMismatch` (exit 6) on any
    difference in the outputs."""
    manifest_path = Path(manifest_path)
    original = read_original(manifest_path)
    named = original["model"]
    if (named is None) != (model is None):
        raise UsageError(
            "the manifest is the realized set's: pass no model"
            if named is None
            else f"the manifest is {named['name']}@{named['version']}'s: pass its model"
        )
    if model is not None:
        if (model.name, model.version) != (named["name"], named["version"]):
            raise UsageError(
                f"the model is {model.spec}; the manifest is {named['name']}@{named['version']}'s"
            )
        if model.computed_hash() != named["config_hash"]:
            raise ReproductionMismatch(
                f"{model.spec} is not the configuration {original['run_id']} was made with",
                problems=[
                    f"model: the configuration hashes to {model.computed_hash()}; the "
                    f"original's to {named['config_hash']}"
                ],
                manifest=str(manifest_path),
                run_id=original["run_id"],
            )
    ours = diagnostics_block(NO_DIAGNOSTICS)
    if original["diagnostics"]["config_hash"] != ours["config_hash"]:
        raise ReproductionMismatch(
            f"{original['run_id']} was judged under a diagnostics configuration this version "
            "does not apply",
            problems=[
                f"diagnostics: the original's configuration hashes to "
                f"{original['diagnostics']['config_hash']}; norn {_version()} applies "
                f"{ours['config_hash']} (ADR 0007 decision 7)"
            ],
            manifest=str(manifest_path),
            run_id=original["run_id"],
        )
    # A CMA or a return model version keeps no state (norn.cma_run, norn.ret_run):
    # nothing to hand over or compare.
    stateful = model is not None and isinstance(model.config, WalkForwardConfig)
    taken_as = {i["run_id"]: i["provenance"] for i in original["inputs"] if i["read"] == "norn_run"}
    start = date.fromisoformat(original["origins"]["date_from"])
    end = date.fromisoformat(original["origins"]["date_to"])
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="norn-reproduce-", dir=work_dir) as scratch:
        where = Path(scratch)
        result = compute(
            model,
            start,
            end,
            source,
            where / "out",
            original["run_type"],
            state_dir=state_dir,
            allow_dirty=allow_dirty,
            workers=workers,
            batch_size=batch_size,
            state_out=where / "state" if stateful else None,
            artifacts=artifacts,
            input_models=input_models,
            provenance_of=taken_as or None,
        )
        again = result.manifest
        problems: list[str] = []
        for key in MANIFEST_FIELDS:
            if original.get(key) != again.get(key):
                problems.append(f"manifest.{key}: {_short(original.get(key))}, now "
                                f"{_short(again.get(key))}")  # fmt: skip
        theirs = {_UUID.sub("<run_id>", o["path"]): o for o in original["outputs"]}
        mine = {_UUID.sub("<run_id>", o["path"]): o for o in again["outputs"]}
        if set(theirs) != set(mine):
            problems.append(
                f"files: only in the original {sorted(set(theirs) - set(mine))}, only now "
                f"{sorted(set(mine) - set(theirs))}"
            )
        rows = 0
        for key in sorted(set(theirs) & set(mine)):
            want = pq.read_table(manifest_path.parent / theirs[key]["path"])
            got = pq.read_table(result.artifact / mine[key]["path"])
            rows += want.num_rows
            problems += _listed(compare_tables(key, theirs[key]["dataset"], want, got), key)
        leaving = None
        if stateful:
            assert model is not None and state_dir is not None and result.state is not None
            leaving, state_problems = _compare_leaving(
                state_path(state_dir, model, end) / STATE_FILE,
                result.state / STATE_FILE,
                original["run_id"],
            )
            problems += _listed(state_problems, "state")
        report = {
            "manifest": str(manifest_path),
            "run_id": original["run_id"],
            "reproduced_run_id": result.run_id,
            "same_run_id": result.run_id == original["run_id"],
            "files_compared": len(set(theirs) & set(mine)),
            "rows_compared": rows,
            "tolerance": {"relative": RTOL, "zero": ZERO},
            "differences": {
                "inputs": input_changes(original["inputs"], again["inputs"]),
                "code": code_changes(original["code"], again["code"]),
            },
            "leaving_state": leaving,
        }
    if problems:
        raise ReproductionMismatch(
            f"the reproduction of {original['run_id']} differs from it", problems=problems,
            **report,
        )  # fmt: skip
    return Reproduction(report)


def _compare_leaving(held: Path, made: Path, run_id: str) -> tuple[str, list[str]]:
    """The state the original left, if ``held`` is it, against the one made again."""
    if not held.is_file():
        return f"not compared: no state as of its last origin in {held.parent.parent}", []
    want = _plain_state(held)
    if want.get("run_id") != run_id:
        return f"not compared: the state held is run {want.get('run_id')}'s", []
    if held.read_bytes() == made.read_bytes():
        return "identical", []
    got = _plain_state(made)
    want.pop("run_id")
    got.pop("run_id", None)
    found: list[str] = []
    compare_plain("state", want, got, found)
    return ("within tolerance" if not found else "differs"), found


def _version() -> str:
    from norn import __version__

    return __version__
