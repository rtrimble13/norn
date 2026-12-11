"""The run artifact writer (ADR 0006 decisions 3-8).

:func:`write_artifact` takes a run's datasets as Arrow tables in the layout of
:mod:`norn.artifacts.datasets` and writes ``<out>/<run_id>/``: one Parquet file per
small table, one per security-level dataset and calendar year, and ``manifest.json``.

Before anything is published it refuses (exit 4, :class:`~norn.errors.OutputInvariantError`):

- a table whose columns or types are not its dataset's, or with no rows;
- a ``run_id`` that is not the run's; a null where the layout forbids one; a key that
  repeats;
- a non-finite float (NaN or an infinity): missing is null, never NaN and never zero;
- a parameter with ``training_end`` after its refit, or a state or forecast whose refit
  is after its origin (CLAUDE.md invariant 1); a date that is not one of the run's
  origins, where the dataset is dated by them;
- a ``flags`` bit the manifest does not declare; a fallback or pending flag without its
  reason, or a reason without its flag;
- counts that disagree with the rows (:func:`derive_counts`);
- a file whose encoding is not fafnir ADR 0038 §4's, read back from the file itself;
- an artifact directory that already exists: a run is never overwritten (invariant 8).

Files are written to ``<out>/.<run_id>.partial/`` and renamed into place only once
every file and the manifest are written and checked, so a refused run leaves no
artifact. Two writes of the same tables and run give the same bytes (invariant 10).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from norn.artifacts import datasets as D
from norn.artifacts.manifest import Counts, RunInfo, build_manifest
from norn.errors import OutputInvariantError

#: zstd level 3 (fafnir ADR 0038 §4).
COMPRESSION_LEVEL = 3
#: Rows per row group, fixed so that the bytes do not depend on a library's default.
ROW_GROUP_SIZE = 1 << 20
#: Parquet's dictionary encodings, refused in every column.
_DICTIONARY = frozenset({"PLAIN_DICTIONARY", "RLE_DICTIONARY"})

_FLOATS = (D.F32, D.F64)


@dataclass(frozen=True)
class Artifact:
    """A written run artifact: its directory and its manifest."""

    path: Path
    manifest: dict[str, Any]


def _refuse(run: RunInfo, dataset: str, message: str, **context: object) -> OutputInvariantError:
    return OutputInvariantError(
        f"run {run.run_id}, {dataset}: {message}", run_id=run.run_id, dataset=dataset, **context
    )


# ---------------------------------------------------------------------------------------
# The checks on one table
# ---------------------------------------------------------------------------------------


def expected_schema(dataset: str, table: pa.Table) -> pa.Schema:
    """The schema ``table`` must have: fixed, or built from the series its columns name."""
    if dataset == "security_realized":
        names = table.schema.names
        codes = [n for n in names if n not in ("security_id", "origin_date", "flags", "run_id")]
        return D.realized_schema(codes)
    if dataset == "security_state":
        series = D.state_codes(table.schema)
        names = set(table.schema.names)
        return D.state_schema([D.StateSeries(c, f"{c}__var_h5" in names) for c in series])
    return D.fixed_schema(dataset)


def _check_schema(run: RunInfo, dataset: str, table: pa.Table) -> None:
    try:
        want = expected_schema(dataset, table)
    except ValueError as e:
        raise _refuse(run, dataset, str(e)) from None
    got = [(f.name, f.type) for f in table.schema]
    exp = [(f.name, f.type) for f in want]
    if got != exp:
        missing = [n for n, _ in exp if n not in table.schema.names]
        extra = [n for n, _ in got if n not in want.names]
        typed = [
            f"{n} is {t}, not {want.field(n).type}"
            for n, t in got
            if n in want.names and want.field(n).type != t
        ]
        order = "" if missing or extra or typed else "the columns are out of order"
        detail = "; ".join(
            x
            for x in (
                f"missing {missing}" if missing else "",
                f"not in the layout {extra}" if extra else "",
                "; ".join(typed),
                order,
            )
            if x
        )
        raise _refuse(run, dataset, f"columns are not the dataset's layout: {detail}")


def _null_count(column: pa.ChunkedArray) -> int:
    return int(column.null_count)


def _check_values(run: RunInfo, dataset: str, table: pa.Table) -> None:
    spec = D.SPECS[dataset]
    if table.num_rows == 0:
        raise _refuse(run, dataset, "no rows: leave a dataset without rows out of the artifact")
    run_ids = pc.unique(table["run_id"]).to_pylist()
    if run_ids != [run.run_id]:
        raise _refuse(run, dataset, f"run_id {sorted(map(str, run_ids))} is not the run's")
    nulls = sorted(c for c in spec.not_null if _null_count(table[c]))
    if nulls:
        raise _refuse(run, dataset, f"null in {nulls}, which the layout requires")
    for f in table.schema:
        if f.type in _FLOATS:
            col = table[f.name]
            bad = col.length() - col.null_count - int(pc.sum(pc.is_finite(col)).as_py() or 0)
            if bad:
                raise _refuse(
                    run,
                    dataset,
                    f"{bad} non-finite value(s) in {f.name}: missing is null, never NaN or zero",
                )
    _check_dates(run, dataset, table)


def _after(later: pa.ChunkedArray, earlier: pa.ChunkedArray) -> int:
    """Rows where ``later`` is before ``earlier`` (nulls compare as neither)."""
    return int(pc.sum(pc.less(later, earlier)).as_py() or 0)


def _check_dates(run: RunInfo, dataset: str, table: pa.Table) -> None:
    spec = D.SPECS[dataset]
    if spec.origins:
        dated = table[spec.date].drop_null()
        outside = pc.invert(pc.is_in(dated, value_set=pa.array(run.origins, D.DATE)))
        n = int(pc.sum(outside).as_py() or 0)
        if n:
            first = dated.filter(outside)[0].as_py()
            raise _refuse(run, dataset, f"{n} row(s) dated off the run's origins, first {first}")
    names = table.schema.names
    pairs: list[tuple[str, str, str]] = []
    if "training_end" in names:
        refit = "refit_date"
        pairs += [
            (refit, "training_end", "training_end after its refit"),
            ("training_end", "training_start", "training_start after training_end"),
        ]
    for n in names:
        if n.endswith("__refit") or (n == "refit_date" and "origin_date" in names):
            pairs.append(("origin_date", n, f"{n} after the origin"))
    for later, earlier, what in pairs:
        bad = _after(table[later], table[earlier])
        if bad:
            raise _refuse(
                run, dataset, f"{bad} row(s) with {what}: no parameter is fitted after its origin"
            )


def _codes(column: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """A key column as comparable int64 codes and its validity (null equals null)."""
    valid = column.is_valid().to_numpy(zero_copy_only=False)
    if pa.types.is_string(column.type):
        enc = pc.dictionary_encode(column).combine_chunks()
        codes = pc.fill_null(enc.indices, -1).to_numpy(zero_copy_only=False).astype(np.int64)
    else:
        ints = pc.cast(pc.cast(column, pa.int32()), pa.int64()) if column.type == D.DATE else column
        codes = pc.fill_null(ints, 0).to_numpy(zero_copy_only=False).astype(np.int64)
    return codes, valid


def sort_by_key(dataset: str, table: pa.Table) -> pa.Table:
    """``table`` in its dataset's order: by its key, nulls last. A table already in that
    order is returned as it is, not copied: a run's tables arrive sorted by batch, and
    a year chunk's copy would be its largest allocation (A6-4)."""
    keys = [(k, "ascending") for k in D.SPECS[dataset].key]
    order = pc.sort_indices(table, sort_keys=keys)
    if np.array_equal(order.to_numpy(), np.arange(table.num_rows)):
        return table
    return table.take(order)


def _check_unique(run: RunInfo, dataset: str, table: pa.Table) -> None:
    n = table.num_rows
    same = np.ones(max(n - 1, 0), dtype=bool)
    for k in D.SPECS[dataset].key:
        codes, valid = _codes(table[k])
        same &= (codes[1:] == codes[:-1]) & (valid[1:] == valid[:-1])
    if same.any():
        i = int(np.argmax(same)) + 1
        row = {k: table[k][i].as_py() for k in D.SPECS[dataset].key}
        raise _refuse(run, dataset, f"{int(same.sum())} repeated key(s), first {row}")


def _flag_columns(table: pa.Table) -> list[str]:
    return [n for n in table.schema.names if n == "flags" or n.endswith("__flags")]


def _check_flags(run: RunInfo, dataset: str, table: pa.Table) -> None:
    for name in _flag_columns(table):
        values = np.asarray(pc.fill_null(table[name], 0).to_numpy(zero_copy_only=False), np.int64)
        if values.size and values.min() < 0:
            raise _refuse(run, dataset, f"a negative {name}")
        used = 0
        for v in np.unique(values).tolist():
            used |= int(v)
        undeclared = used & ~run.declared_bits
        if undeclared:
            bits = [b for b in range(31) if undeclared >> b & 1]
            raise _refuse(run, dataset, f"{name} sets bit(s) {bits}, undeclared in flag_bits")
    pairs = [(f"{c}__fallback", f"{c}__fallback_reason") for c in D.state_codes(table.schema)] + [
        ("pending", "pending_reason")
    ]
    for flag, reason in pairs:
        if flag not in table.schema.names:
            continue
        on = pc.fill_null(table[flag], False)
        has = table[reason].is_valid()
        bad = int(pc.sum(pc.not_equal(on, has)).as_py() or 0)
        if bad:
            raise _refuse(run, dataset, f"{bad} row(s) where {flag} and {reason} disagree")


def check_table(run: RunInfo, dataset: str, table: pa.Table) -> pa.Table:
    """``table`` checked against its dataset's layout and sorted by its key (exit 4 if
    a check fails)."""
    if dataset in D.PLANNED:
        D.fixed_schema(dataset)  # raises NotImplementedError naming its milestone
    if dataset not in D.SPECS:
        raise _refuse(run, dataset, "not a dataset of the contract")
    spec = D.SPECS[dataset]
    if spec.layout == "model" and run.model is None:
        raise _refuse(run, dataset, "a model's dataset in a run with no model")
    _check_schema(run, dataset, table)
    _check_values(run, dataset, table)
    table = sort_by_key(dataset, table)
    _check_unique(run, dataset, table)
    _check_flags(run, dataset, table)
    return table


# ---------------------------------------------------------------------------------------
# The counts the rows imply
# ---------------------------------------------------------------------------------------


def _by(table: pa.Table, mask: pa.ChunkedArray, column: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for reason in table.filter(mask)[column].to_pylist():
        out[reason] = out.get(reason, 0) + 1
    return out


def _add(into: dict[str, int], more: Mapping[str, int]) -> None:
    for k, v in more.items():
        into[k] = into.get(k, 0) + v


def derive_counts(tables: Mapping[str, pa.Table], origins: Sequence[date]) -> dict[str, Any]:
    """The counts the rows imply, for every count but ``refused``.

    ``universe`` is taken from ``security_state`` (a model run) or ``security_realized``
    (the realized set): securities with a row on each of the run's origins, an origin
    with none counting zero. It is ``None`` when the run writes neither."""
    out: dict[str, Any] = {
        "universe": None,
        "fallback": {},
        "pending": {},
        "nonconverged": 0,
        "input_dq_rows": 0,
        "fits": 0,
    }
    panel = tables.get("security_state", tables.get("security_realized"))
    if panel is not None:
        per = pc.value_counts(panel["origin_date"])
        counts = {d.as_py(): 0 for d in pa.array(origins, D.DATE)}
        for item in per.to_pylist():
            counts[item["values"]] = item["counts"]
        out["universe"] = (min(counts.values()), max(counts.values()))
    state = tables.get("security_state")
    if state is not None:
        for code in D.state_codes(state.schema):
            on = pc.fill_null(state[f"{code}__fallback"], False)
            _add(out["fallback"], _by(state, on, f"{code}__fallback_reason"))
    for name in ("security_target", "aggregate_target"):
        if name in tables:
            t = tables[name]
            _add(out["pending"], _by(t, t["pending"], "pending_reason"))
    for name in ("security_param", "param"):
        if name in tables:
            t = tables[name]
            out["fits"] += t.num_rows
            out["nonconverged"] += int(pc.sum(pc.equal(t["converged"], False)).as_py() or 0)
    for t in tables.values():
        if "input_dq" in t.schema.names:
            out["input_dq_rows"] += int(pc.sum(t["input_dq"]).as_py() or 0)
    for k in ("fallback", "pending"):
        out[k] = dict(sorted(out[k].items()))
    return out


def check_counts(run: RunInfo, tables: Mapping[str, pa.Table], counts: Counts) -> None:
    """Refuse (exit 4) counts that disagree with the rows."""
    rows = derive_counts(tables, run.origins)
    stated = counts.block()
    stated["universe"] = counts.universe
    diffs = []
    for k, v in rows.items():
        if k == "universe" and v is None:
            continue
        mine = dict(sorted(stated[k].items())) if isinstance(stated[k], dict) else stated[k]
        if mine != v:
            diffs.append(f"{k}: stated {mine}, rows give {v}")
    if diffs:
        raise OutputInvariantError(
            f"run {run.run_id}: the summary disagrees with the rows: " + "; ".join(diffs),
            run_id=run.run_id,
        )


# ---------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------


def _write_parquet(table: pa.Table, path: Path) -> None:
    encodings = {f.name: D.ENCODINGS[f.type] for f in table.schema}
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression="zstd",
        compression_level=COMPRESSION_LEVEL,
        use_dictionary=False,
        column_encoding=encodings,
        row_group_size=ROW_GROUP_SIZE,
        data_page_version="2.0",
        write_statistics=True,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_columns(path: Path) -> list[dict[str, str]]:
    """Each column's name, Arrow type and Parquet encoding, read back from the file; a
    column whose encoding is not fafnir ADR 0038 §4's is refused (exit 4)."""
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    meta = pf.metadata
    out = []
    for i, f in enumerate(schema):
        want = D.ENCODINGS[f.type]
        for g in range(meta.num_row_groups):
            col = meta.row_group(g).column(i)
            used = set(col.encodings)
            data = used - {"RLE"} if want != "RLE" else used
            if used & _DICTIONARY or data != {want} or col.compression != "ZSTD":
                raise OutputInvariantError(
                    f"{path.name}: column {f.name} is written {sorted(used)} with "
                    f"{col.compression}, not {want} with ZSTD (fafnir ADR 0038 §4)"
                )
        out.append({"name": f.name, "type": str(f.type), "encoding": want})
    return out


def _date_range(spec: D.Spec, table: pa.Table, run: RunInfo) -> tuple[date, date]:
    dated = table[spec.date].drop_null()
    if len(dated) == 0:
        return run.origins[0], run.origins[-1]
    lo, hi = pc.min_max(dated).values()
    return lo.as_py(), hi.as_py()


def _write_dataset(
    run: RunInfo, dataset: str, table: pa.Table, staging: Path
) -> list[dict[str, Any]]:
    spec = D.SPECS[dataset]
    token = None if run.model is None else D.model_token(run.model.name, run.model.version)
    parts: list[tuple[int | None, pa.Table]]
    if spec.security_level:
        years = pc.year(table[spec.date])
        found = sorted(pc.unique(years).to_pylist())
        # One year (a year chunk, a night) is the table itself, not a filtered copy.
        parts = (
            [(int(found[0]), table)]
            if len(found) == 1
            else [(int(y), table.filter(pc.equal(years, y))) for y in found]
        )
    else:
        parts = [(None, table)]
    entries = []
    for year, part in parts:
        rel = D.path(dataset, run.run_id, year=year, model_token=token)
        target = staging / rel
        _write_parquet(part, target)
        lo, hi = _date_range(spec, part, run)
        entries.append(
            {
                "path": rel,
                "dataset": dataset,
                "sha256": sha256_file(target),
                "row_count": part.num_rows,
                "year": year,
                "date_from": lo.isoformat(),
                "date_to": hi.isoformat(),
                "columns": file_columns(target),
            }
        )
    return entries


def manifest_text(manifest: Mapping[str, Any]) -> str:
    """The manifest as written: two-space indent, keys in the contract's order, UTF-8."""
    return json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"


def write_artifact(
    out: Path, run: RunInfo, tables: Mapping[str, pa.Table], counts: Counts
) -> Artifact:
    """Check ``tables``, write them and the manifest under ``out/<run_id>/``, and return
    the artifact. Refuses (exit 4) before anything is published; see the module."""
    final = out / run.run_id
    if final.exists():
        raise OutputInvariantError(
            f"run {run.run_id}: {final} exists; a run is never overwritten (invariant 8)",
            run_id=run.run_id,
        )
    if not tables:
        raise OutputInvariantError(f"run {run.run_id}: an artifact with no files")
    checked = {name: check_table(run, name, tables[name]) for name in sorted(tables)}
    check_counts(run, checked, counts)
    staging = out / f".{run.run_id}.partial"
    if staging.exists():
        shutil.rmtree(staging)  # a write of this run that did not finish
    staging.mkdir(parents=True)
    try:
        entries: list[dict[str, Any]] = []
        for name in sorted(checked):
            entries += _write_dataset(run, name, checked[name], staging)
        manifest = build_manifest(run, entries, counts)
        (staging / "manifest.json").write_text(manifest_text(manifest), encoding="utf-8")
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return Artifact(final, manifest)
