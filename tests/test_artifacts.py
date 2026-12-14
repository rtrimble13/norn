"""The artifact writer and manifest (test strategy, test 7; ADR 0006; A6-2).

Small hand-made tables check what the writer guarantees: the layout and encoding of
every file, read back from the file itself; checksums, row counts and date ranges; the
year partitions and paths of the contract; identical bytes on a second write; and every
refusal (exit 4), with nothing published. Then the engine's own output: the golden
fixture's walk for a few securities, assembled into the datasets, checked value for
value against the walk's rows and written as an artifact the contract accepts.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from golden import READS_DIR
from norn import realized as R
from norn import walkforward as W
from norn.artifacts import assemble as A
from norn.artifacts import datasets as D
from norn.artifacts import writer as WR
from norn.artifacts.manifest import (
    Counts,
    FlagBit,
    ModelRef,
    RunInfo,
    code_block,
    provenance,
    validate_manifest,
)
from norn.data import FixtureSource
from norn.errors import ExitCode, OutputInvariantError

RUN = "3f1c2a9e-7b4d-5e21-9a0c-6d8e4f2b1c75"
MODEL = ModelRef(
    "us_vol_v1",
    "1",
    "volatility",
    "51edf18948be4ad0aa821539b6920dca95e7f78781581a9697425138a5924c77",
)
D1, D2, D3 = date(2024, 12, 30), date(2024, 12, 31), date(2025, 1, 2)
ORIGINS = (D1, D2, D3)
SERIES = [D.StateSeries("sec_vol_ewma"), D.StateSeries("sec_vol_har_rv", har=True)]


def run_info(**changes: Any) -> RunInfo:
    base = RunInfo(
        run_id=RUN,
        run_type="backfill",
        model=MODEL,
        origins=ORIGINS,
        code=code_block("0123456789abcdef0123456789abcdef01234567"),
        diagnostics={"fallback_share": {"threshold": 0.05}},
        started_at=datetime(2026, 12, 10, 1, 0, tzinfo=UTC),
        finished_at=datetime(2026, 12, 10, 1, 5, tzinfo=UTC),
        host="test-host",
        inputs=[
            {
                "read": "norn_state",
                "session": "2024-12-27",
                "sha256": "c" * 64,
                "run_id": "5b2d1e8f-3c4a-5d6e-8f7a-9b0c1d2e3f4a",
            }
        ],
        flag_bits=A.FLAG_BITS,
    )
    return replace(base, **changes)


def state_table() -> pa.Table:
    """Two securities over three origins across a year end, written out of order."""
    rows = [
        # (sid, origin, ewma h1, ewma fb, reason, har h1, h5, h21, har refit, har fb, har reason)
        (2, D3, 4.0e-4, False, None, 4.1e-4, 2.1e-3, 8.6e-3, D2, False, None),
        (1, D1, 1.0e-4, False, None, 1.1e-4, 5.6e-4, 2.3e-3, date(2024, 11, 29), False, None),
        (1, D2, 1.2e-4, False, None, 1.3e-4, 6.6e-4, 2.7e-3, D2, True, "singular_design"),
        (2, D1, 3.0e-4, False, None, None, None, None, None, None, None),
        (2, D2, 3.3e-4, False, None, 3.4e-4, 1.7e-3, 7.1e-3, D2, False, None),
        (1, D3, 1.4e-4, False, None, 1.5e-4, 7.6e-4, 3.1e-3, D2, False, None),
    ]
    sid, origin, e1, efb, er, h1, h5, h21, hr, hfb, hre = map(list, zip(*rows, strict=True))
    har_flags = [
        (A.FALLBACK if f else 0) | (A.ABSENT if v is None else 0)
        for f, v in zip(hfb, h1, strict=True)
    ]
    cols = {
        "security_id": sid,
        "origin_date": origin,
        "sec_vol_ewma__var_h1": e1,
        "sec_vol_ewma__refit": [None] * len(rows),
        "sec_vol_ewma__fallback": efb,
        "sec_vol_ewma__fallback_reason": er,
        "sec_vol_ewma__flags": [0] * len(rows),
        "sec_vol_har_rv__var_h1": h1,
        "sec_vol_har_rv__var_h5": h5,
        "sec_vol_har_rv__var_h21": h21,
        "sec_vol_har_rv__refit": hr,
        "sec_vol_har_rv__fallback": hfb,
        "sec_vol_har_rv__fallback_reason": hre,
        "sec_vol_har_rv__flags": har_flags,
        "input_dq": [False, False, False, False, True, False],
        "run_id": [RUN] * len(rows),
    }
    return pa.table(cols, schema=D.state_schema(SERIES))


def param_table() -> pa.Table:
    schema = D.fixed_schema("security_param")
    row: dict[str, Any] = dict.fromkeys(schema.names)
    row.update(
        security_id=1,
        series_code="sec_vol_har_rv",
        refit_date=D2,
        horizon_sessions=5,
        training_start=date(2015, 1, 2),
        training_end=D2,
        n_obs=2520,
        har_b0=1e-5,
        har_bd=0.3,
        har_bw=0.4,
        har_bm=0.2,
        long_run_var_shrunk=1.2e-4,
        converged=None,
        run_id=RUN,
    )
    refused = dict(row, security_id=2, horizon_sessions=None, series_code="sec_vol_gjr_skewt")
    refused.update(
        dict.fromkeys(("har_b0", "har_bd", "har_bw", "har_bm")),
        converged=False,
        fallback_reason="not_converged",
    )
    return pa.Table.from_pylist([refused, row], schema=schema)


def diagnostic_table() -> pa.Table:
    schema = D.fixed_schema("diagnostic")
    return pa.Table.from_pylist(
        [
            {
                "series_code": None,
                "origin_date": None,
                "scope": "output",
                "name": "fallback_share",
                "level": None,
                "entity_code": None,
                "value": 0.01,
                "threshold": 0.05,
                "breached": False,
                "run_id": RUN,
            }
        ],
        schema=schema,
    )


def tables() -> dict[str, pa.Table]:
    return {
        "security_state": state_table(),
        "security_param": param_table(),
        "diagnostic": diagnostic_table(),
    }


COUNTS = Counts(
    universe=(2, 2),
    refused={"short_history": 1},
    fallback={"singular_design": 1},
    nonconverged=1,
    input_dq_rows=1,
    fits=2,
)


def write(out: Path, t: dict[str, pa.Table] | None = None, **changes: Any) -> WR.Artifact:
    counts = changes.pop("counts", COUNTS)
    return WR.write_artifact(out, run_info(**changes), tables() if t is None else t, counts)


# ---------------------------------------------------------------------------------------
# What a written artifact holds
# ---------------------------------------------------------------------------------------


def test_the_artifact_follows_the_contract(tmp_path: Path) -> None:
    art = write(tmp_path)
    assert art.path == tmp_path / RUN
    manifest = json.loads((art.path / "manifest.json").read_text())
    validate_manifest(manifest)
    assert manifest == art.manifest
    assert manifest["provenance"] == "backfilled" and manifest["model"]["name"] == "us_vol_v1"
    assert manifest["code"]["arch_version"] == "9.0.0"
    paths = sorted(o["path"] for o in manifest["outputs"])
    model_dir = "model=us_vol_v1.1"
    assert paths == [
        "diagnostic.parquet",
        f"security_param/{model_dir}/year=2024/{RUN}.parquet",
        f"security_state/{model_dir}/year=2024/{RUN}.parquet",
        f"security_state/{model_dir}/year=2025/{RUN}.parquet",
    ]
    on_disk = sorted(str(p.relative_to(art.path)) for p in art.path.rglob("*") if p.is_file())
    assert on_disk == sorted([*paths, "manifest.json"])  # nothing the manifest omits
    assert not list(tmp_path.glob(".*.partial"))


def test_every_file_matches_its_manifest_entry(tmp_path: Path) -> None:
    art = write(tmp_path)
    for entry in art.manifest["outputs"]:
        path = art.path / entry["path"]
        assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        table = pq.read_table(path)
        assert entry["row_count"] == table.num_rows
        assert [c["name"] for c in entry["columns"]] == table.schema.names
        assert [c["type"] for c in entry["columns"]] == [str(t) for t in table.schema.types]
        assert set(table["run_id"].to_pylist()) == {RUN}


def test_the_encoding_is_fafnir_adr_0038s_read_from_the_files(tmp_path: Path) -> None:
    art = write(tmp_path)
    expected = {
        "float": "BYTE_STREAM_SPLIT",
        "double": "BYTE_STREAM_SPLIT",
        "int32": "DELTA_BINARY_PACKED",
        "int64": "DELTA_BINARY_PACKED",
        "date32[day]": "DELTA_BINARY_PACKED",
        "bool": "RLE",
        "string": "PLAIN",
    }
    for entry in art.manifest["outputs"]:
        meta = pq.ParquetFile(art.path / entry["path"]).metadata
        for i, col in enumerate(entry["columns"]):
            assert col["encoding"] == expected[col["type"]]
            chunk = meta.row_group(0).column(i)
            assert chunk.compression == "ZSTD"
            assert not {"PLAIN_DICTIONARY", "RLE_DICTIONARY"} & set(chunk.encodings)
            assert col["encoding"] in chunk.encodings


def test_precision_and_nulls(tmp_path: Path) -> None:
    """State float64 and HAR's own horizons float32; a missing value is null, never NaN."""
    art = write(tmp_path)
    t = pq.read_table(art.path / art.manifest["outputs"][2]["path"])
    assert t.schema.field("sec_vol_har_rv__var_h1").type == pa.float64()
    assert t.schema.field("sec_vol_har_rv__var_h5").type == pa.float32()
    row = t.filter(pc.and_(pc.equal(t["security_id"], 2), pc.equal(t["origin_date"], D1)))
    assert row["sec_vol_har_rv__var_h1"].to_pylist() == [None]
    assert row["sec_vol_har_rv__var_h5"].null_count == 1
    assert row["sec_vol_har_rv__flags"].to_pylist() == [A.ABSENT]
    assert row["sec_vol_ewma__var_h1"].to_pylist() == [3.0e-4]  # float64, exactly


def test_files_are_sorted_and_split_by_year(tmp_path: Path) -> None:
    art = write(tmp_path)
    state = [o for o in art.manifest["outputs"] if o["dataset"] == "security_state"]
    assert [(o["year"], o["date_from"], o["date_to"], o["row_count"]) for o in state] == [
        (2024, "2024-12-30", "2024-12-31", 4),
        (2025, "2025-01-02", "2025-01-02", 2),
    ]
    t = pq.read_table(art.path / state[0]["path"])
    keys = list(zip(t["security_id"].to_pylist(), t["origin_date"].to_pylist(), strict=True))
    assert keys == sorted(keys)
    diag = next(o for o in art.manifest["outputs"] if o["dataset"] == "diagnostic")
    assert (diag["year"], diag["date_from"], diag["date_to"]) == (None, "2024-12-30", "2025-01-02")


def test_the_same_run_writes_the_same_bytes(tmp_path: Path) -> None:
    a = write(tmp_path / "a")
    b = write(
        tmp_path / "b", t={k: v.take(list(range(v.num_rows))[::-1]) for k, v in tables().items()}
    )
    files = sorted(p.relative_to(a.path) for p in a.path.rglob("*") if p.is_file())
    for rel in files:
        assert (a.path / rel).read_bytes() == (b.path / rel).read_bytes(), rel


def test_provenance_follows_the_run_type() -> None:
    assert provenance("daily") == "live"
    assert provenance("backfill") == provenance("research") == "backfilled"


def test_the_realized_set_has_no_model(tmp_path: Path) -> None:
    codes = ["sec_rv_yz_21"]
    t = pa.table(
        {
            "security_id": [1, 1],
            "origin_date": [D1, D2],
            "sec_rv_yz_21": [1e-4, None],
            "flags": [0, A.ABSENT],
            "run_id": [RUN, RUN],
        },
        schema=D.realized_schema(codes),
    )
    art = write(tmp_path, {"security_realized": t}, model=None, counts=Counts(universe=(0, 1)))
    assert art.manifest["model"] is None
    assert art.manifest["outputs"][0]["path"] == f"security_realized/year=2024/{RUN}.parquet"


# ---------------------------------------------------------------------------------------
# Refusals: exit 4, and nothing published
# ---------------------------------------------------------------------------------------


def _set(dataset: str, column: str, row: int, value: Any) -> Callable[[dict[str, pa.Table]], None]:
    def change(t: dict[str, pa.Table]) -> None:
        table = t[dataset]
        values = table[column].to_pylist()
        values[row] = value
        i = table.schema.get_field_index(column)
        t[dataset] = table.set_column(
            i, table.schema.field(i), pa.array(values, table.schema.field(i).type)
        )

    return change


def _cast(dataset: str, column: str, type_: pa.DataType) -> Callable[[dict[str, pa.Table]], None]:
    def change(t: dict[str, pa.Table]) -> None:
        table = t[dataset]
        i = table.schema.get_field_index(column)
        t[dataset] = table.set_column(i, pa.field(column, type_), pc.cast(table[column], type_))

    return change


def _drop(dataset: str, column: str) -> Callable[[dict[str, pa.Table]], None]:
    def change(t: dict[str, pa.Table]) -> None:
        t[dataset] = t[dataset].drop_columns([column])

    return change


def _dup(t: dict[str, pa.Table]) -> None:
    t["security_param"] = pa.concat_tables([t["security_param"], t["security_param"].slice(1, 1)])


def _empty(t: dict[str, pa.Table]) -> None:
    t["diagnostic"] = t["diagnostic"].slice(0, 0)


REFUSALS: dict[str, tuple[Callable[[dict[str, pa.Table]], None], str]] = {
    "training_end after the refit": (
        _set("security_param", "training_end", 1, date(2025, 1, 2)),
        "training_end after its refit",
    ),
    "a refit after the origin": (
        _set("security_state", "sec_vol_har_rv__refit", 1, date(2025, 1, 2)),
        "sec_vol_har_rv__refit after the origin",
    ),
    "NaN": (_set("security_state", "sec_vol_ewma__var_h1", 0, math.nan), "non-finite"),
    "infinity": (_set("security_param", "har_b0", 1, math.inf), "non-finite"),
    "a NaN float32": (_set("security_state", "sec_vol_har_rv__var_h5", 0, math.nan), "non-finite"),
    "a null where the layout forbids it": (
        _set("security_param", "n_obs", 0, None),
        "null in ['n_obs']",
    ),
    "a float64 panel value": (
        _cast("security_state", "sec_vol_har_rv__var_h5", pa.float64()),
        "sec_vol_har_rv__var_h5 is double, not float",
    ),
    "a float32 state": (
        _cast("security_state", "sec_vol_ewma__var_h1", pa.float32()),
        "sec_vol_ewma__var_h1 is float, not double",
    ),
    "a missing column": (_drop("security_param", "kappa"), "missing ['kappa']"),
    "a repeated key": (_dup, "repeated key"),
    "another run's id": (
        _set("security_param", "run_id", 0, "5b2d1e8f-3c4a-5d6e-8f7a-9b0c1d2e3f4a"),
        "is not the run's",
    ),
    "a date off the origins": (
        _set("security_state", "origin_date", 0, date(2025, 1, 3)),
        "dated off the run's origins",
    ),
    "an undeclared flag bit": (
        _set("security_state", "sec_vol_ewma__flags", 0, 1 << 7),
        "bit(s) [7]",
    ),
    "a fallback without its reason": (
        _set("security_state", "sec_vol_ewma__fallback", 0, True),
        "disagree",
    ),
    "a table without rows": (_empty, "no rows"),
}


@pytest.mark.parametrize("case", sorted(REFUSALS))
def test_the_writer_refuses(tmp_path: Path, case: str) -> None:
    change, message = REFUSALS[case]
    t = tables()
    change(t)
    with pytest.raises(OutputInvariantError, match=None) as got:
        write(tmp_path, t)
    assert got.value.exit_code is ExitCode.OUTPUT_INVALID
    assert message in got.value.message, got.value.message
    assert list(tmp_path.iterdir()) == []  # nothing published, no staging left


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("fallback", {"singular_design": 2}, "fallback: stated"),
        ("fits", 3, "fits: stated 3, rows give 2"),
        ("nonconverged", 0, "nonconverged"),
        ("input_dq_rows", 0, "input_dq_rows"),
        ("universe", (1, 2), "universe"),
    ],
)
def test_a_summary_that_disagrees_with_the_rows_is_refused(
    tmp_path: Path, field: str, value: Any, message: str
) -> None:
    with pytest.raises(OutputInvariantError) as got:
        write(tmp_path, counts=replace(COUNTS, **{field: value}))
    assert got.value.exit_code is ExitCode.OUTPUT_INVALID
    assert message in got.value.message
    assert list(tmp_path.iterdir()) == []


def test_an_origin_without_rows_counts_zero_in_the_universe() -> None:
    state = state_table().filter(pc.not_equal(pc.field("origin_date"), D3))
    got = WR.derive_counts({"security_state": state}, ORIGINS)
    assert got["universe"] == (0, 2)


def test_a_run_is_never_overwritten(tmp_path: Path) -> None:
    write(tmp_path)
    before = sorted(p.read_bytes() for p in (tmp_path / RUN).rglob("*") if p.is_file())
    with pytest.raises(OutputInvariantError, match="never overwritten"):
        write(tmp_path)
    after = sorted(p.read_bytes() for p in (tmp_path / RUN).rglob("*") if p.is_file())
    assert before == after


def test_a_model_dataset_needs_a_model(tmp_path: Path) -> None:
    with pytest.raises(OutputInvariantError, match="no model"):
        write(tmp_path, model=None)


def test_the_covariance_layout_is_flat_and_keyed_by_its_packing() -> None:
    schema = D.fixed_schema("asset_class_covariance")
    assert all(not pa.types.is_nested(f.type) for f in schema)
    assert D.SPECS["asset_class_covariance"].key == ("series_code", "origin_date", "position")


def test_a_dictionary_encoded_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.parquet"
    pq.write_table(state_table(), path, compression="zstd", use_dictionary=True)
    with pytest.raises(OutputInvariantError, match="fafnir ADR 0038"):
        WR.file_columns(path)


def test_run_info_refuses_what_the_manifest_cannot_say() -> None:
    with pytest.raises(ValueError, match="UUID"):
        run_info(run_id="not-a-uuid")
    with pytest.raises(ValueError, match="timezone"):
        run_info(started_at=datetime(2026, 12, 10, 1, 0))
    with pytest.raises(ValueError, match="ascending"):
        run_info(origins=(D2, D1))
    with pytest.raises(ValueError, match="distinct"):
        run_info(flag_bits=(FlagBit(0, "a", "a"), FlagBit(0, "b", "b")))


# ---------------------------------------------------------------------------------------
# The engine's output, assembled
# ---------------------------------------------------------------------------------------

START, END = date(2024, 1, 2), date(2025, 1, 31)
#: plain stock, the planted GJR-skew-t failure, a short history, the NAV fund, an ETF
IDS = (1001, 1009, 1010, 1044, 1045)
METHODS = [
    A.SeriesMethod("sec_vol_ewma", W.Model.EWMA),
    A.SeriesMethod("sec_vol_garch_t", W.Model.GARCH_T),
    A.SeriesMethod("sec_vol_gjr_skewt", W.Model.GJR_SKEWT),
    A.SeriesMethod("sec_vol_har_rv", W.Model.HAR),
]
DQ = pa.table(
    {
        "origin": pa.array([date(2024, 3, 1)], pa.date32()),
        "security_id": pa.array([1001], pa.int64()),
    }
)


@pytest.fixture(scope="module")
def walked() -> W.WalkForwardResult:
    return W.run(FixtureSource(READS_DIR), START, END, security_ids=IDS)


@pytest.fixture(scope="module")
def assembled(walked: W.WalkForwardResult) -> dict[str, pa.Table]:
    out = {
        "security_state": A.security_state(walked, METHODS, DQ, RUN),
        "security_monthend": A.security_monthend(walked, METHODS, DQ, RUN),
        "security_param": A.security_param(walked, METHODS, RUN),
    }
    return {k: v for k, v in out.items() if v is not None}


def _row(walked: W.WalkForwardResult, model: W.Model, horizon: int) -> dict[tuple[date, int], Any]:
    rows = walked.rows.filter(
        pc.and_(
            pc.equal(walked.rows["model"], model.value), pc.equal(walked.rows["horizon"], horizon)
        )
    )
    return {(r["origin"], r["security_id"]): r for r in rows.to_pylist()}


def test_the_state_carries_the_walks_values(
    walked: W.WalkForwardResult, assembled: dict[str, pa.Table]
) -> None:
    state = assembled["security_state"].to_pylist()
    for s in METHODS:
        h1 = _row(walked, s.method, 1)
        for r in state:
            got = h1.get((r["origin_date"], r["security_id"]))
            if got is None:
                assert r[f"{s.code}__var_h1"] is None
                assert r[f"{s.code}__flags"] & A.ABSENT
                continue
            assert r[f"{s.code}__var_h1"] == got["value"]  # float64, exactly
            assert r[f"{s.code}__refit"] == got["training_end"]
    h5 = _row(walked, W.Model.HAR, 5)
    for r in state:
        got = h5.get((r["origin_date"], r["security_id"]))
        want = None if got is None else pa.scalar(got["value"], pa.float32()).as_py()
        assert r["sec_vol_har_rv__var_h5"] == want


def test_the_planted_failure_is_flagged_with_its_code(assembled: dict[str, pa.Table]) -> None:
    state = assembled["security_state"]
    mine = state.filter(pc.equal(state["security_id"], 1009))
    reasons = set(mine["sec_vol_gjr_skewt__fallback_reason"].drop_null().to_pylist())
    assert "nonstationary" in reasons
    served = mine.filter(pc.equal(mine["sec_vol_gjr_skewt__fallback_reason"], "nonstationary"))
    assert all(f & A.FALLBACK for f in served["sec_vol_gjr_skewt__flags"].to_pylist())
    assert all(served["sec_vol_gjr_skewt__fallback"].to_pylist())


def test_input_dq_marks_only_the_flagged_pair(assembled: dict[str, pa.Table]) -> None:
    state = assembled["security_state"]
    flagged = state.filter(state["input_dq"])
    assert list(
        zip(flagged["origin_date"].to_pylist(), flagged["security_id"].to_pylist(), strict=True)
    ) == [(date(2024, 3, 1), 1001)]


def test_every_refit_is_a_parameter_row(
    walked: W.WalkForwardResult, assembled: dict[str, pa.Table]
) -> None:
    param = assembled["security_param"]
    assert param.num_rows == walked.refits.num_rows
    accepted = param.filter(pc.is_null(param["fallback_reason"]))
    params = {
        (r["security_id"], r["model"], r["training_end"]): r for r in walked.params.to_pylist()
    }
    codes = {s.code: s.method.value for s in METHODS}
    for r in accepted.to_pylist():
        if r["series_code"] == "sec_vol_har_rv":
            assert r["har_b0"] is not None and r["omega"] is None and r["converged"] is None
            continue
        p = params[(r["security_id"], codes[r["series_code"]], r["training_end"])]
        for c in ("omega", "alpha", "beta", "gamma", "nu", "kappa", "z_q99", "z_es99"):
            assert r[c] == p[c]
        assert r["loglik"] == p["loglik"] and r["converged"] is True
    refused = param.filter(pc.is_valid(param["fallback_reason"]))
    assert refused.num_rows > 0
    assert refused["omega"].null_count == refused.num_rows  # a refused fit has no parameters


def test_the_monthend_rows_are_the_stored_horizons(
    walked: W.WalkForwardResult, assembled: dict[str, pa.Table]
) -> None:
    monthend = assembled["security_monthend"]
    want = walked.rows.filter(pc.greater_equal(walked.rows["horizon"], 63))
    assert monthend.num_rows == want.num_rows
    assert set(monthend["horizon_sessions"].to_pylist()) == {63, 126, 252}
    assert set(monthend["origin_date"].to_pylist()) <= set(walked.origins.month_end)


def test_the_assembled_run_is_a_valid_artifact(
    tmp_path: Path, walked: W.WalkForwardResult, assembled: dict[str, pa.Table]
) -> None:
    rows = WR.derive_counts(assembled, walked.origins.daily)
    refused: dict[str, int] = {}
    for (_, reason), n in walked.absent_counts().items():
        refused[reason] = refused.get(reason, 0) + n
    counts = Counts(
        universe=rows["universe"],
        refused=refused,
        fallback=rows["fallback"],
        nonconverged=rows["nonconverged"],
        input_dq_rows=rows["input_dq_rows"],
        fits=rows["fits"],
    )
    assert counts.input_dq_rows >= 1 and counts.fallback.get("nonstationary", 0) > 0
    run = run_info(origins=walked.origins.daily, inputs=list(walked.lineage))
    art = WR.write_artifact(tmp_path, run, assembled, counts)
    validate_manifest(json.loads((art.path / "manifest.json").read_text()))
    assert {i["read"] for i in art.manifest["inputs"]} >= {"panel_prices", "panel_calendar"}


def test_the_realized_set_assembles_by_code(tmp_path: Path) -> None:
    est = R.realized(FixtureSource(READS_DIR), date(2024, 12, 2), date(2024, 12, 31))
    codes = {"yang_zhang_21": "sec_rv_yz_21", "cc_63": "sec_rv_cc_63"}
    t = A.security_realized(est, codes, RUN)
    assert t.schema == D.realized_schema(list(codes.values()))
    for name, code in codes.items():
        want = [
            None if v is None else pa.scalar(v, pa.float32()).as_py()
            for v in est.values[name].to_pylist()
        ]
        assert t[code].to_pylist() == want
    absent = [f & A.ABSENT != 0 for f in t["flags"].to_pylist()]
    nulls = [
        a is None or b is None
        for a, b in zip(t["sec_rv_yz_21"].to_pylist(), t["sec_rv_cc_63"].to_pylist(), strict=True)
    ]
    assert absent == nulls
    run = run_info(model=None, origins=tuple(sorted(set(t["origin_date"].to_pylist()))))
    rows = WR.derive_counts({"security_realized": t}, run.origins)
    art = WR.write_artifact(
        tmp_path, run, {"security_realized": t}, Counts(universe=rows["universe"])
    )
    assert art.manifest["outputs"][0]["dataset"] == "security_realized"
    with pytest.raises(ValueError, match="not realized estimates"):
        A.security_realized(est, {"nope": "sec_rv_nope"}, RUN)
