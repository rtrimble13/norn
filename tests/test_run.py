"""A run: the starting state, the derived run id, input_dq and ``norn compute`` (A6-3,
norn#26; ADR 0006 decisions 8-12 and its A6-3 amendment).

What can silently go wrong: a run that starts cold, or from another run's state, where
its model has history; a run whose output depends on how it was split into runs,
batches or processes; a run id that two different runs share, or that one run does not
keep when made again; a backfill labelled live; a flag read as open before it was
detected, at an origin a live run had already made.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from golden import READS_DIR, golden_model
from norn import run as RUN
from norn import state as S
from norn.artifacts import writer as WR
from norn.cli import main
from norn.errors import ExitCode, InputError, UsageError

SHA = "0123456789abcdef0123456789abcdef01234567"
FIRST, SPLIT, LAST = date(2024, 1, 2), date(2024, 1, 31), date(2024, 2, 29)
SOURCE = RUN.SourceSpec(fixture=READS_DIR)


@pytest.fixture(autouse=True)
def _commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", SHA)


def _tables(result: RUN.RunResult) -> dict[str, pa.Table]:
    """Each dataset's rows over the artifact's files, without ``run_id``."""
    parts: dict[str, list[pa.Table]] = {}
    for entry in result.manifest["outputs"]:
        table = pq.read_table(result.artifact / entry["path"]).drop(["run_id"])
        parts.setdefault(entry["dataset"], []).append(table)
    return {k: pa.concat_tables(v) for k, v in sorted(parts.items())}


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One run over January and February, in two worker processes; the same origins as
    two runs, the second from the state the first left, in this process."""
    tmp = tmp_path_factory.mktemp("runs")
    model = golden_model()
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("NORN_GIT_SHA", SHA)
        one = RUN.compute(
            model, FIRST, LAST, SOURCE, tmp / "one", "backfill",
            state_dir=tmp / "state-one", workers=2, batch_size=7,
        )  # fmt: skip
        a = RUN.compute(
            model, FIRST, SPLIT, SOURCE, tmp / "two", "backfill",
            state_dir=tmp / "state-two", batch_size=4,
        )  # fmt: skip
        b = RUN.compute(
            model, date(2024, 2, 1), LAST, SOURCE, tmp / "two", "backfill",
            state_dir=tmp / "state-two", batch_size=50,
        )  # fmt: skip
    return {"one": one, "a": a, "b": b, "tmp": tmp}


def test_a_run_from_its_state_equals_one_run(runs: dict[str, Any]) -> None:
    """The state on disk carries everything: two runs give the one run's rows, exactly,
    whatever the batches and the processes."""
    one, a, b = _tables(runs["one"]), _tables(runs["a"]), _tables(runs["b"])
    assert set(one) == {"security_monthend", "security_param", "security_state"}
    for name, table in one.items():
        joined = pa.concat_tables([t[name] for t in (a, b) if name in t])
        assert WR.sort_by_key(name, table).equals(WR.sort_by_key(name, joined)), name
    state = runs["b"].manifest["inputs"][0]
    assert state == {
        "read": "norn_state",
        "session": SPLIT.isoformat(),
        "sha256": runs["a"].state_sha256,
        "run_id": runs["a"].run_id,
    }
    tmp = runs["tmp"]
    left = [S.load_state(tmp / d, golden_model(), LAST).state for d in ("state-one", "state-two")]
    assert S.encode(left[0], golden_model(), "x") == S.encode(left[1], golden_model(), "x")


def test_recomputing_gives_the_same_run_id_and_bytes(runs: dict[str, Any]) -> None:
    """Made again, in this process this time (the batches as before: the manifest lists
    each batch's reads), into another directory with the same state directory: the same
    id, every file the same bytes, the manifest the same but for its times."""
    first: RUN.RunResult = runs["one"]
    tmp: Path = runs["tmp"]
    again = RUN.compute(
        golden_model(), FIRST, LAST, SOURCE, tmp / "again", "backfill",
        state_dir=tmp / "state-one", workers=0, batch_size=7,
    )  # fmt: skip
    assert again.run_id == first.run_id
    for entry in first.manifest["outputs"]:
        path = entry["path"]
        assert (again.artifact / path).read_bytes() == (first.artifact / path).read_bytes()
    times = ("started_at", "finished_at")
    assert {k: v for k, v in again.manifest.items() if k not in times} == {
        k: v for k, v in first.manifest.items() if k not in times
    }


def test_a_run_made_again_keeps_its_artifact_and_leaves_its_state(
    runs: dict[str, Any],
) -> None:
    """A run that published its artifact and stopped before its state: made again, it
    writes nothing twice and leaves the state."""
    tmp: Path = runs["tmp"]
    first: RUN.RunResult = runs["a"]
    assert first.state is not None
    left = first.state / S.FILE_NAME
    held = left.read_bytes()
    left.unlink()
    first.state.rmdir()
    again = RUN.compute(
        golden_model(), FIRST, SPLIT, SOURCE, tmp / "two", "backfill",
        state_dir=tmp / "state-two", batch_size=4,
    )  # fmt: skip
    assert again.run_id == first.run_id and again.artifact == first.artifact
    assert again.manifest == first.manifest  # the one written, times and all
    assert left.read_bytes() == held


def test_the_run_id_moves_with_what_determines_the_output(runs: dict[str, Any]) -> None:
    one: RUN.RunResult = runs["one"]
    m = one.manifest
    base = {
        "model": RUN.ModelRef(**m["model"]),
        "run_type": "backfill",
        "origins": [date.fromisoformat(d) for d in m["origins"]["dates"]],
        "code": m["code"],
        "state": None,
        "diagnostics": RUN.NO_DIAGNOSTICS,
        "inputs": m["inputs"],
    }
    assert RUN.derive_run_id(**base) == one.run_id  # type: ignore[arg-type]
    # Read at another time, in other batches (another read's arguments), or in another
    # order: the same run.
    read_later = [dict(i, read_at="2030-01-01T00:00:00+00:00") for i in m["inputs"]]
    batched = [dict(i, args={"security_ids": [1001]}) for i in m["inputs"]]
    for same in (read_later, batched, m["inputs"][::-1]):
        assert RUN.derive_run_id(**{**base, "inputs": same}) == one.run_id  # type: ignore[arg-type]
    for change in (
        {"run_type": "research"},
        {"code": {**m["code"], "norn_git_sha": "f" * 40}},
        {"state": {"read": "norn_state", "session": "2023-12-29", "sha256": "0" * 64}},
        {"diagnostics": {"threshold": 1}},
        {"inputs": [dict(m["inputs"][0], fafnir_version="9.9.9"), *m["inputs"][1:]]},
        {"inputs": [*m["inputs"], {"read": "panel_statements", "relations": [], "sources": []}]},
        {"origins": base["origins"][1:]},
    ):
        assert RUN.derive_run_id(**{**base, **change}) != one.run_id, change  # type: ignore[arg-type]


def test_every_read_is_recorded_once_with_the_dq_flags_behind_input_dq(
    runs: dict[str, Any],
) -> None:
    inputs = runs["one"].manifest["inputs"]
    reads = {i["read"] for i in inputs}
    assert reads >= {
        "panel_calendar", "panel_universe", "panel_prices", "panel_bars", "panel_rates",
        "panel_attribute_snapshots", "panel_dq_flags",
    }  # fmt: skip
    keys = [json.dumps(RUN.fingerprint(i), sort_keys=True) for i in inputs]
    assert len(keys) == len(set(keys))
    (dq,) = [i for i in inputs if i["read"] == "panel_dq_flags"]
    # Backfilled: today's queue. 1008's flag of February is resolved, 1007's are on bars
    # after February: nothing is flagged (the night below flags 1007, live).
    assert dq["flag_ids"] == {}
    assert runs["one"].manifest["counts"]["input_dq_rows"] == 0


def test_a_run_without_its_state_refuses_and_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="no run state for golden_vol@1 as of 2024-01-31") as e:
        RUN.compute(
            golden_model(), date(2024, 2, 1), LAST, SOURCE, tmp_path / "out", "backfill",
            state_dir=tmp_path / "state",
        )  # fmt: skip
    assert e.value.exit_code == ExitCode.INPUT
    assert not (tmp_path / "out").exists()


def test_a_run_before_its_models_first_origin_is_refused(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="first origin is 2024-01-02"):
        RUN.compute(
            golden_model(), date(2023, 12, 29), LAST, SOURCE, tmp_path, "backfill",
            state_dir=tmp_path,
        )  # fmt: skip


@pytest.mark.parametrize("run_type", ["daily", "backfill"])
def test_allow_dirty_is_for_a_research_run_only(tmp_path: Path, run_type: str) -> None:
    with pytest.raises(UsageError, match="research run only") as e:
        RUN.compute(
            golden_model(), FIRST, LAST, SOURCE, tmp_path, run_type,  # type: ignore[arg-type]
            state_dir=tmp_path, allow_dirty=True,
        )  # fmt: skip
    assert e.value.exit_code == ExitCode.USAGE


@pytest.mark.parametrize(
    "run_type,provenance",
    [("daily", "live"), ("backfill", "backfilled"), ("research", "backfilled")],
)
def test_the_run_type_decides_provenance(tmp_path: Path, run_type: str, provenance: str) -> None:
    got = RUN.compute(
        None,
        date(2024, 3, 1),
        date(2024, 3, 5),
        SOURCE,
        tmp_path,
        run_type,  # type: ignore[arg-type]
    )
    assert got.manifest["provenance"] == provenance
    assert got.manifest["model"] is None
    assert set(_tables(got)) == {"security_realized"}


def test_the_realized_set_is_the_same_in_workers_and_reports_its_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--workers`` computes the realized set's batches in processes (norn#110; it was
    accepted and ignored before): the same run id and the same files, to the byte."""
    pools: list[int] = []

    class Pool(RUN.ProcessPoolExecutor):
        def __init__(self, max_workers: int, **kwargs: Any) -> None:
            pools.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(RUN, "ProcessPoolExecutor", Pool)
    first, last = date(2024, 3, 1), date(2024, 3, 28)
    seen: list[RUN.Progress] = []
    one = RUN.compute(None, first, last, SOURCE, tmp_path / "one", "backfill")
    assert pools == []
    two = RUN.compute(
        None, first, last, SOURCE, tmp_path / "two", "backfill",
        workers=2, batch_size=7, on_progress=seen.append,
    )  # fmt: skip
    assert pools == [2]
    assert one.run_id == two.run_id
    assert one.manifest["counts"] == two.manifest["counts"]
    assert one.manifest["counts"]["refused"]["short_history"] > 0
    assert one.manifest["outputs"] == two.manifest["outputs"]  # their sha256 among them
    done = [p.done for p in seen]
    assert done == sorted(set(done)) and done[-1] == seen[-1].securities
    assert {(p.date_from, p.date_to) for p in seen} == {(first, last)}


def test_daily_runs_from_the_state_are_live(runs: dict[str, Any]) -> None:
    """Daily runs over March's first sessions: live, from February's state, and 1007's
    stale bars of the 11th and 12th flagged the night each was detected."""
    tmp: Path = runs["tmp"]
    night = RUN.compute(
        golden_model(), date(2024, 3, 1), date(2024, 3, 12), SOURCE, tmp / "night", "daily",
        state_dir=tmp / "state-two",
    )  # fmt: skip
    m = night.manifest
    assert m["provenance"] == "live" and m["origins"]["date_to"] == "2024-03-12"
    assert m["inputs"][0]["session"] == LAST.isoformat()
    (dq,) = [i for i in m["inputs"] if i["read"] == "panel_dq_flags"]
    assert dq["flag_ids"] == {"1007": [1, 2]}
    state = _tables(night)["security_state"]
    flagged = state.filter(state["input_dq"])
    ids, days = flagged["security_id"].to_pylist(), flagged["origin_date"].to_pylist()
    assert sorted(zip(ids, days, strict=True)) == [
        (1007, date(2024, 3, 11)),
        (1007, date(2024, 3, 12)),
    ]
    assert "dq_flags_today" not in [x["code"] for x in m["limitations"]]
    assert "dq_flags_today" in [x["code"] for x in runs["one"].manifest["limitations"]]


# ---------------------------------------------------------------------------------------
# input_dq
# ---------------------------------------------------------------------------------------


def _at(day: date, hour: int, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=UTC)


SESSIONS = [date(2024, 3, d) for d in (1, 4, 5, 6, 7, 8, 11, 12)]


def _flags(*rows: tuple[int, date, str, datetime, datetime | None]) -> pa.Table:
    return pa.Table.from_pylist(
        [
            {
                "flag_id": i,
                "security_id": sid,
                "trade_date": d,
                "severity": sev,
                "detected_at": det,
                "resolved_at": res,
            }
            for i, (sid, d, sev, det, res) in enumerate(rows, start=1)
        ]  # fmt: skip
    )


def test_a_live_run_reads_a_flag_as_open_from_its_detection_to_its_resolution() -> None:
    flags = _flags(
        # detected the night of its bar, resolved the evening of the 7th
        (1, date(2024, 3, 4), "error", _at(date(2024, 3, 4), 23), _at(date(2024, 3, 7), 23)),
        # detected late, at 09:00 New York on the 8th: before the 7th's cutoff (09:30)
        (2, date(2024, 3, 5), "error", _at(date(2024, 3, 8), 14), None),
        # detected at 09:31 on the 8th: after the 7th's cutoff, and its bar has left
        # the three-session window by the 8th
        (3, date(2024, 3, 5), "error", _at(date(2024, 3, 8), 14, 31), None),
        (4, date(2024, 3, 5), "warn", _at(date(2024, 3, 5), 23), None),  # not error-level
    )
    got = RUN.input_dq(flags, SESSIONS, SESSIONS, 3, live=True)
    ids, days = got.pairs["security_id"].to_pylist(), got.pairs["origin"].to_pylist()
    pairs = list(zip(ids, days, strict=True))
    by = {sid: sorted(o for s, o in pairs if s == sid) for sid in (1, 2, 3, 4)}
    assert by[1] == [date(2024, 3, 4), date(2024, 3, 5), date(2024, 3, 6)]  # resolved the 7th
    assert by[2] == [date(2024, 3, 7)]
    assert by[3] == [] and by[4] == []
    assert got.flag_ids == {1: [1], 2: [2]}


def test_a_backfill_reads_todays_queue() -> None:
    """A backfilled run sees today's queue with today's bars: a flag open now marks every
    origin whose window holds its bar, detected when it was or not; a resolved one marks
    none (the stated limitation dq_flags_today)."""
    flags = _flags(
        (1, date(2024, 3, 4), "error", _at(date(2024, 3, 4), 23), _at(date(2024, 3, 7), 23)),
        (2, date(2024, 3, 5), "error", _at(date(2024, 4, 30), 23), None),
    )
    live = RUN.input_dq(flags, SESSIONS, SESSIONS, 3, live=True)
    back = RUN.input_dq(flags, SESSIONS, SESSIONS, 3, live=False)
    assert live.flag_ids == {1: [1]}
    assert back.flag_ids == {2: [2]}
    assert back.pairs["origin"].to_pylist() == [date(2024, 3, d) for d in (5, 6, 7)]
    assert RUN.dq_cutoff(date(2024, 3, 7)) == _at(date(2024, 3, 8), 14, 30)  # 09:30 EST


# ---------------------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------------------


def test_norn_compute_prints_the_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--format", "json", "compute", "--realized", "--from", "2024-03-01"]
    argv += ["--to", "2024-03-05", "--fixture", str(READS_DIR), "--out", str(tmp_path)]
    assert main([*argv, "--run-type", "daily"]) == ExitCode.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok" and payload["command"] == "compute"
    assert payload["provenance"] == "live" and payload["model"] is None
    assert payload["origins"] == 3 and payload["files"] == 1
    assert (tmp_path / payload["run_id"] / "manifest.json").is_file()


def test_norn_compute_refuses_with_its_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = tmp_path / "golden_vol-1.json"
    from norn.library import model_file_text

    model.write_text(model_file_text(golden_model()), encoding="utf-8")
    argv = ["--format", "json", "compute", "--model-file", str(model), "--from", "2024-02-01"]
    argv += ["--to", "2024-02-29", "--fixture", str(READS_DIR), "--out", str(tmp_path / "o")]
    argv += ["--state-dir", str(tmp_path / "s"), "--run-type", "daily"]
    assert main(argv) == ExitCode.INPUT
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "error" and "no run state" in payload["error"]["message"]
    assert main([*argv[:-2], "--run-type", "backfill", "--allow-dirty"]) == ExitCode.USAGE


def test_the_workers_forkserver_preloads_the_run() -> None:
    # The CLI imports norn.run only when a command runs: a forkserver preloading
    # __main__ alone leaves every worker to import NumPy, SciPy, arch and pyarrow into
    # its private memory, 104 MiB each, which a script importing norn.run never shows
    # (A6-4).
    from multiprocessing import forkserver

    context = RUN.pool_context()
    assert context.get_start_method() == "forkserver"
    assert forkserver._forkserver._preload_modules == ["__main__", "norn.run"]
