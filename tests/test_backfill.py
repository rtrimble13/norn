"""The backfill in chunks (A6-4, norn#27; ADR 0005 decisions 8-10, ADR 0009 decision 4).

What can silently go wrong: chunks that cut a refit month, so a chunked backfill refits
on other sessions than one run; a resumed backfill that computes origins again (two
artifacts for one origin) or skips some; a resume that trusts a state whose origins
were written somewhere else; a chunked output that differs from one run's.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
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
FIRST, JAN, LAST = date(2024, 1, 2), date(2024, 1, 31), date(2024, 3, 28)
SOURCE = RUN.SourceSpec(fixture=READS_DIR)


@pytest.fixture(autouse=True)
def _commit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", SHA)


def _tables(artifacts: list[Path]) -> dict[str, pa.Table]:
    """Each dataset's rows over the artifacts' files, without ``run_id``, sorted."""
    parts: dict[str, list[pa.Table]] = {}
    for artifact in artifacts:
        manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["outputs"]:
            table = pq.read_table(artifact / entry["path"]).drop(["run_id"])
            parts.setdefault(entry["dataset"], []).append(table)
    return {k: WR.sort_by_key(k, pa.concat_tables(v)) for k, v in sorted(parts.items())}


class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def model_runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The first quarter as one run; and as a backfill in month chunks stopped after
    January, then resumed in quarter chunks; and the same backfill once more."""
    tmp = tmp_path_factory.mktemp("backfill")
    model = golden_model()
    calls: list[tuple[date, date]] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("NORN_GIT_SHA", SHA)
        one = RUN.compute(
            model, FIRST, LAST, SOURCE, tmp / "one", "backfill",
            state_dir=tmp / "state-one", batch_size=50,
        )  # fmt: skip
        compute = RUN.compute

        def counted(*args: Any, **kwargs: Any) -> RUN.RunResult:
            calls.append((args[1], args[2]))
            return compute(*args, **kwargs)

        mp.setattr(RUN, "compute", counted)

        def stop_after_january(c: RUN.ChunkResult) -> None:
            if c.date_to == JAN:
                raise _Stop

        with pytest.raises(_Stop):
            RUN.backfill(
                model, FIRST, LAST, SOURCE, tmp / "chunks", chunk="month",
                state_dir=tmp / "state-chunks", batch_size=7, on_chunk=stop_after_january,
            )  # fmt: skip
        stopped = list(calls)
        resumed = RUN.backfill(
            model, FIRST, LAST, SOURCE, tmp / "chunks", chunk="quarter",
            state_dir=tmp / "state-chunks", workers=2, batch_size=7,
        )  # fmt: skip
        after_resume = list(calls)
        again = RUN.backfill(
            model, FIRST, LAST, SOURCE, tmp / "chunks", chunk="month",
            state_dir=tmp / "state-chunks", batch_size=7,
        )  # fmt: skip
    return {
        "tmp": tmp,
        "one": one,
        "stopped": stopped,
        "resumed": resumed,
        "after_resume": after_resume,
        "again": again,
        "calls": calls,
    }


def test_chunks_end_on_the_last_session_of_their_period() -> None:
    sessions = [date(2023, 12, 1) + timedelta(days=k) for k in range(240)]
    sessions = [d for d in sessions if d.weekday() < 5]
    months = RUN.chunk_bounds(sessions, "month")
    assert months[0] == (date(2023, 12, 1), date(2023, 12, 29))
    assert months[1][0] == date(2024, 1, 1)
    assert all(a[1] < b[0] for a, b in zip(months, months[1:], strict=False))
    quarters = RUN.chunk_bounds(sessions, "quarter")
    assert [q[1] for q in quarters[:3]] == [
        date(2023, 12, 29),
        date(2024, 3, 29),
        date(2024, 6, 28),
    ]
    years = RUN.chunk_bounds(sessions, "year")
    assert years == [(date(2023, 12, 1), date(2023, 12, 29)), (date(2024, 1, 1), sessions[-1])]
    with pytest.raises(UsageError):
        RUN.chunk_bounds(sessions, "week")  # type: ignore[arg-type]


def test_a_chunked_backfill_equals_one_run(model_runs: dict[str, Any]) -> None:
    """January as a month chunk, February and March as a quarter's: the one run's rows,
    exactly, and the same state at the end (ADR 0005 decision 9)."""
    resumed: RUN.BackfillResult = model_runs["resumed"]
    one = _tables([model_runs["one"].artifact])
    chunked = _tables([c.artifact for c in resumed.chunks if c.artifact is not None])
    assert set(one) == {"security_monthend", "security_param", "security_state"}
    assert set(chunked) == set(one)
    for name in one:
        assert chunked[name].equals(one[name]), name
    tmp: Path = model_runs["tmp"]
    model = golden_model()
    left = [S.load_state(tmp / d, model, LAST).state for d in ("state-one", "state-chunks")]
    assert S.encode(left[0], model, "x") == S.encode(left[1], model, "x")


def test_an_interrupted_backfill_resumes_after_its_last_chunk(model_runs: dict[str, Any]) -> None:
    """Stopped after January: run again, January is found complete and only February and
    March are computed, as one chunk of the size asked for now."""
    assert model_runs["stopped"] == [(FIRST, JAN)]
    assert model_runs["after_resume"] == [(FIRST, JAN), (date(2024, 2, 1), LAST)]
    resumed: RUN.BackfillResult = model_runs["resumed"]
    assert resumed.resumed_after == JAN
    assert [(c.date_from, c.date_to, c.status) for c in resumed.chunks] == [
        (FIRST, JAN, "complete"),
        (date(2024, 2, 1), LAST, "computed"),
    ]
    summary = resumed.summary()
    assert summary["computed"] == 1 and summary["complete_before"] == 1
    assert summary["origins"] == len(model_runs["one"].origins)
    first = resumed.chunks[1].artifact
    assert first is not None
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["provenance"] == "backfilled" and manifest["run_type"] == "backfill"
    assert manifest["inputs"][0]["session"] == JAN.isoformat()


def test_a_finished_backfill_computes_nothing_again(model_runs: dict[str, Any]) -> None:
    again: RUN.BackfillResult = model_runs["again"]
    assert model_runs["calls"] == model_runs["after_resume"]
    assert all(c.status == "complete" for c in again.chunks)
    assert again.resumed_after == LAST
    assert [c.run_id for c in again.chunks] == [c.run_id for c in model_runs["resumed"].chunks]


def test_a_state_whose_artifact_is_elsewhere_is_refused(
    model_runs: dict[str, Any], tmp_path: Path
) -> None:
    """The states say January was computed, but not into this directory: the backfill
    cannot account for those origins and refuses rather than skip them."""
    with pytest.raises(InputError, match="artifact is not under") as err:
        RUN.backfill(
            golden_model(), FIRST, LAST, SOURCE, tmp_path / "elsewhere",
            state_dir=model_runs["tmp"] / "state-chunks",
        )  # fmt: skip
    assert err.value.exit_code == ExitCode.INPUT
    assert not (tmp_path / "elsewhere").exists()


def test_the_realized_set_resumes_at_the_origins_no_artifact_holds(tmp_path: Path) -> None:
    """The realized set keeps no state: a backfill computes the origins no backfilled
    artifact under ``--out`` holds, and the chunks give one run's rows."""
    one = RUN.compute(None, FIRST, LAST, SOURCE, tmp_path / "one", "backfill")
    first = RUN.backfill(None, FIRST, JAN, SOURCE, tmp_path / "chunks", chunk="month")
    assert [c.status for c in first.chunks] == ["computed"]
    more = RUN.backfill(None, FIRST, LAST, SOURCE, tmp_path / "chunks", chunk="month")
    assert [(c.date_from, c.status) for c in more.chunks] == [
        (FIRST, "complete"),
        (date(2024, 2, 1), "computed"),
        (date(2024, 3, 1), "computed"),
    ]
    assert more.resumed_after == JAN
    chunked = _tables([c.artifact for c in more.chunks if c.artifact is not None])
    assert chunked["security_realized"].equals(_tables([one.artifact])["security_realized"])
    again = RUN.backfill(None, FIRST, LAST, SOURCE, tmp_path / "chunks", chunk="year")
    assert all(c.status == "complete" for c in again.chunks)


def test_a_backfill_refuses_what_compute_refuses(tmp_path: Path) -> None:
    with pytest.raises(UsageError, match="--state-dir is required"):
        RUN.backfill(golden_model(), FIRST, LAST, SOURCE, tmp_path)
    with pytest.raises(UsageError, match="keeps no state"):
        RUN.backfill(None, FIRST, LAST, SOURCE, tmp_path, state_dir=tmp_path / "s")
    with pytest.raises(UsageError, match="precedes"):
        RUN.backfill(None, LAST, FIRST, SOURCE, tmp_path)
    with pytest.raises(InputError, match="no run state"):
        RUN.backfill(
            golden_model(), date(2024, 2, 1), LAST, SOURCE, tmp_path / "out",
            state_dir=tmp_path / "state",
        )  # fmt: skip


def test_the_command_reports_every_chunk(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--format", "json", "backfill", "--realized", "--from", "2024-01-02"]
    args += ["--to", "2024-02-29", "--chunk", "month", "--fixture", str(READS_DIR)]
    args += ["--out", str(tmp_path / "out")]
    assert main(args) == ExitCode.OK
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert result["status"] == "ok" and result["command"] == "backfill"
    assert result["computed"] == 2 and result["complete_before"] == 0
    assert [c["date_to"] for c in result["chunks"]] == ["2024-01-31", "2024-02-29"]
    assert captured.err.count("norn backfill: ") == 2
    assert main(args) == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["complete_before"] == 2


def test_the_writer_keeps_a_sorted_table_as_it_is() -> None:
    """A run's tables arrive sorted by batch, and the writer makes no copy of them: a
    year chunk's copy was its largest allocation (A6-4)."""
    table = pa.table(
        {
            "security_id": pa.array([1, 1, 2], pa.int64()),
            "origin_date": pa.array([date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 2)]),
        }
    )
    assert WR.sort_by_key("security_state", table) is table
    shuffled = table.take([2, 0, 1])
    assert WR.sort_by_key("security_state", shuffled).equals(table)
