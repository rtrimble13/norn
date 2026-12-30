"""A run: walk-forward, models and the artifact (ADR 0006 decisions 8-12 and its A6-3
amendment; ADR 0009).

:func:`compute` makes one run of a model version over the sessions from ``start`` to
``end``, or, with no model, the model-independent realized set, and writes its artifact
(``norn.artifacts.writer``). It takes the shape the timing run measured
(``scripts/time_run.py``, A4-17):

1. **In the parent**: the calendar and the universe; the open error-level DQ flags,
   read once for every security and turned into ``input_dq`` (:func:`input_dq`); V̄'s
   cross section (it needs every size-bucket member, ``walkforward.long_run_anchors``).
2. **In worker processes, by batch of securities**: each batch read, walked from its
   securities' states and assembled into the artifact's tables
   (``norn.artifacts.assemble``). Nothing in a batch depends on another, so the tables
   are those one process gives, whatever the number of workers.
3. **In the parent**: the run id derived from everything that determines the output
   (:func:`derive_run_id`), the state staged and read back, the artifact written and
   then the state published (``norn.state``).

**The realized set** has the same three steps with less in each: what its batches share
is read in the parent, each batch is read, computed and assembled in a worker, which
hands back only its rows in the artifact's float32 and its counts, and the parent joins
them in security order (norn#110).

The memory each step freed is handed back to the system before the next
(:func:`release`, norn#61).

**The starting state.** A run whose first origin is its model's first origin
(``start_date``) starts cold. Any other starts from the state its model's run with the
session before left under ``state_dir``, and refuses (exit 3) without it: a run never
starts cold where its model has history. A first origin before the model's first is a
usage error.

The backfill in chunks is :func:`backfill` (A6-4): one :func:`compute` per chunk of a
year, a quarter or a month, each from the state the one before left, resuming where its
outputs end.
"""

from __future__ import annotations

import bisect
import ctypes
import ctypes.util
import gc
import json
import math
import pickle
import socket
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from multiprocessing import get_context
from multiprocessing.context import BaseContext
from pathlib import Path
from time import perf_counter
from typing import Any, Literal
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.compute as pc

from norn import library as L
from norn import realized as R
from norn import walkforward as W
from norn.artifacts import assemble as A
from norn.artifacts import writer as WR
from norn.artifacts.manifest import (
    Counts,
    Limitation,
    ModelRef,
    RunInfo,
    RunType,
    code_block,
    diagnostics_block,
    git_commit,
    provenance,
)
from norn.artifacts.registry import canonical_json
from norn.data import READ_BATCH_SIZE, DukSource, FixtureSource, Source, batches
from norn.errors import InputError, UsageError
from norn.model import (
    REALIZED_V1,
    UNIVERSE_V1,
    ModelVersion,
    UsCmaConfig,
    UsRetConfig,
    WalkForwardConfig,
)
from norn.state import FILE_NAME as STATE_FILE
from norn.state import (
    discard_state,
    load_state,
    publish_state,
    stage_encoded,
    state_path,
)
from norn.state import encode as encode_state
from norn.universe import TYPE_UNKNOWN

#: The namespace of run ids (uuid5): a fixed, arbitrary UUID. Never changed: it is
#: part of every run id.
RUN_NAMESPACE = uuid.UUID("8f1d2c64-5a7e-4b39-9e0b-3c6a1f2d7e58")
#: The run id the batches assemble their tables under, replaced once the run id is
#: derived (the run id depends on every read, so it is known only at the end).
PENDING_RUN_ID = "00000000-0000-0000-0000-000000000000"
#: Every dataset's last column (``norn.artifacts.datasets``).
RUN_ID_FIELD = pa.field("run_id", pa.string())
#: The diagnostics configuration until VM-A8 (norn#34) builds the diagnostics.
NO_DIAGNOSTICS: Mapping[str, Any] = {}
#: Error-level flags only make a row ``input_dq`` (fafnir ADR 0042 §1).
DQ_SEVERITY = "error"
#: A flag is open at origin t when it was detected before this time, New York, on the
#: day after t, and not resolved before it (live runs; fafnir ADR 0042 §1).
DQ_CUTOFF = time(9, 30)
_NEW_YORK = ZoneInfo("America/New_York")

LIMIT_DIAGNOSTICS = Limitation(
    "diagnostics_not_built",
    "No fit diagnostics are computed yet (VM-A8, norn#34): the diagnostics configuration "
    "is empty and no threshold was checked.",
)
LIMIT_DQ_QUEUE = Limitation(
    "dq_flags_today",
    "A backfilled run reads today's DQ queue with today's repaired bars: input_dq marks "
    "the flags open now on a bar in the fit window or at the origin, and flags from "
    "before the DQ framework existed cannot be reconstructed (fafnir ADR 0042 §1).",
)

SourceFactory = Callable[[], Source]


@dataclass(frozen=True)
class SourceSpec:
    """Where a run reads: a database through ``duk`` or a fixture directory. Picklable,
    so each worker process opens its own source."""

    dsn: str | None = None
    fixture: Path | None = None

    def __post_init__(self) -> None:
        if (self.dsn is None) == (self.fixture is None):
            raise UsageError("a run reads from a DSN or from a fixture directory, not both")

    def __call__(self) -> Source:
        if self.fixture is not None:
            return FixtureSource(self.fixture)
        assert self.dsn is not None
        return DukSource(self.dsn)


_LIBC: ctypes.CDLL | None = None


def pool_context() -> BaseContext:
    """The workers' context: forkserver, its server importing this module first. The CLI
    imports ``norn.run`` only when a command runs, so a server that preloaded only
    ``__main__`` (the default) would have each worker import NumPy, SciPy, arch and
    pyarrow itself: 104 MiB of private memory a worker, about 0.3 GB more over 4 workers
    than one shared copy, that a script importing ``norn.run`` at the top never shows
    (A6-4). Preloaded, they are the server's pages, shared."""
    context = get_context("forkserver")
    context.set_forkserver_preload(["__main__", "norn.run"])
    return context


def release() -> None:
    """Hand the memory a finished step freed back to the system (norn#61): the step's
    tables are gone, but Arrow's pool and the C heap keep the pages, and the next step's
    peak would sit on top of them."""
    global _LIBC
    gc.collect()
    pa.default_memory_pool().release_unused()
    if _LIBC is None:
        _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
    _LIBC.malloc_trim(0)


# ---------------------------------------------------------------------------------------
# The run id
# ---------------------------------------------------------------------------------------


def fingerprint(block: Mapping[str, Any]) -> dict[str, Any]:
    """A lineage block without the time it was read: what identifies the input."""
    return {k: v for k, v in block.items() if k != "read_at"}


def identity(block: Mapping[str, Any]) -> dict[str, Any]:
    """What a read says about the data it read: its lineage without the time it was
    read and the arguments it was called with."""
    return {k: v for k, v in block.items() if k not in ("read_at", "args")}


def unique_lineage(blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every read once, in the order first made: a read repeated with the same
    arguments over the same state (the calendar, the rates) is one input."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for block in blocks:
        key = canonical_json(fingerprint(block))
        if key not in seen:
            seen.add(key)
            out.append(dict(block))
    return out


def derive_run_id(
    *,
    model: ModelRef | None,
    run_type: RunType,
    origins: Sequence[date],
    code: Mapping[str, str],
    state: Mapping[str, Any] | None,
    diagnostics: Mapping[str, Any],
    inputs: Sequence[Mapping[str, Any]],
    purpose: str | None = None,
) -> str:
    """The run id: a uuid5 of everything that determines the output (ADR 0006 decision
    9). The model's hash, name and version; the run type and origins; the code block;
    the starting state; the diagnostics configuration's hash; every read's lineage but
    the time it was read and its arguments, once each, in order; a score run's purpose.
    Times and the host are not in it.

    A read's arguments (its dates and securities) follow from what the id holds: the
    model's configuration, the dates and the state of the data. What they add is how
    the run was cut into batches, which changes no output, so a run gives one id
    whatever its ``--batch-size`` and ``--workers`` (the A6-3 amendment)."""
    parts = {
        "model": None if model is None else model.block(),
        "run_type": run_type,
        "date_from": origins[0].isoformat(),
        "date_to": origins[-1].isoformat(),
        "code": dict(code),
        "state": None if state is None else dict(state),
        "diagnostics": diagnostics_block(diagnostics)["config_hash"],
        "inputs": sorted({canonical_json(identity(b)) for b in inputs}),
    }
    if purpose is not None:  # a score run's (A8-4); a compute run's id is as before
        parts["purpose"] = purpose
    return str(uuid.uuid5(RUN_NAMESPACE, canonical_json(parts)))


def with_run_id(table: pa.Table, run_id: str) -> pa.Table:
    """``table`` with its ``run_id`` column set to ``run_id``; a table without one (a
    batch's, A6-4) gains it as its last column, where every dataset has it."""
    i = table.schema.get_field_index("run_id")
    if i < 0:
        return table.append_column(RUN_ID_FIELD, pa.array([run_id] * table.num_rows, pa.string()))
    column = pa.array([run_id] * table.num_rows, table.schema.field(i).type)
    return table.set_column(i, table.schema.field(i), column)


# ---------------------------------------------------------------------------------------
# input_dq
# ---------------------------------------------------------------------------------------


def dq_cutoff(origin: date) -> datetime:
    """The instant a flag must be detected before to be open at ``origin``: 09:30 New
    York time on the next calendar day, after the night's load and before any session
    that could follow."""
    return datetime.combine(origin + timedelta(days=1), DQ_CUTOFF, _NEW_YORK).astimezone(UTC)


@dataclass(frozen=True)
class InputDq:
    """The (origin, security) pairs flagged ``input_dq`` and the flag ids behind them."""

    pairs: pa.Table  # origin, security_id
    flag_ids: dict[int, list[int]]

    def for_batch(self, ids: Sequence[int]) -> pa.Table:
        mask = pc.is_in(self.pairs["security_id"], value_set=pa.array(list(ids), pa.int64()))
        return self.pairs.filter(mask)


def input_dq(
    flags: pa.Table,
    sessions: Sequence[date],
    origins: Sequence[date],
    window: int,
    live: bool,
) -> InputDq:
    """The origins each open error-level DQ flag marks (ADR 0006 decision 2, fafnir ADR
    0042 §1): every origin whose trailing ``window`` sessions, the origin included,
    hold the flagged bar, and at which the flag is open. A live run reads "open" from
    ``detected_at`` and ``resolved_at`` at :func:`dq_cutoff`; a backfilled run sees
    today's queue with today's repaired bars, so a flag is open when it is not resolved
    (:data:`LIMIT_DQ_QUEUE`). ``sessions`` must reach ``window`` sessions before the
    first origin."""
    pairs: set[tuple[date, int]] = set()
    ids: dict[int, set[int]] = {}
    position = {d: i for i, d in enumerate(sessions)}
    for flag in flags.to_pylist():
        if flag["severity"] != DQ_SEVERITY:
            continue
        j = position.get(flag["trade_date"])
        if j is None:
            continue  # not a session within reach of any origin's window
        last = sessions[min(j + window - 1, len(sessions) - 1)]
        lo = bisect.bisect_left(origins, flag["trade_date"])
        hi = bisect.bisect_right(origins, last)
        for origin in origins[lo:hi]:
            if live:
                cut = dq_cutoff(origin)
                resolved = flag["resolved_at"]
                open_ = flag["detected_at"] < cut and (resolved is None or resolved >= cut)
            else:
                open_ = flag["resolved_at"] is None
            if open_:
                sid = int(flag["security_id"])
                pairs.add((origin, sid))
                ids.setdefault(sid, set()).add(int(flag["flag_id"]))
    ordered = sorted(pairs)
    table = pa.table(
        {
            "origin": pa.array([p[0] for p in ordered], pa.date32()),
            "security_id": pa.array([p[1] for p in ordered], pa.int64()),
        }
    )
    return InputDq(table, {s: sorted(v) for s, v in sorted(ids.items())})


# ---------------------------------------------------------------------------------------
# A batch, in a worker
# ---------------------------------------------------------------------------------------


def _pack(state: W.WalkForwardState) -> bytes:
    """A state as it crosses between processes and waits in the parent: pickled. As
    objects, a state of 5,300 securities is about 250 MiB and its pickle 24 MiB; held
    whole through a walk, the state a chunk starts from and the one it gathers would put
    a year chunk near the cap (A6-4)."""
    return pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)


def _unpack(blob: bytes) -> W.WalkForwardState:
    state = pickle.loads(blob)  # noqa: S301 - the run's own state, from its own processes
    assert isinstance(state, W.WalkForwardState)
    return state


@dataclass(frozen=True)
class _Job:
    source: SourceFactory
    start: date
    end: date
    ids: tuple[int, ...]
    config: WalkForwardConfig
    state: bytes | None  # the batch's WalkForwardState, packed (_pack)
    anchors: dict[int, dict[date, Any]]
    series: tuple[A.SeriesMethod, ...]
    input_dq: pa.Table


@dataclass(frozen=True)
class _Done:
    tables: dict[str, pa.Table]  # without run_id (with_run_id adds it)
    state: bytes  # the batch's WalkForwardState, packed (_pack)
    lineage: tuple[dict[str, Any], ...]
    absent: dict[str, int]
    type_unknown: int
    limitations: list[dict[str, str]]


def _walk_batch(job: _Job) -> _Done:
    source = job.source()
    given = None if job.state is None else _unpack(job.state)
    inputs = W.read_inputs(source, job.start, job.end, job.ids, job.config, given)
    series = [replace(s, anchors=job.anchors.get(s.security_id, {})) for s in inputs.series]
    result = W.walk_forward(inputs.calendar, series, job.start, job.end, job.config, given)
    tables: dict[str, pa.Table] = {
        "security_state": A.security_state(result, job.series, job.input_dq, PENDING_RUN_ID)
    }
    monthend = A.security_monthend(result, job.series, job.input_dq, PENDING_RUN_ID)
    param = A.security_param(result, job.series, PENDING_RUN_ID)
    for name, table in (("security_monthend", monthend), ("security_param", param)):
        if table is not None:
            tables[name] = table
    # Sorted here, by batch: the batches are consecutive ranges of security ids and every
    # key starts with the id, so their tables joined in order are sorted, and the writer
    # makes no sorted copy of the whole run (A6-4). The placeholder run_id is dropped:
    # on a year chunk it is 76 MiB of one string, held until the parent replaces it.
    tables = {name: WR.sort_by_key(name, t).drop_columns(["run_id"]) for name, t in tables.items()}
    absent: dict[str, int] = {}
    for (_, reason), n in result.absent_counts().items():
        absent[reason] = absent.get(reason, 0) + n
    coverage = inputs.coverage
    return _Done(
        tables=tables,
        state=_pack(result.state),
        lineage=inputs.lineage,
        absent=absent,
        type_unknown=0 if coverage is None else coverage.totals().get(TYPE_UNKNOWN, 0),
        limitations=[] if coverage is None else list(coverage.limitations),
    )


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RunResult:
    """What a run did: its id, artifact and manifest, and the state it left."""

    run_id: str
    artifact: Path
    manifest: dict[str, Any]
    state: Path | None = None
    state_sha256: str | None = None
    origins: tuple[date, ...] = ()
    starting_state: Mapping[str, Any] | None = None
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def summary(self) -> dict[str, Any]:
        """The command's JSON fields (ADR 0009)."""
        m = self.manifest
        return {
            "run_id": self.run_id,
            "run_type": m["run_type"],
            "provenance": m["provenance"],
            "model": None
            if m["model"] is None
            else f"{m['model']['name']}@{m['model']['version']}",
            "config_hash": None if m["model"] is None else m["model"]["config_hash"],
            "date_from": m["origins"]["date_from"],
            "date_to": m["origins"]["date_to"],
            "origins": len(m["origins"]["dates"]),
            "artifact": str(self.artifact),
            "manifest_sha256": WR.sha256_file(self.artifact / "manifest.json"),
            "files": len(m["outputs"]),
            "counts": m["counts"],
            "starting_state": None if self.starting_state is None else dict(self.starting_state),
            "state": None if self.state is None else str(self.state),
            "state_sha256": self.state_sha256,
            "limitations": [x["code"] for x in m["limitations"]],
        }


def _sessions(source: Source, start: date, end: date, back: int) -> tuple[list[date], Any]:
    """The XNYS sessions from ``back`` sessions (or more) before ``start`` to ``end``."""
    days = int(back * 7 / 5 * 1.1) + 31
    read = source.calendar(start - timedelta(days=days), end)
    sessions = sorted(
        d
        for d, is_open in zip(
            read.table["date"].to_pylist(), read.table["is_open"].to_pylist(), strict=True
        )
        if is_open
    )
    return sessions, read.lineage


def _limitations(*groups: Sequence[Mapping[str, str] | Limitation]) -> tuple[Limitation, ...]:
    out: dict[str, Limitation] = {}
    for group in groups:
        for x in group:
            lim = x if isinstance(x, Limitation) else Limitation(x["code"], x["text"])
            out.setdefault(lim.code, lim)
    return tuple(out.values())


def _check_args(run_type: RunType, allow_dirty: bool, workers: int, batch_size: int) -> None:
    provenance(run_type)
    if allow_dirty and run_type != "research":
        raise UsageError(
            "--allow-dirty is for a research run only: a daily or backfill run names the "
            "commit it ran, and a dirty checkout's commit does not describe its code",
            run_type=run_type,
        )
    if workers < 0 or batch_size < 1:
        raise UsageError("--workers is 0 or more and --batch-size 1 or more")


def compute(
    model: ModelVersion | None,
    start: date,
    end: date,
    source: SourceFactory,
    out: Path,
    run_type: RunType,
    *,
    state_dir: Path | None = None,
    allow_dirty: bool = False,
    workers: int = 0,
    batch_size: int = READ_BATCH_SIZE,
    state_out: Path | None = None,
    artifacts: Sequence[Path] = (),
    input_models: Mapping[str, ModelVersion] | None = None,
    provenance_of: Mapping[str, str] | None = None,
    on_progress: Callable[[Progress], None] | None = None,
) -> RunResult:
    """One run over the sessions from ``start`` to ``end``: ``model``'s, or with
    ``model`` None the realized set. ``workers`` 0 computes the batches in this process.
    ``on_progress`` is told how far the realized set has got (:class:`Progress`).
    A model run reads its starting state from ``state_dir`` and leaves its state there,
    or in ``state_out`` (a reproduction's scratch, A6-5). ``artifacts`` are the runs a
    return model reads (:mod:`norn.ret_run`), with the model versions they name that are
    read from files and fafnir's decision of their provenance; no other model takes
    them. See the module for the steps and refusals."""
    _check_args(run_type, allow_dirty, workers, batch_size)
    if end < start:
        raise UsageError(f"--to {end} precedes --from {start}")
    git_sha = git_commit(allow_dirty)
    started = datetime.now(UTC)
    returns = model is not None and isinstance(model.config, UsRetConfig)
    if not returns and (artifacts or input_models or provenance_of):
        raise UsageError(
            "--artifact names the runs a return model reads (us_ret_v1); "
            f"{'the realized set' if model is None else model.spec} reads none"
        )
    if model is None:
        if state_dir is not None or state_out is not None:
            raise UsageError("the realized set keeps no state: --state-dir is for a model run")
        return _realized_set(
            start, end, source, out, run_type, git_sha, started, workers, batch_size, on_progress
        )
    if isinstance(model.config, UsCmaConfig):
        if state_dir is not None or state_out is not None:
            raise UsageError(
                f"{model.spec} keeps no state: every run reads its history from "
                "history_start, and --state-dir is for a volatility model's run",
                model=model.spec,
            )
        from norn import cma_run

        return cma_run.compute(model, start, end, source, out, run_type, git_sha, started)
    if returns:
        if state_dir is not None or state_out is not None:
            raise UsageError(
                f"{model.spec} keeps no state: every run reads its windows whole, and "
                "--state-dir is for a volatility model's run",
                model=model.spec,
            )
        from norn import ret_run

        return ret_run.compute(
            model,
            start,
            end,
            source,
            out,
            run_type,
            git_sha,
            started,
            artifacts=artifacts,
            input_models=input_models,
            provenance_of=provenance_of,
            batch_size=batch_size,
        )
    if state_dir is None:
        raise UsageError("a model run reads and leaves its state: --state-dir is required")
    return _model_run(
        model,
        start,
        end,
        source,
        out,
        run_type,
        state_dir,
        state_dir if state_out is None else state_out,
        git_sha,
        started,
        workers,
        batch_size,
    )


def _model_run(
    model: ModelVersion,
    start: date,
    end: date,
    factory: SourceFactory,
    out: Path,
    run_type: RunType,
    state_dir: Path,
    state_out: Path,
    git_sha: str,
    started: datetime,
    workers: int,
    batch_size: int,
) -> RunResult:
    ref = ModelRef(model.name, model.version, model.model_family, model.checked())
    config = model.config
    assert isinstance(config, WalkForwardConfig)  # compute sends a CMA model elsewhere
    window = config.garch.fit_window_max
    source = factory()
    sessions, calendar_lineage = _sessions(source, start, end, window)
    origins = [d for d in sessions if start <= d <= end]
    if not origins:
        raise InputError(f"no XNYS session from {start} to {end}")
    later = [d for d in sessions if d >= model.start_date]
    first = later[0] if later else model.start_date
    if origins[0] < first:
        raise UsageError(
            f"{model.spec}'s first origin is {first}: a run of it starts there or after",
            model=model.spec,
        )
    loaded = None
    if origins[0] != first:
        before = sessions[bisect.bisect_left(sessions, origins[0]) - 1]
        loaded = load_state(state_dir, model, before)
    state_block = None if loaded is None else loaded.input_block()

    universe = source.universe(start, end)
    ids = sorted({int(s) for s in universe.table["security_id"].to_pylist()})
    if not ids:
        raise InputError(f"no security trades from {start} to {end}")
    reads: list[dict[str, Any]] = [calendar_lineage, universe.lineage]
    # The starting state, packed by batch and freed as objects before anything else is
    # read: a whole state as objects held through the walk is 250 MiB (A6-4).
    given: list[bytes | None] = []
    for batch in batches(ids, batch_size):
        if loaded is None:
            given.append(None)
            continue
        mine = set(batch)
        part = {s: v for s, v in loaded.state.series.items() if s in mine}
        given.append(_pack(W.WalkForwardState(loaded.state.as_of, part)))
    del loaded
    release()

    live = provenance(run_type) == "live"
    dq_from = sessions[max(0, bisect.bisect_left(sessions, origins[0]) - window + 1)]
    flags = source.dq_flags(dq_from, end)
    dq = input_dq(flags.table, sessions, origins, window, live)
    dq_block = dict(flags.lineage)
    dq_block["flag_ids"] = {str(s): v for s, v in dq.flag_ids.items()}
    reads.append(dq_block)
    del flags
    release()

    anchors = W.long_run_anchors(source, start, end, ids, config, batch_size, reads)
    release()

    series = tuple(
        A.SeriesMethod(s.code, _method(L.definition_of(model, s.code).method)) for s in model.series
    )
    jobs = []
    for batch, packed in zip(batches(ids, batch_size), given, strict=True):
        jobs.append(
            _Job(
                factory,
                start,
                end,
                tuple(batch),
                config,
                packed,
                {s: anchors[s] for s in batch if s in anchors},
                series,
                dq.for_batch(batch),
            )
        )
    del anchors, given
    if workers == 0:
        done = []
        for job in jobs:
            done.append(_walk_batch(job))
            release()
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=pool_context()) as pool:
            done = list(pool.map(_walk_batch, jobs))
    del jobs
    release()

    tables: dict[str, pa.Table] = {}
    for name in ("security_state", "security_monthend", "security_param"):
        parts = [d.tables[name] for d in done if name in d.tables]
        if parts:
            tables[name] = pa.concat_tables(parts)
    packed_states = [d.state for d in done]
    refused: dict[str, int] = {}
    for d in done:
        for reason, n in d.absent.items():
            refused[reason] = refused.get(reason, 0) + n
        reads += d.lineage
    type_unknown = sum(d.type_unknown for d in done)
    if type_unknown:
        refused[TYPE_UNKNOWN] = refused.get(TYPE_UNKNOWN, 0) + type_unknown
    limitations = _limitations(
        *(d.limitations for d in done),
        [LIMIT_DIAGNOSTICS],
        [] if live else [LIMIT_DQ_QUEUE],
    )
    del done
    inputs = unique_lineage(reads)
    code = code_block(git_sha)
    run_id = derive_run_id(
        model=ref,
        run_type=run_type,
        origins=origins,
        code=code,
        state=state_block,
        diagnostics=NO_DIAGNOSTICS,
        inputs=inputs,
    )
    # Staged before the artifact is written (ADR 0006 decision 12), from the state
    # encoded and freed as objects first: the check reads the file back, and the state
    # and its reading would otherwise be held at once beside the tables (A6-4).
    data = _encoded_state(origins[-1], packed_states, model, run_id)
    del packed_states
    release()
    staged = stage_encoded(state_out, model, origins[-1], data, run_id)
    del data
    release()
    tables = {name: with_run_id(t, run_id) for name, t in tables.items()}
    counts = _counts(tables, origins, refused)
    made = _made_before(out, run_id)
    if made is not None:
        where = publish_state(staged)
        return RunResult(
            run_id, made, _read_manifest(made), where, staged.sha256, tuple(origins), state_block
        )
    try:
        artifact = WR.write_artifact(
            out,
            RunInfo(
                run_id=run_id,
                run_type=run_type,
                model=ref,
                origins=tuple(origins),
                code=code,
                diagnostics=NO_DIAGNOSTICS,
                started_at=started,
                finished_at=max(started, datetime.now(UTC)),
                host=socket.gethostname(),
                inputs=[*([state_block] if state_block else []), *inputs],
                flag_bits=A.FLAG_BITS,
                limitations=limitations,
            ),
            tables,
            counts,
        )
    except BaseException:
        discard_state(staged)
        raise
    where = publish_state(staged)
    return RunResult(
        run_id,
        artifact.path,
        artifact.manifest,
        where,
        staged.sha256,
        tuple(origins),
        state_block,
    )


def _encoded_state(as_of: date, packed: Sequence[bytes], model: ModelVersion, run_id: str) -> bytes:
    """The state file's bytes for the batches' packed states; the objects are freed on
    return."""
    series: dict[int, W.SeriesState] = {}
    for blob in packed:
        series.update(_unpack(blob).series)
    return encode_state(W.WalkForwardState(as_of, dict(sorted(series.items()))), model, run_id)


@dataclass(frozen=True)
class Progress:
    """How far a realized set has got: securities computed, of how many, and the time."""

    date_from: date
    date_to: date
    done: int
    securities: int
    seconds: float


#: How many times a realized set reports its progress, about.
PROGRESS_LINES = 20


@dataclass(frozen=True)
class _RealizedJob:
    source: SourceFactory
    reads: R.RealizedReads
    codes: dict[str, str]


@dataclass(frozen=True)
class _RealizedDone:
    table: pa.Table  # security_realized without run_id, in key order
    lineage: list[dict[str, Any]]
    refused: dict[str, int]
    type_unknown: int
    limitations: list[dict[str, str]]


def _realized_batch(job: _RealizedJob) -> _RealizedDone:
    """One batch of the realized set, in a worker: its rows as the artifact holds them,
    in float32 and in key order, and its refusals counted. The estimates in float64, the
    refusals and the window counts are never sent to the parent (norn#110)."""
    est = R.realized_batch(job.source(), job.reads, REALIZED_V1, UNIVERSE_V1)
    table = A.security_realized(est, job.codes, PENDING_RUN_ID)
    # As for a model's batches (_walk_batch): consecutive ranges of ids, each sorted.
    table = WR.sort_by_key("security_realized", table).drop_columns(["run_id"])
    return _RealizedDone(
        table=table,
        lineage=est.lineage,
        refused=dict(est.refusal_counts()),
        type_unknown=est.coverage.totals().get(TYPE_UNKNOWN, 0),
        limitations=list(est.limitations),
    )


def _each(jobs: Sequence[_RealizedJob], workers: int) -> Iterator[_RealizedDone]:
    """Each batch's result in the jobs' order, as it is ready: in this process with no
    workers, else in a pool of them."""
    if workers == 0:
        for job in jobs:
            yield _realized_batch(job)
            release()
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=pool_context()) as pool:
        yield from pool.map(_realized_batch, jobs)


def _realized_set(
    start: date,
    end: date,
    factory: SourceFactory,
    out: Path,
    run_type: RunType,
    git_sha: str,
    started: datetime,
    workers: int,
    batch_size: int,
    on_progress: Callable[[Progress], None] | None,
) -> RunResult:
    """The model-independent realized set: every realized estimate on every origin
    (``security_realized``), named by its series code (A6-6). Its batches are read and
    computed in ``workers`` processes, as a model's are, and joined in security order."""
    reads = R.plan_realized(factory(), start, end, REALIZED_V1, UNIVERSE_V1)
    origins = [d for d in reads.sessions if d >= start]
    codes = {name: L.realized_code(name) for name in R.estimates(REALIZED_V1)}
    jobs = [_RealizedJob(factory, reads.only(b), codes) for b in batches(reads.ids, batch_size)]
    lineage = list(reads.lineage)
    parts: list[pa.Table] = []
    refused: dict[str, int] = {}
    unknown = 0
    found: list[dict[str, str]] = []
    computed, every = 0, max(1, math.ceil(len(jobs) / PROGRESS_LINES))
    clock = perf_counter()
    for k, (job, done) in enumerate(zip(jobs, _each(jobs, workers), strict=True), start=1):
        parts.append(done.table)
        lineage += done.lineage
        for reason, n in done.refused.items():
            refused[reason] = refused.get(reason, 0) + n
        unknown += done.type_unknown
        found += done.limitations
        computed += len(job.reads.ids)
        if on_progress is not None and len(jobs) > 1 and (k % every == 0 or k == len(jobs)):
            seconds = perf_counter() - clock
            on_progress(Progress(start, end, computed, len(reads.ids), seconds))
    del jobs
    table = pa.concat_tables(parts)
    del parts
    if table.num_rows == 0:
        raise InputError(f"realized: no security is covered from {start} to {end}")
    if unknown:
        refused[TYPE_UNKNOWN] = refused.get(TYPE_UNKNOWN, 0) + unknown
    limitations = _limitations(found, [LIMIT_DIAGNOSTICS])
    inputs = unique_lineage(lineage)
    release()
    code = code_block(git_sha)
    run_id = derive_run_id(
        model=None,
        run_type=run_type,
        origins=origins,
        code=code,
        state=None,
        diagnostics=NO_DIAGNOSTICS,
        inputs=inputs,
    )
    tables = {"security_realized": with_run_id(table, run_id)}
    made = _made_before(out, run_id)
    if made is not None:
        return RunResult(run_id, made, _read_manifest(made), origins=tuple(origins))
    artifact = WR.write_artifact(
        out,
        RunInfo(
            run_id=run_id,
            run_type=run_type,
            model=None,
            origins=tuple(origins),
            code=code,
            diagnostics=NO_DIAGNOSTICS,
            started_at=started,
            finished_at=max(started, datetime.now(UTC)),
            host=socket.gethostname(),
            inputs=inputs,
            flag_bits=A.FLAG_BITS,
            limitations=limitations,
        ),
        tables,
        _counts(tables, origins, refused),
    )
    return RunResult(run_id, artifact.path, artifact.manifest, origins=tuple(origins))


def _made_before(out: Path, run_id: str) -> Path | None:
    """The artifact of this very run, if a run made it before. The run id names every
    input and the code, so the run made again has nothing to add: the artifact is never
    written twice (invariant 8), and a run that published its artifact but stopped
    before its state leaves the state now."""
    final = out / run_id
    return final if (final / "manifest.json").is_file() else None


def _read_manifest(artifact: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    return data


def _method(method: str) -> W.Model:
    """The walk-forward method that computes a library series' ``method``."""
    return W.Model.HAR if method == "har_rv" else W.Model(method)


def _counts(
    tables: Mapping[str, pa.Table], origins: Sequence[date], refused: dict[str, int]
) -> Counts:
    rows = WR.derive_counts(tables, origins)
    return Counts(
        universe=rows["universe"],
        refused=dict(sorted(refused.items())),
        fallback=rows["fallback"],
        pending=rows["pending"],
        nonconverged=rows["nonconverged"],
        input_dq_rows=rows["input_dq_rows"],
        fits=rows["fits"],
    )


# ---------------------------------------------------------------------------------------
# The backfill (A6-4)
# ---------------------------------------------------------------------------------------

#: The chunk sizes: a calendar year (fafnir ADR 0043 §6), a quarter or a month. Each
#: ends on the last session of its period, a month-end, so a chunked backfill refits on
#: the sessions one run would (ADR 0005 decision 9).
CHUNKS = ("year", "quarter", "month")
Chunk = Literal["year", "quarter", "month"]


def _period(day: date, chunk: Chunk) -> tuple[int, int]:
    if chunk == "year":
        return (day.year, 0)
    if chunk == "quarter":
        return (day.year, (day.month - 1) // 3)
    return (day.year, day.month)


def chunk_bounds(sessions: Sequence[date], chunk: Chunk) -> list[tuple[date, date]]:
    """``sessions`` cut into chunks: the first and last session of each period of
    ``chunk`` they touch, in order. Every chunk but the last ends on a period's last
    session; the last ends where ``sessions`` do."""
    if chunk not in CHUNKS:
        raise UsageError(f"--chunk is one of {', '.join(CHUNKS)}: {chunk!r}")
    out: list[tuple[date, date]] = []
    for day in sorted(sessions):
        if out and _period(out[-1][0], chunk) == _period(day, chunk):
            out[-1] = (out[-1][0], day)
        else:
            out.append((day, day))
    return out


@dataclass(frozen=True)
class ChunkResult:
    """One chunk of a backfill: computed now, or found complete."""

    date_from: date
    date_to: date
    status: Literal["computed", "complete"]
    run_id: str | None
    artifact: Path | None
    origins: int

    def summary(self) -> dict[str, Any]:
        return {
            "date_from": self.date_from.isoformat(),
            "date_to": self.date_to.isoformat(),
            "status": self.status,
            "run_id": self.run_id,
            "artifact": None if self.artifact is None else str(self.artifact),
            "origins": self.origins,
        }


@dataclass(frozen=True)
class BackfillResult:
    """What a backfill did: every chunk, in order, and where it resumed."""

    model: str | None
    date_from: date
    date_to: date
    chunk: Chunk
    chunks: tuple[ChunkResult, ...]
    resumed_after: date | None

    def summary(self) -> dict[str, Any]:
        """The command's JSON fields (ADR 0009)."""
        return {
            "model": self.model,
            "date_from": self.date_from.isoformat(),
            "date_to": self.date_to.isoformat(),
            "chunk": self.chunk,
            "resumed_after": None if self.resumed_after is None else self.resumed_after.isoformat(),
            "computed": sum(c.status == "computed" for c in self.chunks),
            "complete_before": sum(c.status == "complete" for c in self.chunks),
            "origins": sum(c.origins for c in self.chunks),
            "chunks": [c.summary() for c in self.chunks],
        }


def _manifests(out: Path) -> list[tuple[Path, dict[str, Any]]]:
    if not out.is_dir():
        return []
    return [(p.parent, _read_manifest(p.parent)) for p in sorted(out.glob("*/manifest.json"))]


def _model_done(
    model: ModelVersion, sessions: Sequence[date], out: Path, state_dir: Path
) -> tuple[date, list[ChunkResult]] | None:
    """The last of ``sessions`` a state exists for, and the artifacts that left the
    states in ``sessions`` up to it; None if there is none.

    A run starts only from the state of the session before it, so a state at a session
    proves every origin up to it was computed. The state must name a run whose artifact
    is under ``out``; otherwise this backfill cannot account for those origins and
    refuses (exit 3) rather than skip them."""
    found = [d for d in sessions if (state_path(state_dir, model, d) / STATE_FILE).is_file()]
    if not found:
        return None
    done: list[ChunkResult] = []
    for day in found:
        loaded = load_state(state_dir, model, day)
        artifact = out / loaded.run_id
        if not (artifact / "manifest.json").is_file():
            raise InputError(
                f"{model.spec} has a state as of {day}, left by run {loaded.run_id}, whose "
                f"artifact is not under {out}: those origins were computed into another "
                "directory, or the artifact was removed. Backfill into the directory that "
                "holds it, or start after it.",
                session=day.isoformat(),
                run_id=loaded.run_id,
            )
        m = _read_manifest(artifact)
        lo = date.fromisoformat(m["origins"]["date_from"])
        done.append(
            ChunkResult(lo, day, "complete", loaded.run_id, artifact, len(m["origins"]["dates"]))
        )
    return found[-1], done


def _realized_done(sessions: Sequence[date], out: Path) -> tuple[set[date], list[ChunkResult]]:
    """The origins of ``sessions`` an artifact of the realized set under ``out`` already
    holds, and those artifacts. The realized set keeps no state: each chunk stands alone,
    and a session another backfill computed is not computed again."""
    wanted = set(sessions)
    covered: set[date] = set()
    done: list[ChunkResult] = []
    for artifact, m in _manifests(out):
        if m["model"] is not None or m["provenance"] != "backfilled":
            continue
        days = {date.fromisoformat(d) for d in m["origins"]["dates"]} & wanted
        if days:
            covered |= days
            done.append(
                ChunkResult(min(days), max(days), "complete", m["run_id"], artifact, len(days))
            )
    return covered, sorted(done, key=lambda c: c.date_from)


def backfill(
    model: ModelVersion | None,
    start: date,
    end: date,
    source: SourceFactory,
    out: Path,
    *,
    chunk: Chunk = "year",
    state_dir: Path | None = None,
    workers: int = 0,
    batch_size: int = READ_BATCH_SIZE,
    on_chunk: Callable[[ChunkResult], None] | None = None,
    on_progress: Callable[[Progress], None] | None = None,
) -> BackfillResult:
    """The sessions from ``start`` to ``end`` computed in chunks of ``chunk``, each a
    ``backfill`` run of :func:`compute` from the state the one before left (ADR 0005
    decisions 8-10; ADR 0009 decision 4).

    It resumes where its outputs end: a model's backfill after the last session in the
    range with a state (:func:`_model_done`), the realized set at the sessions no
    backfilled artifact under ``out`` holds. Nothing computed is computed again, so an
    interrupted backfill, run again with the same arguments, finishes what it started,
    whatever chunk size either used. ``on_chunk`` is told of each chunk as it ends, and
    ``on_progress`` how far a chunk of the realized set has got."""
    _check_args("backfill", False, workers, batch_size)
    if end < start:
        raise UsageError(f"--to {end} precedes --from {start}")
    if model is not None and not isinstance(model.config, WalkForwardConfig):
        each = "one norn compute over the range"
        if isinstance(model.config, UsRetConfig):
            each = "norn compute, a calendar year at a time over the runs it reads"
        raise UsageError(
            f"{model.spec} keeps no state, so its backfill is {each} "
            "(--run-type backfill): norn backfill chunks a volatility model's walk",
            model=model.spec,
        )
    if model is None and state_dir is not None:
        raise UsageError("the realized set keeps no state: --state-dir is for a model run")
    if model is not None and state_dir is None:
        raise UsageError("a model run reads and leaves its state: --state-dir is required")
    git_commit(False)  # a dirty checkout refuses before any chunk is computed
    sessions, _ = _sessions(source(), start, end, 0)
    sessions = [d for d in sessions if start <= d <= end]
    if not sessions:
        raise InputError(f"no XNYS session from {start} to {end}")
    done: list[ChunkResult] = []
    resumed_after: date | None = None
    if model is not None:
        assert state_dir is not None
        found = _model_done(model, sessions, out, state_dir)
        todo = sessions
        if found is not None:
            resumed_after, done = found
            todo = [d for d in sessions if d > resumed_after]
    else:
        covered, done = _realized_done(sessions, out)
        todo = [d for d in sessions if d not in covered]
        resumed_after = max(covered) if covered else None
    for c in done:
        if on_chunk is not None:
            on_chunk(c)
    results = list(done)
    # A gap in the realized set's coverage is computed run by run of consecutive
    # sessions, so no chunk spans an origin that is already held.
    for first, last in _runs(sessions, todo):
        for lo, hi in chunk_bounds([d for d in todo if first <= d <= last], chunk):
            got = compute(
                model,
                lo,
                hi,
                source,
                out,
                "backfill",
                state_dir=state_dir,
                workers=workers,
                batch_size=batch_size,
                on_progress=on_progress,
            )
            c = ChunkResult(lo, hi, "computed", got.run_id, got.artifact, len(got.origins))
            results.append(c)
            if on_chunk is not None:
                on_chunk(c)
            release()
    return BackfillResult(
        None if model is None else model.spec,
        start,
        end,
        chunk,
        tuple(sorted(results, key=lambda c: c.date_from)),
        resumed_after,
    )


def _runs(sessions: Sequence[date], todo: Sequence[date]) -> list[tuple[date, date]]:
    """``todo``'s runs of sessions consecutive in ``sessions``, first and last."""
    index = {d: i for i, d in enumerate(sessions)}
    out: list[tuple[date, date]] = []
    for day in todo:
        if out and index[day] == index[out[-1][1]] + 1:
            out[-1] = (out[-1][0], day)
        else:
            out.append((day, day))
    return out
