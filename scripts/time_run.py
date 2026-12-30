#!/usr/bin/env python3
"""Time the estimation core against the performance budgets (A4-14, norn#18).

One synthetic universe of 5,300 securities (5,000 common stocks, 300 ETFs) at
production windows: every series has GARCH(1,1)-t returns from 2012-01-03 (2,519
sessions of history before 2022), so every month-end refit of 2023 and 2024 fits the
full 2,520-session window. Every number is drawn from ``SEED`` with NumPy's PCG64, per
security, so a security's data does not depend on which batch reads it.

Three runs are measured, each with every Phase A volatility model (EWMA, GARCH-t,
GJR-skew-t, HAR, with V̄ across the size buckets) and the per-run paths beside them
(coverage, the realized estimators, the aggregates):

- **a backfill chunk**: the origins of 2023, a cold start (no state);
- **an ordinary night**: 2024-01-02 from the chunk's state as of 2023-12-29;
- **a month-end refit night**: 2024-01-31 from the state as of 2024-01-30 (the sessions
  between are walked first and not timed).

The walk-forward runs in ``--workers`` processes over batches of ``--batch-size``
securities, as ``norn.walkforward.run`` does in one: V̄'s cross section first, in the
parent (it needs every bucket member), then each batch read and walked in a worker,
which writes its tables to Parquet and hands back only its state and counts (the
streaming writes of the budgets); after each step the parent hands the memory it freed
back to the system (``release``). VM-A6's runner takes the same shape. Each phase runs
in a fresh process, as each night and chunk does on the host. Memory is the proportional
set size of the phase's processes, summed and sampled every 0.2 s (and per step), with
each process's own peak resident set; the synthetic source stands in for ``duk`` inside
the process, building Arrow arrays as ``duk`` returns them, so its reads are counted.

    python scripts/time_run.py --out DIR                 # the full measurement
    python scripts/time_run.py --securities 200 --out DIR   # a quick look
    python scripts/time_run.py --compute --realized --phases chunk --securities 10400 \
        --out DIR                                        # the realized set (norn#110)

Synthetic data only. The figures go to ``docs/performance-budgets.md`` with the
machine they were measured on.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import resource
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import norn  # noqa: F401  (first: it fixes NumPy's and Arrow's code paths)

# isort: split
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

import nyse_sessions  # noqa: E402  (the calendar the fixtures use)
from norn import aggregates as AG  # noqa: E402
from norn import realized as R  # noqa: E402
from norn import run as RUN  # noqa: E402
from norn import universe as U  # noqa: E402
from norn import walkforward as W  # noqa: E402
from norn.data import (  # noqa: E402
    CALENDAR_EXCHANGE,
    CONTRACT,
    MARKET_CAP_COLUMNS,
    READ_BATCH_SIZE,
    Read,
)
from norn.model import (  # noqa: E402
    US_VOL_V1_1,
    WALK_FORWARD_V1,
    AggregatesConfig,
    ModelVersion,
    WalkForwardConfig,
)

SEED = 20261209
DATA_START = date(2012, 1, 3)
DATA_END = date(2024, 12, 31)
CALENDAR_START = date(2011, 1, 3)
CALENDAR_END = date(2025, 12, 31)
FIRST_ID = 100_000

CHUNK = (date(2023, 1, 3), date(2023, 12, 29))
NIGHT = date(2024, 1, 2)
BETWEEN = (date(2024, 1, 3), date(2024, 1, 30))
MONTH_END = date(2024, 1, 31)


# ---------------------------------------------------------------------------------------
# The synthetic source
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Security:
    sid: int
    etf: bool
    first: int  # index of its first bar in SESSIONS


SESSIONS: tuple[date, ...] = tuple(nyse_sessions.sessions(DATA_START, DATA_END))
_DAYS = np.array(SESSIONS, dtype="datetime64[D]")


def universe_spec(n: int) -> list[Security]:
    """``n`` securities: the last 300 (or a seventeenth, if fewer) ETFs; one in twenty
    listed late, at least 300 sessions before the data end."""
    rng = np.random.default_rng([SEED, 0])
    n_etf = 300 if n >= 5_300 else max(1, n // 17)
    out = []
    for k in range(n):
        late = rng.random() < 0.05
        first = int(rng.integers(1, len(SESSIONS) - 300)) if late else 0
        out.append(Security(FIRST_ID + k, k >= n - n_etf, first))
    return out


@dataclass
class _Paths:
    """One batch's generated series over SESSIONS (internal)."""

    log_ret: np.ndarray  # n × T, NaN before the first bar and on it
    close: np.ndarray
    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    shares: np.ndarray  # n


def _paths(secs: Sequence[Security]) -> _Paths:
    n, t = len(secs), len(SESSIONS)
    z = np.empty((n, t))
    noise = np.empty((n, 3, t))
    omega = np.empty(n)
    alpha = np.empty(n)
    beta = np.empty(n)
    shares = np.empty(n)
    for k, s in enumerate(secs):
        rng = np.random.default_rng([SEED, s.sid])
        vol = rng.uniform(0.12, 0.30) if s.etf else rng.uniform(0.15, 0.60)
        nu = rng.uniform(5.0, 10.0)
        alpha[k] = rng.uniform(0.03, 0.10)
        persistence = rng.uniform(0.95, 0.99)
        beta[k] = persistence - alpha[k]
        omega[k] = vol * vol / 252.0 * (1.0 - persistence)
        shares[k] = 10 ** rng.uniform(7.0, 9.7)
        z[k] = rng.standard_t(nu, t) / np.sqrt(nu / (nu - 2.0))
        noise[k] = rng.standard_normal((3, t))
    h = omega / (1.0 - alpha - beta)
    r = np.empty((n, t))
    sd = np.empty((n, t))
    for i in range(t):
        sd[:, i] = np.sqrt(h)
        r[:, i] = 0.0003 + sd[:, i] * z[:, i]
        h = omega + alpha * (r[:, i] - 0.0003) ** 2 + beta * h
    first = np.array([s.first for s in secs])
    live = np.arange(t)[None, :] > first[:, None]  # the first bar has no return
    r = np.where(live, r, 0.0)
    close = 50.0 * np.exp(np.cumsum(r, axis=1))
    prev = np.concatenate([close[:, :1], close[:, :-1]], axis=1)
    open_ = prev * np.exp(0.25 * sd * noise[:, 0])
    high = np.maximum(open_, close) * np.exp(0.5 * sd * np.abs(noise[:, 1]))
    low = np.minimum(open_, close) * np.exp(-0.5 * sd * np.abs(noise[:, 2]))
    r = np.where(live, r, np.nan)
    return _Paths(r, close, open_, high, low, shares)


def _schema(name: str) -> pa.Schema:
    return pa.schema([(c, t) for c, t in CONTRACT[name].items()])


class SyntheticSource:
    """The six reads the computing paths make, generated per security on demand, as
    ``duk`` would serve them (``norn.data.Source``)."""

    def __init__(self, n: int, batch: int = READ_BATCH_SIZE) -> None:
        self.securities = universe_spec(n)
        self.by_id = {s.sid: s for s in self.securities}
        self.batch = batch

    def _lineage(self, read: str, start: date, end: date, ids: Any = None) -> dict[str, Any]:
        return {
            "read": read,
            "relations": ["synthetic"],
            "sources": [],
            "read_at": "1970-01-01T00:00:00+00:00",
            "fafnir_version": "synthetic",
            "args": {"start_date": start.isoformat(), "end_date": end.isoformat()},
        }

    def _traded(self, start: date, end: date, ids: Sequence[int] | None) -> list[Security]:
        pool = self.securities if ids is None else [self.by_id[int(i)] for i in ids]
        return [s for s in pool if SESSIONS[s.first] <= end and start <= DATA_END]

    def _window(self, start: date, end: date) -> tuple[int, int]:
        lo = next((i for i, d in enumerate(SESSIONS) if d >= start), len(SESSIONS))
        hi = max((i for i, d in enumerate(SESSIONS) if d <= end), default=-1)
        return lo, hi

    def _panel(self, name: str, start: date, end: date, ids: Sequence[int] | None) -> pa.Table:
        secs = self._traded(start, end, ids)
        lo, hi = self._window(start, end)
        parts = []
        for k in range(0, len(secs), self.batch):
            chunk = secs[k : k + self.batch]
            p = _paths(chunk)
            parts.append(self._rows(name, chunk, p, lo, hi))
        if not parts:
            return _schema(name).empty_table()
        return pa.concat_tables(parts)

    def _rows(self, name: str, secs: Sequence[Security], p: _Paths, lo: int, hi: int) -> pa.Table:
        """The read's rows for ``secs`` over sessions ``lo`` … ``hi``, built as Arrow
        arrays (as duk returns them), never as Python rows."""
        t = len(SESSIONS)
        first = np.array([s.first for s in secs])
        idx = np.arange(t)[None, :]
        keep = (idx >= np.maximum(first, lo)[:, None]) & (idx <= hi)
        rows_k, rows_i = np.nonzero(keep)
        is_first = rows_i == first[rows_k]
        sid = np.array([s.sid for s in secs], dtype=np.int64)[rows_k]
        days = _DAYS[rows_i]
        prev = _DAYS[np.maximum(rows_i - 1, 0)]
        close = p.close[rows_k, rows_i]

        def date_col(v: np.ndarray, null: np.ndarray | None = None) -> pa.Array:
            return pa.array(v, pa.date32(), mask=null)

        cols: dict[str, pa.Array] = {
            "security_id": pa.array(sid, pa.int64()),
            "trade_date": date_col(days),
            "prev_trade_date": date_col(prev, is_first),
            "sessions_spanned": pa.array(np.ones(sid.size, np.int32), pa.int32(), mask=is_first),
            "close_adj": pa.array(close, pa.float64()),
        }
        if name == "prices":
            etf = np.array([s.etf for s in secs])[rows_k]
            n = sid.size
            cols["close_raw"] = cols["close_adj"]
            cols["volume"] = pa.array(np.full(n, 1_000_000, np.int64), pa.int64())
            cols["volume_factor"] = pa.array(np.ones(n), pa.float64())
            tr = np.expm1(p.log_ret[rows_k, rows_i])
            cols["total_return"] = pa.array(tr, pa.float64(), mask=is_first)
            cols["currency"] = pa.array(np.full(n, "USD", object), pa.string())
            cols["market_cap"] = pa.array(close * p.shares[rows_k], pa.float64(), mask=etf)
            cols["mcap_known_from"] = date_col(np.full(n, _DAYS[0]), etf)
        else:
            cols["open_adj"] = pa.array(p.open_[rows_k, rows_i], pa.float64())
            cols["high_adj"] = pa.array(p.high[rows_k, rows_i], pa.float64())
            cols["low_adj"] = pa.array(p.low[rows_k, rows_i], pa.float64())
            prev_close = p.close[rows_k, np.maximum(rows_i - 1, 0)]
            cols["prev_close_adj"] = pa.array(prev_close, pa.float64(), mask=is_first)
            cols["ohlc_degenerate"] = pa.array(np.zeros(sid.size, bool), pa.bool_())
        return pa.table([cols[c] for c in CONTRACT[name]], schema=_schema(name))

    def prices(
        self,
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
        *,
        market_cap: bool = True,
    ) -> Read:
        table = self._panel("prices", start, end, security_ids)
        if not market_cap:
            table = table.drop_columns(sorted(MARKET_CAP_COLUMNS & set(table.column_names)))
        return Read(table, self._lineage("panel_prices", start, end))

    def bars(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        table = self._panel("bars", start, end, security_ids)
        return Read(table, self._lineage("panel_bars", start, end))

    def universe(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        rows = []
        for s in self._traded(start, end, security_ids):
            rows.append(
                {
                    "security_id": s.sid,
                    "first_trade_date": SESSIONS[s.first],
                    "last_trade_date": DATA_END,
                    "delisted_date": None,
                    "delist_reason": None,
                    "delist_event_date": None,
                    "share_class_role": "none" if s.etf else "own",
                    "statements_security_id": None if s.etf else s.sid,
                    "exchange_code_current": "NYSEARCA" if s.etf else "NYSE",
                    "asset_type_current": "etf" if s.etf else "equity",
                    "is_etf_current": s.etf,
                    "is_fund_current": False,
                    "trading_currency_current": "USD",
                    "vendor_category_current": "ETF" if s.etf else "Domestic Common Stock",
                }
            )
        table = pa.Table.from_pylist(rows, schema=_schema("universe"))
        return Read(table, self._lineage("panel_universe", start, end))

    def attribute_snapshots(
        self, start: date, end: date, security_ids: Sequence[int] | None = None
    ) -> Read:
        rows = [
            {
                "security_id": s.sid,
                "snapshot_date": max(start, SESSIONS[s.first]),
                "exchange_code": "NYSEARCA" if s.etf else "NYSE",
                "vendor_category": "ETF" if s.etf else "Domestic Common Stock",
                "trading_currency": "USD",
                "is_etf": s.etf,
                "is_fund": False,
            }
            for s in self._traded(start, end, security_ids)
            if max(start, SESSIONS[s.first]) <= end
        ]
        table = pa.Table.from_pylist(rows, schema=_schema("attribute_snapshots"))
        return Read(table, self._lineage("panel_attribute_snapshots", start, end))

    def rates(self, start: date, end: date) -> Read:
        rows = []
        for i, d in enumerate(SESSIONS):
            if start <= d <= end and i > 0:
                days = (d - SESSIONS[i - 1]).days
                rows.append(
                    {
                        "date": d,
                        "rate_pct": 2.0,
                        "vintage_date": d - timedelta(days=1),
                        "days": days,
                        "rf_return": 0.02 * days / 360.0,
                    }
                )
        table = pa.Table.from_pylist(rows, schema=_schema("rates"))
        return Read(table, self._lineage("panel_rates", start, end))

    def _not_made(self, read: str) -> Read:
        raise RuntimeError(f"no computing path makes the {read} read yet (test_leakage.CONSUMED)")

    def treasury_curve(self, start: date, end: date, as_of: date) -> Read:
        return self._not_made("treasury_curve")

    def statements(
        self,
        items: Sequence[str],
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
    ) -> Read:
        return self._not_made("statements")

    def dq_flags(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        """No DQ flag: the synthetic data has no bad bar."""
        return Read(_schema("dq_flags").empty_table(), self._lineage("panel_dq_flags", start, end))

    def delisting_returns(
        self, security_ids: Sequence[int], start: date, end: date, model: str | None = None
    ) -> Read:
        return self._not_made("delisting_returns")

    def classification(
        self, aggregates: AggregatesConfig, security_ids: Sequence[int] | None = None
    ) -> Read:
        return self._not_made("classification")

    def calendar(self, start: date, end: date) -> Read:
        lo, hi = max(start, CALENDAR_START), min(end, CALENDAR_END)
        open_days = set(nyse_sessions.sessions(lo, hi))
        days = [lo + timedelta(days=k) for k in range((hi - lo).days + 1)]
        table = pa.table(
            {"date": days, "is_open": [d in open_days for d in days]},
            schema=_schema("calendar"),
        )
        block = self._lineage("panel_calendar", start, end)
        block["args"]["exchange"] = CALENDAR_EXCHANGE
        return Read(table, block)


# ---------------------------------------------------------------------------------------
# Memory and time
# ---------------------------------------------------------------------------------------


def _pss_kib(pid: int) -> int:
    """A process's proportional set size: its resident pages, each shared page divided
    among the processes sharing it, so that a sum over processes counts it once."""
    try:
        with open(f"/proc/{pid}/smaps_rollup", encoding="ascii") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _children(pid: int) -> list[int]:
    out: list[int] = []
    try:
        for task in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{task}/children", encoding="ascii") as f:
                out.extend(int(c) for c in f.read().split())
    except OSError:
        pass
    return out


class Sampler:
    """The summed proportional set size of this process and its descendants, every
    0.2 s: what the unit's ``MemoryMax`` counts, near enough (the page cache aside)."""

    def __init__(self) -> None:
        self.peak_kib = 0
        self.since_kib = 0
        # A6-4: the parent's own peak, the largest other process's, and the split at the
        # total's peak. The workers are the forkserver's children, not this process's, so
        # RUSAGE_CHILDREN never sees them: A6-3's "largest worker" was the forkserver.
        self.parent_kib = 0
        self.child_kib = 0
        self.at_peak_kib = (0, 0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        me = os.getpid()
        while not self._stop.is_set():
            pids, todo = [], [me]
            while todo:
                pid = todo.pop()
                pids.append(pid)
                todo.extend(_children(pid))
            each = [_pss_kib(p) for p in pids]
            now = sum(each)
            if now > self.peak_kib:
                self.at_peak_kib = (each[0], now - each[0])
            self.peak_kib = max(self.peak_kib, now)
            self.parent_kib = max(self.parent_kib, each[0])
            self.child_kib = max([self.child_kib, *each[1:]])
            self.since_kib = max(self.since_kib, now)
            self._stop.wait(0.2)

    def mark(self) -> float:
        """The peak since the last mark, in MiB; the next mark starts from now."""
        got, self.since_kib = self.since_kib, 0
        return round(got / 1024, 1)

    def __enter__(self) -> Sampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


@dataclass
class Measure:
    label: str
    seconds: float = 0.0
    peak_total_mib: float = 0.0
    peak_parent_mib: float = 0.0
    peak_worker_mib: float = 0.0
    at_peak_mib: dict[str, float] = field(default_factory=dict)
    steps: dict[str, float] = field(default_factory=dict)
    step_peak_mib: dict[str, float] = field(default_factory=dict)
    counts: dict[str, Any] = field(default_factory=dict)


_SAMPLER: Sampler | None = None


@contextmanager
def step(m: Measure, name: str) -> Iterator[None]:
    """Time a step, and the summed resident set's peak while it ran."""
    if _SAMPLER is not None:
        _SAMPLER.mark()
    t0 = time.perf_counter()
    yield
    release()
    m.steps[name] = round(time.perf_counter() - t0, 2)
    if _SAMPLER is not None:
        m.step_peak_mib[name] = _SAMPLER.mark()


#: Hand the memory a finished step freed back to the system, as the runner does
#: (norn#61). The step's tables are gone, but Arrow's pool (mimalloc) and the C heap keep
#: the pages, and the next step's peak would sit on top of them: on a year chunk the
#: parent held 1.4 GB after the realized estimators with 62 MiB of it in use, and 285 MiB
#: after this.
release = RUN.release


# ---------------------------------------------------------------------------------------
# The walk, in workers
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Job:
    n: int
    batch_size: int
    start: date
    end: date
    ids: tuple[int, ...]
    state: W.WalkForwardState | None
    anchors: dict[int, dict[date, Any]]
    out: str | None


@dataclass(frozen=True)
class Done:
    state: W.WalkForwardState
    rows: int
    absent: int
    refits: int
    fallbacks: dict[tuple[str, str], int]
    absents: dict[tuple[str, str], int]
    maxrss_mib: float
    read_s: float
    walk_s: float


def walk_batch(job: Job) -> Done:
    source = SyntheticSource(job.n, job.batch_size)
    t0 = time.perf_counter()
    inputs = W.read_inputs(source, job.start, job.end, list(job.ids), WALK_FORWARD_V1, job.state)
    t1 = time.perf_counter()
    series = [replace(s, anchors=job.anchors.get(s.security_id, {})) for s in inputs.series]
    result = W.walk_forward(inputs.calendar, series, job.start, job.end, WALK_FORWARD_V1, job.state)
    t2 = time.perf_counter()
    if job.out is not None:
        out = Path(job.out)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("rows", "absent", "refits", "params", "har_coefficients", "anchors"):
            pq.write_table(getattr(result, name), out / f"{name}.parquet", compression="zstd")
    return Done(
        result.state,
        result.rows.num_rows,
        result.absent.num_rows,
        result.refits.num_rows,
        result.fallback_counts(),
        result.absent_counts(),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        t1 - t0,
        t2 - t1,
    )


def walk(
    pool: ProcessPoolExecutor,
    source: SyntheticSource,
    start: date,
    end: date,
    state: W.WalkForwardState | None,
    m: Measure,
    batch_size: int,
    out: Path | None,
    config: WalkForwardConfig = WALK_FORWARD_V1,
) -> W.WalkForwardState:
    ids = [s.sid for s in source._traded(start, end, None)]
    with step(m, "v_bar_cross_section"):
        anchors = W.long_run_anchors(source, start, end, ids, config, batch_size)
    jobs = []
    for k in range(0, len(ids), batch_size):
        batch = tuple(ids[k : k + batch_size])
        given = None
        if state is not None:
            mine = set(batch)
            given = W.WalkForwardState(
                state.as_of, {s: v for s, v in state.series.items() if s in mine}
            )
        jobs.append(
            Job(
                len(source.securities),
                batch_size,
                start,
                end,
                batch,
                given,
                {s: anchors.get(s, {}) for s in batch},
                None if out is None else str(out / f"batch_{k // batch_size:03d}"),
            )
        )
    with step(m, "walk"):
        done = list(pool.map(walk_batch, jobs))
    states: dict[int, Any] = {}
    fallbacks: dict[str, int] = {}
    absents: dict[str, int] = {}
    for d in done:
        states.update(d.state.series)
        for (model, why), c in d.fallbacks.items():
            fallbacks[f"{model}:{why}"] = fallbacks.get(f"{model}:{why}", 0) + c
        for (model, why), c in d.absents.items():
            absents[f"{model}:{why}"] = absents.get(f"{model}:{why}", 0) + c
    m.peak_worker_mib = max([m.peak_worker_mib, *(d.maxrss_mib for d in done)])
    m.counts.update(
        securities=len(ids),
        rows=sum(d.rows for d in done),
        absent=sum(d.absent for d in done),
        refits=sum(d.refits for d in done),
        fallbacks=dict(sorted(fallbacks.items())),
        absent_by_reason=dict(sorted(absents.items())),
        worker_read_s=round(sum(d.read_s for d in done), 1),
        worker_walk_s=round(sum(d.walk_s for d in done), 1),
    )
    return W.WalkForwardState(done[0].state.as_of, dict(sorted(states.items())))


def measure(
    label: str,
    pool: ProcessPoolExecutor,
    source: SyntheticSource,
    start: date,
    end: date,
    state: W.WalkForwardState | None,
    batch_size: int,
    out: Path | None,
) -> tuple[Measure, W.WalkForwardState]:
    global _SAMPLER
    m = Measure(label)
    t0 = time.perf_counter()
    with Sampler() as sampler:
        _SAMPLER = sampler
        with step(m, "coverage"):
            cov = U.coverage(source, start, end)
        with step(m, "realized"):
            R.realized(source, start, end)
        with step(m, "aggregates"):
            AG.aggregates(source, start, end)
        got = walk(pool, source, start, end, state, m, batch_size, out)
    _SAMPLER = None
    m.seconds = round(time.perf_counter() - t0, 1)
    m.peak_total_mib = round(sampler.peak_kib / 1024, 1)
    m.peak_parent_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    m.peak_worker_mib = round(m.peak_worker_mib, 1)
    m.counts["covered_rows"] = cov.covered.num_rows
    return m, got


#: Each phase: its label, its origins, the phase whose state it starts from, and
#: whether it is measured (the sessions between the two nights are walked, not timed).
PHASES: dict[str, tuple[str, date, date, str | None, bool]] = {
    "chunk": ("backfill chunk: the origins of 2023, cold", *CHUNK, None, True),
    "night": (f"ordinary night: {NIGHT}", NIGHT, NIGHT, "chunk", True),
    "between": ("the sessions between, not timed", *BETWEEN, "night", False),
    "month_end": (f"month-end refit night: {MONTH_END}", MONTH_END, MONTH_END, "between", True),
}


def timing_model() -> ModelVersion:
    """``us_vol_v1@1`` from the chunk's first origin, so the chunk is its first run."""
    config = replace(US_VOL_V1_1.config, forecast_origin_start=CHUNK[0])
    return replace(US_VOL_V1_1, name="timing_vol", config=config)


def compute_phase(name: str, args: argparse.Namespace) -> dict[str, Any]:
    """One phase as ``norn compute`` runs it (A6-3): the run itself, its state left in
    ``--out``/state for the next phase, its artifact written. A research run, so a
    working checkout may be timed."""
    global _SAMPLER
    label, start, end, _, _ = PHASES[name]
    model = None if args.realized else timing_model()
    state_dir = None if args.realized else args.out / "state"
    if args.realized:
        label = f"--realized, {label}"
    chunked = name == "chunk" and args.backfill_chunk is not None
    m = Measure(
        f"norn backfill --chunk {args.backfill_chunk}, {label}"
        if chunked
        else f"norn compute, {label}"
    )
    source = partial(SyntheticSource, args.securities, args.batch_size)
    t0 = time.perf_counter()
    with Sampler() as sampler:
        _SAMPLER = sampler
        with step(m, "backfill" if chunked else "compute"):
            if chunked:
                # A6-4: the chunk through `norn backfill`, a chunk run after another in
                # this process; a backfill names its commit, so commit before timing it.
                def chunk_done(c: RUN.ChunkResult) -> None:
                    m.step_peak_mib[f"{c.date_from}..{c.date_to}"] = sampler.mark()

                done = RUN.backfill(
                    model,
                    start,
                    end,
                    source,
                    args.out / name,
                    chunk=args.backfill_chunk,
                    state_dir=state_dir,
                    workers=args.workers,
                    batch_size=args.batch_size,
                    on_chunk=chunk_done,
                )
                runs = [c.artifact for c in done.chunks if c.artifact is not None]
                manifests = [json.loads((a / "manifest.json").read_text()) for a in runs]
                m.counts = {
                    "chunks": len(done.chunks),
                    "origins": sum(c.origins for c in done.chunks),
                    "files": sum(len(x["outputs"]) for x in manifests),
                    "artifact_mib": round(
                        sum(p.stat().st_size for a in runs for p in a.rglob("*") if p.is_file())
                        / 2**20,
                        1,
                    ),
                }
            else:
                got = RUN.compute(
                    model,
                    start,
                    end,
                    source,
                    args.out / name,
                    "research",
                    state_dir=state_dir,
                    allow_dirty=True,
                    workers=args.workers,
                    batch_size=args.batch_size,
                )
    _SAMPLER = None
    m.seconds = round(time.perf_counter() - t0, 1)
    m.peak_total_mib = round(sampler.peak_kib / 1024, 1)
    # Proportional set sizes, as the total is (A6-4); A6-3 reported the parent's
    # resident set and the forkserver's as the largest worker.
    m.peak_parent_mib = round(sampler.parent_kib / 1024, 1)
    m.peak_worker_mib = round(sampler.child_kib / 1024, 1)
    m.at_peak_mib = {
        "parent": round(sampler.at_peak_kib[0] / 1024, 1),
        "others": round(sampler.at_peak_kib[1] / 1024, 1),
    }
    if chunked:
        # The step's own mark saw only what followed the last chunk's.
        m.step_peak_mib["backfill"] = m.peak_total_mib
        return m.__dict__
    m.counts = {
        "origins": len(got.origins),
        "files": len(got.manifest["outputs"]),
        "artifact_mib": round(
            sum(p.stat().st_size for p in got.artifact.rglob("*") if p.is_file()) / 2**20, 1
        ),
        **got.manifest["counts"],
    }
    return m.__dict__


def phase(name: str, args: argparse.Namespace) -> dict[str, Any]:
    """One phase in this process, from the state its predecessor left in ``--out``."""
    label, start, end, after, _ = PHASES[name]
    state = None
    if after is not None:
        with (args.out / f"{after}.state.pickle").open("rb") as f:
            state = pickle.load(f)
    source = SyntheticSource(args.securities, args.batch_size)
    ctx = get_context("forkserver")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        m, got = measure(label, pool, source, start, end, state, args.batch_size, args.out / name)
    with (args.out / f"{name}.state.pickle").open("wb") as f:
        pickle.dump(got, f)
    return m.__dict__


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--securities", type=int, default=5_300)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE)
    ap.add_argument("--out", type=Path, required=True, help="tables, states and the report")
    ap.add_argument("--phase", choices=sorted(PHASES), help="run one phase (internal)")
    ap.add_argument(
        "--compute", action="store_true", help="time norn compute itself (A6-3), not the core"
    )
    ap.add_argument(
        "--realized",
        action="store_true",
        help="with --compute: the model-independent realized set, not a model (norn#110)",
    )
    ap.add_argument(
        "--backfill-chunk",
        choices=("year", "quarter", "month"),
        help="with --compute: the chunk phase through norn backfill in chunks of this (A6-4)",
    )
    ap.add_argument(
        "--phases",
        default="chunk,night,between,month_end",
        help="the phases to run, in order (the nights need the chunk's state)",
    )
    args = ap.parse_args(argv)
    if args.backfill_chunk is not None and not args.compute:
        ap.error("--backfill-chunk times norn backfill: it needs --compute")
    if args.realized and not args.compute:
        ap.error("--realized times norn compute --realized: it needs --compute")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase is not None:
        run_phase = compute_phase if args.compute else phase
        print(json.dumps(run_phase(args.phase, args), default=str))
        return 0
    report: dict[str, Any] = {
        "machine": {
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "memory_gib": round(
                os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1
            ),
        },
        "securities": args.securities,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "through": "norn compute" if args.compute else "the estimation core",
        "backfill_chunk": args.backfill_chunk,
        "runs": [],
    }
    # Each phase in a fresh process, as each night and chunk runs on the host: no phase's
    # memory is counted in another's.
    for name in args.phases.split(","):
        common = ["--securities", str(args.securities), "--workers", str(args.workers)]
        common += ["--batch-size", str(args.batch_size), "--out", str(args.out)]
        common += ["--compute"] if args.compute else []
        common += ["--realized"] if args.realized else []
        if args.backfill_chunk is not None:
            common += ["--backfill-chunk", args.backfill_chunk]
        done = subprocess.run(
            [sys.executable, __file__, "--phase", name, *common],
            check=True,
            capture_output=True,
            text=True,
        )
        got = json.loads(done.stdout)
        print(json.dumps(got, default=str), file=sys.stderr, flush=True)
        if PHASES[name][4]:
            report["runs"].append(got)
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
