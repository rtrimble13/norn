"""The regime, size and liquidity slices of an origin (A8-6, norn#88; ADR 0007 decision
6; methodology §9.7).

Each is known at the close of the origin t:

- **Regime**, one for every forecast of t: the input market's 63-session close-to-close
  volatility at t (§5.2) against its own history to t. ``regime_crisis`` at or above the
  ``regime_crisis_pctile`` (0.80) quantile of the values up to and including t,
  ``regime_calm`` below it, ``regime_unclassified`` with fewer than ``regime_min_values``
  (252) values, or with none at t.
- **Size**, a security's: its bucket (§4.3) at the latest month-end review on or before
  t, ``size_1`` (the smallest) to ``size_5``; ``no_bucket`` for an ETF, a fund and any
  other security that is not a member at that review.
- **Liquidity**, a security's: at the same review t_m, the median of ``close_raw`` ×
  ``volume`` over its bars in the 63 sessions to t_m, ranked over every covered security
  that has one, count quintiles as the buckets are: ``liquidity_1`` (the least traded)
  to ``liquidity_5``. ``no_volume`` for a security not covered at t_m, with a volume on
  fewer than the valid sessions a 63-session window needs (§4.1's 90%), or with a median
  of zero (a fund priced at its NAV).

An aggregate has a regime, and neither a size nor a liquidity.

**The market's history** (:class:`MarketHistory`). The regime at t ranks t against
every session since ``realized_start``, 27 years of the market's returns, which take
about 45 seconds of computing a year: far more than a night has. So the history is
made once, by ``norn market-history``, a calendar year at a time, into one file, and
extended by the months completed since; a score run and a report read it and compute
only the months it does not hold. The file holds the market's return and ρ at each
session, the reads each chunk made and the norn that made it. It is exact: a history in
chunks is the one run's (``norn.aggregates``). A run that uses it names, as one input,
the sessions it used, the SHA-256 of their values and what the file's reads touched
(:meth:`MarketHistory.input_block`). Without a file a run makes no regime slices, and
says so.
"""

from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numpy.typing import NDArray

from norn import __version__
from norn import aggregates as AG
from norn import realized as RZ
from norn import universe as U
from norn.artifacts.registry import canonical_json
from norn.data import READ_BATCH_SIZE, Source, batches
from norn.errors import InputError, UsageError
from norn.model import ModelVersion, RealizedConfig, WalkForwardConfig

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class SliceConfig:
    """The slices' numbers (methodology §9.7, Appendix A, scope ``eval``): evaluation
    configuration, outside every model hash."""

    regime_window: int = 63
    regime_crisis_pctile: float = 0.80
    regime_min_values: int = 252
    liquidity_window: int = 63
    liquidity_groups: int = 5


SLICES_V1 = SliceConfig()

REGIMES = ("regime_calm", "regime_crisis", "regime_unclassified")
CALM, CRISIS, UNCLASSIFIED = range(3)
NO_BUCKET, NO_VOLUME = "no_bucket", "no_volume"

HISTORY_VERSION = 1
#: The input a run that used a market history names it by.
HISTORY_READ = "norn_market_history"
#: How far past a date the calendar is read to know whether it ends its month.
_AHEAD = timedelta(days=14)


def config_key(model: ModelVersion) -> str:
    """What a market history depends on: the model's universe, aggregates and realized
    configurations, hashed. Model versions that agree on them share a history."""
    doc = model.config_document()
    sections = {k: doc[k] for k in ("universe", "aggregates", "realized")}
    return hashlib.sha256(canonical_json(sections).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------
# The market's history
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MarketHistory:
    """The input market's simple total return (NaN: no member) and ρ = ln(1 +
    ``rf_return``) (NaN: no rate) on every session from ``start`` to the last session of
    a month, with the chunks it was made in: each one's sessions, code and reads."""

    config: str
    start: date
    sessions: tuple[date, ...] = ()
    total_return: FloatArray = field(default_factory=lambda: np.zeros(0))
    rho: FloatArray = field(default_factory=lambda: np.zeros(0))
    chunks: tuple[Mapping[str, Any], ...] = ()

    @property
    def next_month(self) -> date:
        """The first day of the first month it does not hold."""
        return _next_month(self.sessions[-1]) if self.sessions else self.start

    def before(self, day: date) -> MarketHistory:
        """Its sessions before ``day``."""
        n = bisect.bisect_left(self.sessions, day)
        return replace(
            self,
            sessions=self.sessions[:n],
            total_return=self.total_return[:n],
            rho=self.rho[:n],
            chunks=tuple(c for c in self.chunks if date.fromisoformat(c["from"]) < day),
        )

    def extended(
        self,
        sessions: Sequence[date],
        total_return: FloatArray,
        rho: FloatArray,
        reads: Sequence[Mapping[str, Any]],
        code: Mapping[str, str],
    ) -> MarketHistory:
        if not sessions or (self.sessions and sessions[0] <= self.sessions[-1]):
            raise InputError("a market history is extended by the sessions after its last")
        chunk = {
            "from": sessions[0].isoformat(),
            "to": sessions[-1].isoformat(),
            "code": dict(code),
            "reads": [dict(r) for r in reads],
        }
        return replace(
            self,
            sessions=(*self.sessions, *sessions),
            total_return=np.concatenate([self.total_return, total_return]),
            rho=np.concatenate([self.rho, rho]),
            chunks=(*self.chunks, chunk),
        )

    def _values(self) -> dict[str, Any]:
        def plain(v: FloatArray) -> list[float | None]:
            return [None if math.isnan(x) else x for x in v.tolist()]

        return {
            "history_version": HISTORY_VERSION,
            "config": self.config,
            "start": self.start.isoformat(),
            "sessions": [d.isoformat() for d in self.sessions],
            "total_return": plain(self.total_return),
            "rho": plain(self.rho),
        }

    def sha256(self) -> str:
        """The hash of its values: the same returns, however many chunks made them."""
        return hashlib.sha256(canonical_json(self._values()).encode("utf-8")).hexdigest()

    def input_block(self) -> dict[str, Any]:
        """It as one manifest input, a lineage block: what its reads touched and the
        latest state of each source, and in ``args`` the sessions, the values' hash and
        the versions of norn that made them."""
        reads = [r for c in self.chunks for r in c["reads"]]
        sources: dict[str, dict[str, Any]] = {}
        for r in reads:
            for s in r["sources"]:
                held = sources.setdefault(str(s["relation"]), dict(s))
                for k in ("max_ingestion_run_id", "latest_loaded_at"):
                    if s.get(k) is not None and (held.get(k) is None or s[k] > held[k]):
                        held[k] = s[k]
        return {
            "read": HISTORY_READ,
            "relations": sorted({str(x) for r in reads for x in r["relations"]}),
            "sources": [sources[k] for k in sorted(sources)],
            "read_at": max(str(r["read_at"]) for r in reads),
            "fafnir_version": str(reads[-1]["fafnir_version"]),
            "args": {
                "from": self.sessions[0].isoformat(),
                "to": self.sessions[-1].isoformat(),
                "sha256": self.sha256(),
                "config": self.config,
                "norn_versions": sorted({str(c["code"]["norn_version"]) for c in self.chunks}),
            },
        }

    def write(self, path: Path) -> None:
        """The file, replaced whole; its bytes are the content's."""
        body = {**self._values(), "chunks": list(self.chunks), "sha256": self.sha256()}
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
        partial.write_bytes(gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0))
        partial.replace(path)

    @staticmethod
    def read(path: Path, model: ModelVersion) -> MarketHistory:
        """The file at ``path``, refused (exit 3) if it is not whole or another
        configuration of the market made it."""
        try:
            doc = json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))
        except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InputError(
                f"{path}: not a readable market history ({exc}); norn market-history makes one",
                path=str(path),
            ) from exc
        if not isinstance(doc, dict) or doc.get("history_version") != HISTORY_VERSION:
            raise InputError(f"{path}: not a market history (version {HISTORY_VERSION})")

        def values(name: str) -> FloatArray:
            return np.array([math.nan if v is None else v for v in doc[name]], dtype=np.float64)

        out = MarketHistory(
            str(doc["config"]),
            date.fromisoformat(doc["start"]),
            tuple(date.fromisoformat(d) for d in doc["sessions"]),
            values("total_return"),
            values("rho"),
            tuple(doc["chunks"]),
        )
        if out.sha256() != doc["sha256"] or not (
            len(out.sessions) == out.total_return.size == out.rho.size
        ):
            raise InputError(
                f"{path}: the market history's values are not those it was written with"
            )
        if out.config != config_key(model):
            raise InputError(
                f"{path}: the market history was made with another universe, aggregates or "
                f"realized configuration than {model.spec}'s",
                path=str(path),
                model=model.spec,
            )
        return out


def _next_month(day: date) -> date:
    return (day.replace(day=28) + timedelta(days=4)).replace(day=1)


def _config(model: ModelVersion) -> WalkForwardConfig:
    config = model.config
    if not isinstance(config, WalkForwardConfig):
        raise UsageError(f"{model.spec} is not a volatility model: it walks no market")
    return config


def _market(
    source: Source,
    config: WalkForwardConfig,
    first: date,
    last: date,
    batch_size: int,
    *,
    reviews: bool = False,
) -> AG.Aggregates:
    """The aggregates from ``first`` to ``last``; with ``reviews``, the last session's
    buckets too when it ends a month, and who was covered.

    Membership takes who is covered and as what, never how long a history they have
    (§4.2), so the coverage is read without its history window: ten years of prices a
    run would read for nothing. The aggregates are the same (tests/test_slices.py)."""
    return AG.aggregates(
        source,
        first,
        last,
        config.aggregates,
        config.realized,
        replace(config.universe, history_window=1),
        final_review=reviews,
        batch_size=batch_size,
        keep_coverage=reviews,
    )


def _years(first: date, last: date) -> list[tuple[date, date]]:
    """``first`` … ``last`` in calendar years."""
    return [
        (max(first, date(y, 1, 1)), min(last, date(y, 12, 31)))
        for y in range(first.year, last.year + 1)
    ]


def make_history(
    source: Source,
    model: ModelVersion,
    path: Path,
    through: date,
    *,
    code: Mapping[str, str],
    start: date | None = None,
    batch_size: int = READ_BATCH_SIZE,
    progress: Callable[[MarketHistory], None] | None = None,
) -> tuple[MarketHistory, int]:
    """Make the market history at ``path``, or extend it, by every month complete at
    ``through``, a calendar year at a time: the file is written after each, so a stopped
    run goes on where it ended. ``start`` (default the model's ``realized_start``) is a
    new file's first day; an existing file keeps its own, and another is refused.
    Returns the history and how many sessions were added."""
    config = _config(model)
    if Path(path).exists():
        history = MarketHistory.read(path, model)
        if start is not None and start != history.start:
            raise UsageError(f"{path} starts on {history.start}, not {start}")
    else:
        history = MarketHistory(config_key(model), start or config.realized.realized_start)
    calendar = source.calendar(through - timedelta(days=40), through + _AHEAD)
    days = RZ.open_sessions(calendar.table)
    ends = [a for a, b in zip(days, days[1:], strict=False) if a.month != b.month and a <= through]
    held = len(history.sessions)
    if not ends or history.next_month > ends[-1]:
        return history, 0
    for first, last in _years(history.next_month, ends[-1]):
        agg = _market(source, config, first, last, batch_size)
        history = history.extended(
            agg.sessions,
            agg.total_returns(AG.MARKET),
            agg.rho,
            [_summary(b) for b in agg.lineage],
            code,
        )
        history.write(Path(path))
        if progress is not None:
            progress(history)
    return history, len(history.sessions) - held


def _summary(block: Mapping[str, Any]) -> dict[str, Any]:
    """A lineage block whose list of securities, thousands long, is its count and hash."""
    args = dict(block["args"])
    ids = args.get("security_ids")
    if ids is not None:
        text = ",".join(str(i) for i in ids)
        args["security_ids"] = {
            "count": len(ids),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
    return {**block, "args": args}


# ---------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------


def regimes(
    total_return: FloatArray,
    rho: FloatArray,
    realized: RealizedConfig,
    config: SliceConfig = SLICES_V1,
) -> NDArray[np.int8]:
    """The regime at each session (its place in :data:`REGIMES`) of a market whose
    returns are given from its history's first session on. Only the sessions up to t
    enter t's."""
    returns = RZ.aggregate_returns(total_return, rho, realized)
    value = RZ.close_to_close(returns, config.regime_window, realized).value
    out = np.full(value.size, UNCLASSIFIED, dtype=np.int8)
    history: list[float] = []
    for i, v in enumerate(value.tolist()):
        if math.isnan(v):
            continue
        bisect.insort(history, v)
        if len(history) < config.regime_min_values:
            continue
        # The quantile by linear interpolation between order statistics.
        at = config.regime_crisis_pctile * (len(history) - 1)
        lo = math.floor(at)
        hi = min(lo + 1, len(history) - 1)
        threshold = history[lo] + (at - lo) * (history[hi] - history[lo])
        out[i] = CRISIS if v >= threshold else CALM
    return out


def dollar_volume(
    prices: pa.Table,
    sessions: Sequence[date],
    reviews: Sequence[int],
    realized: RealizedConfig,
    config: SliceConfig = SLICES_V1,
) -> tuple[IntArray, FloatArray]:
    """The securities of a prices read, and each one's median dollar volume over the
    ``liquidity_window`` sessions to each review (a row per security, NaN where it has
    too few). ``reviews`` are places in ``sessions``."""
    ids, row = np.unique(prices["security_id"].to_numpy(), return_inverse=True)
    days = np.array(sessions, dtype="datetime64[D]").astype(np.int64)
    traded = np.asarray(prices["trade_date"].cast(pa.int32()).to_numpy(), dtype=np.int64)
    column = np.searchsorted(days, traded)
    if np.any(column >= days.size) or np.any(days[np.minimum(column, days.size - 1)] != traded):
        raise InputError("dollar volume: a price is on a day that is not a session read")
    dollars = np.asarray(
        pc.fill_null(
            pc.multiply(prices["close_raw"], prices["volume"].cast(pa.float64())), math.nan
        ).to_numpy(),
        dtype=np.float64,
    )
    grid = np.full((ids.size, days.size), math.nan)
    grid[row, column] = dollars
    least = RZ.min_valid(realized, config.liquidity_window)
    out = np.full((ids.size, len(reviews)), math.nan)
    for k, r in enumerate(reviews):
        window = grid[:, max(r + 1 - config.liquidity_window, 0) : r + 1]
        enough = np.count_nonzero(~np.isnan(window), axis=1) >= least
        if enough.any():
            out[enough, k] = np.nanmedian(window[enough], axis=1)
    out[out <= 0.0] = math.nan
    return ids.astype(np.int64), out


@dataclass(frozen=True)
class OriginSlices:
    """The slices of every origin and security of a score run's months
    (:class:`norn.evaluation.model.Labels`). A review's groups hold for the origins from
    it to the day before the next one."""

    dimensions: Mapping[str, tuple[str, ...]]
    regime: Mapping[int, int]  # by origin, in days since 1970; empty without a history
    reviews: IntArray  # the review dates, in days, sorted
    size: tuple[tuple[IntArray, NDArray[np.int8]], ...]  # per review: ids, place
    liquidity: tuple[tuple[IntArray, NDArray[np.int8]], ...]
    lineage: Sequence[Mapping[str, Any]] = ()

    def codes(
        self, security: NDArray[np.bool_], entity: IntArray, origin: IntArray
    ) -> dict[str, NDArray[np.int8]]:
        out: dict[str, NDArray[np.int8]] = {}
        if "regime" in self.dimensions:
            code = np.empty(origin.size, dtype=np.int8)
            for day in np.unique(origin).tolist():
                if day not in self.regime:
                    raise InputError(f"no regime was made for origin {_date(day)}")
                code[origin == day] = self.regime[day]
            out["regime"] = code
        at = np.searchsorted(self.reviews, origin, side="right") - 1
        if np.any(at < 0):
            raise InputError(f"no review is on or before origin {_date(int(origin.min()))}")
        for name, groups in (("size", self.size), ("liquidity", self.liquidity)):
            none = len(self.dimensions[name]) - 1
            code = np.full(origin.size, -1, dtype=np.int8)
            for r in np.unique(at).tolist():
                here = np.flatnonzero((at == r) & security)
                ids, place = groups[r]
                if ids.size == 0:
                    code[here] = none
                    continue
                k = np.minimum(np.searchsorted(ids, entity[here]), ids.size - 1)
                code[here] = np.where(ids[k] == entity[here], place[k], none)
            out[name] = code
        return out


def _date(days: int) -> date:
    return date(1970, 1, 1) + timedelta(days=int(days))


def origin_slices(
    source: Source,
    model: ModelVersion,
    origins: Sequence[date],
    history: MarketHistory | None = None,
    config: SliceConfig = SLICES_V1,
    *,
    batch_size: int = READ_BATCH_SIZE,
) -> OriginSlices:
    """The slices of ``origins`` (module docstring). The aggregates are walked a calendar
    year at a time over the origins' months, and over the months between ``history``'s
    last and theirs; the history is used only up to there, so that a longer one gives the
    same slices and the same inputs."""
    if not origins:
        raise InputError("no origin to slice")
    wf = _config(model)
    first, last = min(origins).replace(day=1), max(origins)
    walk_from = first
    if history is not None:
        if history.sessions and history.sessions[0] >= first:
            raise InputError(
                f"the market history starts on {history.sessions[0]}, after the first origin "
                f"scored ({min(origins)}): a regime ranks an origin against what came before it"
            )
        walk_from = min(first, history.next_month)
        history = history.before(walk_from)
    lineage: list[Mapping[str, Any]] = []
    walked: list[tuple[Sequence[date], FloatArray, FloatArray]] = []
    size: dict[date, tuple[IntArray, NDArray[np.int8]]] = {}
    liquidity: dict[date, tuple[IntArray, NDArray[np.int8]]] = {}
    for a, b in _years(walk_from, last):
        agg = _market(source, wf, a, b, batch_size, reviews=True)
        lineage += agg.lineage
        walked.append((agg.sessions, agg.total_returns(AG.MARKET), agg.rho))
        if b < first:
            continue
        buckets, coverage = agg.buckets, agg.coverage
        assert coverage is not None
        del agg
        for t in sorted(pc.unique(buckets["review_date"]).to_pylist()):
            rows = buckets.filter(pc.equal(buckets["review_date"], pa.scalar(t, pa.date32())))
            size[t] = _groups(rows["security_id"].to_numpy(), rows["bucket"].to_numpy())
        reviews = sorted(set(size) - set(liquidity))
        found, reads = _liquidity(source, coverage, reviews, wf.realized, config, batch_size)
        liquidity.update(found)
        lineage += reads
    regime: dict[int, int] = {}
    dimensions: dict[str, tuple[str, ...]] = {
        "size": (*(f"size_{b}" for b in range(1, wf.aggregates.size_buckets + 1)), NO_BUCKET),
        "liquidity": (
            *(f"liquidity_{g}" for g in range(1, config.liquidity_groups + 1)),
            NO_VOLUME,
        ),
    }
    if history is not None:
        dimensions = {"regime": REGIMES, **dimensions}
        sessions = [*history.sessions, *(d for part in walked for d in part[0])]
        labels = regimes(
            np.concatenate([history.total_return, *(p[1] for p in walked)]),
            np.concatenate([history.rho, *(p[2] for p in walked)]),
            wf.realized,
            config,
        )
        place = {d: i for i, d in enumerate(sessions)}
        epoch = date(1970, 1, 1)
        regime = {(o - epoch).days: int(labels[place[o]]) for o in origins}
        if history.sessions:
            lineage.append(history.input_block())
    dates = sorted(size)
    return OriginSlices(
        dimensions,
        regime,
        np.array(dates, dtype="datetime64[D]").astype(np.int64),
        tuple(size[d] for d in dates),
        tuple(liquidity[d] for d in dates),
        lineage,
    )


def _groups(ids: NDArray[Any], group: NDArray[Any]) -> tuple[IntArray, NDArray[np.int8]]:
    """Securities, sorted, with the place (from 0) of each one's group (from 1)."""
    by = np.argsort(ids)
    return ids[by].astype(np.int64), (group[by].astype(np.int64) - 1).astype(np.int8)


def _liquidity(
    source: Source,
    coverage: U.Coverage,
    reviews: Sequence[date],
    realized: RealizedConfig,
    config: SliceConfig,
    batch_size: int,
) -> tuple[dict[date, tuple[IntArray, NDArray[np.int8]]], list[Mapping[str, Any]]]:
    """The liquidity groups at each review, over the securities covered there."""
    if not reviews:
        return {}, []
    # Enough calendar days to hold the window's sessions, closures and all.
    calendar = source.calendar(
        reviews[0] - timedelta(days=2 * config.liquidity_window + 14), reviews[-1]
    )
    lineage: list[Mapping[str, Any]] = [calendar.lineage]
    sessions = RZ.open_sessions(calendar.table)
    at = [bisect.bisect_left(sessions, r) for r in reviews]
    if at[0] + 1 < config.liquidity_window:
        raise InputError(f"dollar volume: fewer sessions than the window before {reviews[0]}")
    sessions = sessions[at[0] + 1 - config.liquidity_window :]
    at = [bisect.bisect_left(sessions, r) for r in reviews]
    members = {t: np.array(coverage.members(t), dtype=np.int64) for t in reviews}
    wanted = sorted({int(s) for m in members.values() for s in m})
    ids: list[IntArray] = []
    medians: list[FloatArray] = []
    for batch in batches(wanted, batch_size):
        prices = source.prices(sessions[0], sessions[-1], batch)
        lineage.append(prices.lineage)
        if prices.table.num_rows:
            who, value = dollar_volume(prices.table, sessions, at, realized, config)
            ids.append(who)
            medians.append(value)
    everyone = np.concatenate(ids or [np.zeros(0, dtype=np.int64)])
    value = np.concatenate(medians or [np.zeros((0, len(reviews)))])
    out = {}
    for k, t in enumerate(reviews):
        ranked = np.isin(everyone, members[t]) & ~np.isnan(value[:, k])
        sids = everyone[ranked]
        groups = AG.assign_buckets(
            sids.tolist(), value[ranked, k].tolist(), config.liquidity_groups
        )
        out[t] = _groups(sids, np.array(groups, dtype=np.int64))
    return out, lineage


def code_of(git_sha: str) -> dict[str, str]:
    """The code a chunk of a history records."""
    return {"norn_version": __version__, "norn_git_sha": git_sha}
