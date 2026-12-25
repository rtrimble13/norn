"""A score run and ``norn diagnose`` (A8-4, norn#34; ADR 0007; methodology §9, §10).

**A score run** (:func:`score`) scores the forecasts of the volatility runs it is given,
as of a session:

1. Each artifact is read whole and checked against its manifest (sha256 of every file,
   the contract). Its model version is resolved and its configuration hash checked.
   Its forecasts' provenance is the manifest's claim (``daily`` → ``live``), unless
   fafnir says otherwise for that run (``provenance_of``: fafnir's loader decides
   provenance, fafnir ADR 0040 §4).
2. **Origin months.** Accuracy is stored per month of origin (§9.7), and fafnir replaces
   a row by its key, so a month is scored only whole: every session of the month from
   the model's first origin up to the session before the as-of must be an origin of a
   given run, or the run refuses (exit 3) and names the missing ones. A session with
   two runs of one provenance refuses too: the run to score is fafnir's choice.
3. **Forecasts.** On daily origins, the horizons a series serves up to 63 sessions that
   the daily state determines: EWMA, GARCH-t and GJR-skew-t at 1, 5, 10, 21 and 63
   (σ²_{t+k|t} by :func:`norn.volatility.garch.fitted_session_variances`, from the state and
   the parameters of the refit the row names, ``__refit``, found in any given run of the
   model; a row served from the EWMA state, φ = 1); HAR at 1, 5 and 21 from its stored
   values, split evenly over the window's sessions (V^c = n_c V_HAR(h)/h, §9.1); and
   one-session VaR at 95% and 99% for every family but HAR, the loss about the
   risk-free return −q_a σ_{t+1|t}, q_a the fit's (Normal for EWMA and for every
   fallback row, §6.11). Forecasts whose target has not matured as of the as-of are left
   for a later run and counted (``not_matured``), never read (invariant 9).
4. **Targets** for every forecast that has matured (:func:`norn.realized.realized_targets`),
   with the pending rule.
5. **Slices** (§9.7, :mod:`norn.slices`). Each forecast is sliced by its row's
   ``input_dq`` and fallback, and by its security's size bucket and liquidity quintile
   at the review its origin follows. With a market history (``market_history``) it is
   also sliced by the regime of its origin; without one the run says it made none.
6. **Artifacts.** Every one states the run's ``purpose`` (``score``, or
   ``rescore_pending`` when fafnir asks for it because pending targets resolved). The
   targets go to a realized-set artifact (model null:
   ``security_target``, and ``pending_target`` when a target is pending). Each model's
   accuracy (``accuracy``: :func:`norn.evaluation.model.variance_accuracy` and
   :func:`~norn.evaluation.model.var_accuracy`) and its whole-run statistics, judged
   under the diagnostics configuration (``diagnostic``, scope ``evaluation``), go to an
   artifact of that model. Each names the runs it scored as ``norn_run`` inputs (run
   id, manifest sha256, model and provenance), beside every read's lineage.

The run id names every input, so the same as-of over the same runs and data is the same
run: it is written once (idempotent, ADR 0009 decision 5). A pending target is examined
again by every later run that is given its forecast; once fu's return is loaded the
read's lineage changes, and so does the run.

Not scored yet, and stated in every score artifact's limitations: horizons above 63
sessions and HAR's month-end horizons (they need the blend's state from the month-end,
§6.6), the ten-day VaR and ES, aggregates, and the returns and CMA families (§9.5,
§9.6); a run of those is refused (A8-6, norn#88). The whole-period comparison a
promotion rests on is :func:`norn.report.report`'s (A8-5).

**``norn diagnose``** (:func:`diagnose`) judges one artifact's statistics against
thresholds: the ``diagnostic`` rows it stores, and for a volatility model run, the
statistics its own files give: across fits, from ``security_param`` (scope ``fit``; the
residual tests need the fit window's returns, which the artifact does not hold, so they
are null here), and ``fallback_share`` per series from ``security_state`` (scope
``output``). It writes nothing. It judges under the configuration the run recorded, or
under ``DIAGNOSTICS_V1`` for a run that recorded none (a compute run, until compute
runs store their fit diagnostics), or under ``--diagnostics FILE``. Any breach exits 5
with the breaches listed.
"""

from __future__ import annotations

import json
import math
import socket
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray

from norn import library as L
from norn import slices as SL
from norn._planned import planned
from norn.artifacts import writer as WR
from norn.artifacts.datasets import PARAM_COLUMNS, fixed_schema
from norn.artifacts.manifest import (
    PURPOSES,
    Counts,
    Limitation,
    ModelRef,
    RunInfo,
    RunType,
    code_block,
)
from norn.data import READ_BATCH_SIZE, Source, batches
from norn.errors import InputError, ThresholdBreach, UsageError
from norn.evaluation import model as M
from norn.model import ModelVersion, WalkForwardConfig, resolve_model
from norn.realized import TargetReader, Targets
from norn.reproduce import read_original
from norn.run import SourceFactory, derive_run_id, release, unique_lineage, with_run_id
from norn.volatility.garch import fitted_session_variances

#: The largest horizon a score run derives from the daily state (methodology §6.5: the
#: exact term structure; above it the blend needs the month-end's state).
MAX_SCORED_HORIZON = 63
#: HAR's horizons stored in the daily state (``security_state``).
HAR_DAILY = {1: "__var_h1", 5: "__var_h5", 21: "__var_h21"}
#: The VaR tails scored at one session, with the parameter column of each quantile.
VAR_TAILS = {0.05: "z_q95", 0.01: "z_q99"}
GARCH_FAMILIES = ("garch_t", "gjr_skewt")
SCORED_METHODS = ("ewma", *GARCH_FAMILIES, "har_rv")
#: The manifest input that names a run a score run scored.
NORN_RUN = "norn_run"

LIMIT_NOT_SCORED = Limitation(
    "scoring_partial",
    "Scored: daily-origin variance forecasts up to 63 sessions (HAR at 1, 5 and 21) and "
    "one-session VaR. Not scored yet: horizons above 63 sessions and HAR's month-end "
    "horizons, the ten-day VaR, ES, aggregates, returns and CMAs (A8-6, norn#88).",
)
LIMIT_NO_REGIMES = Limitation(
    "regimes_not_sliced",
    "No regime slices: a regime ranks an origin's market volatility against its whole "
    "history, and no market history was given (--market-history; norn market-history "
    "makes it).",
)
LIMIT_FIT_RESIDUALS = Limitation(
    "fit_residual_tests_absent",
    "Fit diagnostics from an artifact's parameters: the residual tests (Ljung-Box, "
    "ARCH-LM, Engle-Ng, KS) need the fit window's returns and are null.",
)


# ---------------------------------------------------------------------------------------
# Reading a run
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredRun:
    """A model's run read back from its artifact: one a score run scores, or one
    ``us_ret_v1``'s run takes its inputs from (:mod:`norn.ret_run`)."""

    path: Path
    manifest: Mapping[str, Any]
    model: ModelVersion
    provenance: str
    manifest_sha256: str

    @property
    def run_id(self) -> str:
        return str(self.manifest["run_id"])

    def origins(self) -> list[date]:
        return [date.fromisoformat(d) for d in self.manifest["origins"]["dates"]]

    def dataset(
        self,
        name: str,
        within: tuple[date, date] | None = None,
        columns: Sequence[str] | None = None,
        where: Sequence[tuple[str, str, Any]] | None = None,
    ) -> pa.Table | None:
        """Every file of ``name`` the manifest lists, as one table, or None. ``within``
        (first, last origin) reads only the files whose dates meet it, and only their
        rows of those origins; ``columns``, only those columns; ``where``, only the rows
        that meet every one of its conditions."""
        parts = []
        wanted = None if columns is None else list(columns)
        for e in self.manifest["outputs"]:
            if e["dataset"] != name:
                continue
            if within is None:
                rows = None if where is None else list(where)
                parts.append(pq.read_table(self.path / e["path"], columns=wanted, filters=rows))
                continue
            if e["date_to"] < within[0].isoformat() or e["date_from"] > within[1].isoformat():
                continue
            parts.append(
                pq.read_table(
                    self.path / e["path"],
                    columns=wanted,
                    filters=[
                        ("origin_date", ">=", within[0]),
                        ("origin_date", "<=", within[1]),
                        *(where or ()),
                    ],
                )
            )
        return pa.concat_tables(parts) if parts else None

    def input_block(self) -> dict[str, Any]:
        m = self.manifest["model"]
        return {
            "read": NORN_RUN,
            "run_id": self.run_id,
            "manifest_sha256": self.manifest_sha256,
            "model": {
                "name": m["name"],
                "version": m["version"],
                "config_hash": m["config_hash"],
            },
            "provenance": self.provenance,
        }


def _resolve(
    named: Mapping[str, Any], models: Mapping[str, ModelVersion], flag: str = "--model-file"
) -> ModelVersion:
    spec = f"{named['name']}@{named['version']}"
    model = models.get(spec)
    if model is None:
        try:
            model = resolve_model(spec)
        except InputError as exc:
            raise InputError(
                f"{exc.message}: a version norn model new made is given with {flag}",
                **exc.context,
            ) from exc
    if model.computed_hash() != named["config_hash"]:
        raise InputError(
            f"{spec} hashes to {model.computed_hash()}; the run was made with "
            f"{named['config_hash']}: it is not the configuration the run used",
            model=spec,
        )
    return model


def open_run(
    path: Path,
    models: Mapping[str, ModelVersion] | None = None,
    provenance_of: Mapping[str, str] | None = None,
    *,
    flag: str = "--model-file",
) -> ScoredRun:
    """A model run's artifact, of any family, checked against its manifest and its
    model's configuration (exit 3 otherwise). ``flag`` is the option that names a
    version's file, for the refusal."""
    manifest_path = Path(path) / "manifest.json"
    manifest = read_original(manifest_path)
    named = manifest["model"]
    if named is None:
        raise InputError(f"{path}: the realized set has no forecasts", path=str(path))
    model = _resolve(named, models or {}, flag)
    claim = str(manifest["provenance"])
    given = (provenance_of or {}).get(str(manifest["run_id"]), claim)
    if given not in M.PROVENANCES:
        raise InputError(f"run {manifest['run_id']}: provenance is live or backfilled: {given!r}")
    return ScoredRun(
        Path(path),
        manifest,
        model,
        given,
        WR.sha256_file(manifest_path),
    )


def read_run(
    path: Path,
    models: Mapping[str, ModelVersion] | None = None,
    provenance_of: Mapping[str, str] | None = None,
) -> ScoredRun:
    """A run a score run scores: :func:`open_run`, of a family and series it can score."""
    run = open_run(path, models, provenance_of)
    if run.model.model_family != "volatility":
        planned("VM-A8", f"Scoring a {run.model.model_family} model's run", 88)
    for s in run.model.series:
        d = L.definition_of(run.model, s.code)
        if d.level != M.LEVEL_SECURITY or d.method not in SCORED_METHODS:
            planned("VM-A8", f"Scoring {d.level} series of method {d.method}", 88)
    return run


# ---------------------------------------------------------------------------------------
# Forecasts from the stored state
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Forecasts:
    """A model's forecasts in the evaluation layer's tables, with what was left out."""

    variance: pa.Table
    var: pa.Table
    not_matured: int = 0


_COMMON = [
    ("series_code", pa.string()),
    ("level", pa.string()),
    ("entity_code", pa.string()),
    ("security_id", pa.int64()),
    ("origin_date", pa.date32()),
    ("provenance", pa.string()),
    ("input_dq", pa.bool_()),
    ("fallback", pa.bool_()),
]
_VARIANCE_SCHEMA = pa.schema(
    [
        *_COMMON,
        ("horizon_sessions", pa.int32()),
        ("session_variance", pa.list_(pa.float64())),
    ]
)
_VAR_SCHEMA = pa.schema([*_COMMON, ("tail", pa.float64()), ("var", pa.float64())])

#: Φ⁻¹(a), the Normal quantiles (§6.11), to double precision.
_NORMAL_Q = {0.05: -1.6448536269514722, 0.01: -2.3263478740408408}

FloatArray = NDArray[np.float64]


def _horizons(model: ModelVersion, code: str) -> tuple[int, ...]:
    d = L.definition_of(model, code)
    if d.method == "har_rv":
        return tuple(h for h in d.horizons if h in HAR_DAILY)
    return tuple(h for h in d.horizons if h <= MAX_SCORED_HORIZON)


def _floats(table: pa.Table, column: str) -> FloatArray:
    """A column as float64, NaN where null."""
    c = pc.fill_null(table[column].cast(pa.float64()), math.nan)
    return np.asarray(c.to_numpy(), dtype=np.float64)


def _day_numbers(column: pa.ChunkedArray) -> NDArray[np.int64]:
    """Dates in days since 1970, −1 where null."""
    return np.asarray(pc.fill_null(column.cast(pa.int32()), -1).to_numpy(), dtype=np.int64)


@dataclass(frozen=True)
class _Fits:
    """One series' fits, sorted by (security, training_end)."""

    key: NDArray[np.int64]
    phi: FloatArray
    omega: FloatArray
    quantile: Mapping[float, FloatArray]

    @staticmethod
    def of(params: pa.Table | None, code: str) -> _Fits:
        if params is None:
            none = np.zeros(0)
            return _Fits(none.astype(np.int64), none, none, dict.fromkeys(VAR_TAILS, none))
        t = params.filter(pc.equal(params["series_code"], code))
        key = (t["security_id"].to_numpy().astype(np.int64) << 16) | _day_numbers(t["training_end"])
        # A refit found in two runs: the last run's, as the runs are given.
        key, last = np.unique(key[::-1], return_index=True)
        t = t.take(pa.array(t.num_rows - 1 - last))
        gamma = np.nan_to_num(_floats(t, "gamma"))
        kappa = _floats(t, "kappa")
        return _Fits(
            key,
            _floats(t, "alpha") + _floats(t, "beta") + gamma * kappa,
            _floats(t, "omega"),
            {a: _floats(t, column) for a, column in VAR_TAILS.items()},
        )

    def find(self, key: NDArray[np.int64]) -> NDArray[np.int64]:
        """Each key's place, −1 where there is no such fit."""
        if self.key.size == 0:
            return np.full(key.size, -1, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.key, key), self.key.size - 1)
        return np.where(self.key[at] == key, at, -1)


class ModelOrigins:
    """What a model's runs hold for a set of origins (a month's, as a score run takes
    them): the state rows and the fits they name, read once; :meth:`forecasts` makes the
    forecasts of some of the securities, so that a month of every security is never held
    as forecasts at once (docs/performance-budgets.md)."""

    def __init__(
        self,
        runs: Sequence[ScoredRun],
        origins: set[date],
        params_from: Sequence[ScoredRun] | None = None,
    ) -> None:
        """``params_from`` are the runs whose ``security_param`` the rows' refits are
        found in (default ``runs``)."""
        if not runs:
            raise InputError("no run to score")
        self.model = runs[0].model
        self._parts: list[tuple[ScoredRun, pa.Table]] = []
        if not origins:
            return
        days = pa.array(sorted(origins), pa.date32())
        columns = ["security_id", "origin_date", "input_dq"]
        self._series = [(s.code, L.definition_of(self.model, s.code).method)
                        for s in self.model.series]  # fmt: skip
        for code, method in self._series:
            columns += [f"{code}{c}" for c in ("__var_h1", "__refit", "__fallback")]
            if method == "har_rv":
                columns += [f"{code}__var_h5", f"{code}__var_h21"]
        refits: set[date] = set()
        for run in runs:
            state = run.dataset("security_state", (min(origins), max(origins)), columns)
            if state is None:
                continue
            state = state.filter(pc.is_in(state["origin_date"], value_set=days))
            self._parts.append((run, state))
            for code, method in self._series:
                if method in GARCH_FAMILIES:
                    refits |= set(pc.unique(state[f"{code}__refit"]).to_pylist())
        params = [
            t
            for run in (params_from if params_from is not None else runs)
            if (t := _params(run, refits - {None})) is not None
        ]
        table = pa.concat_tables(params) if params else None
        self._fits = {
            code: _Fits.of(table, code) for code, m in self._series if m in GARCH_FAMILIES
        }

    def security_ids(self) -> list[int]:
        """Every security with a row."""
        ids: set[int] = set()
        for _, state in self._parts:
            ids |= set(pc.unique(state["security_id"]).to_pylist())
        return sorted(ids)

    def forecasts(
        self, sessions: Sequence[date], as_of: date, security_ids: Sequence[int] | None = None
    ) -> Forecasts:
        """The forecasts whose target has matured as of ``as_of`` (module docstring, step
        3), of ``security_ids`` (default, every security)."""
        days = np.array(sessions, dtype="datetime64[D]").astype(np.int64)
        last = int(np.searchsorted(days, np.datetime64(as_of).astype(np.int64)))
        if last >= days.size or sessions[last] != as_of:
            raise InputError(f"the as-of {as_of} is not an XNYS session")
        variance: list[pa.Table] = []
        var: list[pa.Table] = []
        not_matured = 0
        for run, whole in self._parts:
            state = whole
            if security_ids is not None:
                state = whole.filter(
                    pc.is_in(whole["security_id"], value_set=pa.array(security_ids, pa.int64()))
                )
            for code, method in self._series:
                rows = state.filter(pc.is_valid(state[f"{code}__var_h1"]))
                if rows.num_rows == 0:
                    continue  # absent: refused or short, counted by the run that made it
                made = self._series_forecasts(run, rows, code, method, days, last)
                variance += made[0]
                var += made[1]
                not_matured += made[2]
        return Forecasts(
            pa.concat_tables(variance) if variance else _VARIANCE_SCHEMA.empty_table(),
            pa.concat_tables(var) if var else _VAR_SCHEMA.empty_table(),
            not_matured,
        )

    def _series_forecasts(
        self,
        run: ScoredRun,
        rows: pa.Table,
        code: str,
        method: str,
        days: NDArray[np.int64],
        last: int,
    ) -> tuple[list[pa.Table], list[pa.Table], int]:
        n = rows.num_rows
        origin = _day_numbers(rows["origin_date"])
        i = np.searchsorted(days, origin)
        if np.any(i >= days.size) or np.any(days[i] != origin):
            raise InputError(f"run {run.run_id}: an origin is not an XNYS session")
        v1 = _floats(rows, f"{code}__var_h1")
        fallback = pc.fill_null(rows[f"{code}__fallback"], False)
        fell = np.asarray(fallback.to_numpy(), dtype=np.bool_)
        fit = self._fit(run, rows, code, method, fell)
        base: dict[str, Any] = {
            "series_code": pa.array([code] * n, pa.string()),
            "level": pa.array([M.LEVEL_SECURITY] * n, pa.string()),
            "entity_code": pa.nulls(n, pa.string()),
            "security_id": rows["security_id"],
            "origin_date": rows["origin_date"],
            "provenance": pa.array([run.provenance] * n, pa.string()),
            "input_dq": rows["input_dq"],
            "fallback": fallback,
        }
        common = pa.table(base).select([name for name, _ in _COMMON])
        variance: list[pa.Table] = []
        var: list[pa.Table] = []
        not_matured = 0
        for h in _horizons(self.model, code):
            keep = i + h <= last
            not_matured += int(np.count_nonzero(~keep))
            if method == "har_rv":
                stored = _floats(rows, f"{code}{HAR_DAILY[h]}")
                keep &= ~np.isnan(stored)
                sv = np.repeat(stored[keep][:, None] / h, h, axis=1)
            else:
                phi, omega = np.ones(n), np.zeros(n)
                if fit is not None:
                    own = fit >= 0
                    phi[own] = self._fits[code].phi[fit[own]]
                    omega[own] = self._fits[code].omega[fit[own]]
                sv = fitted_session_variances(v1[keep], phi[keep], omega[keep], h)
            m = int(np.count_nonzero(keep))
            if m == 0:
                continue
            lists = pa.ListArray.from_arrays(
                pa.array(np.arange(m + 1, dtype=np.int32) * h), pa.array(sv.ravel())
            )
            t = common.filter(pa.array(keep))
            t = t.append_column("horizon_sessions", pa.array(np.full(m, h, dtype=np.int32)))
            variance.append(t.append_column("session_variance", lists).cast(_VARIANCE_SCHEMA))
        if method == "har_rv":
            return variance, var, not_matured
        keep = i + 1 <= last
        not_matured += len(VAR_TAILS) * int(np.count_nonzero(~keep))
        if keep.any():
            t = common.filter(pa.array(keep))
            for a in VAR_TAILS:
                q = np.full(n, _NORMAL_Q[a])
                if fit is not None:
                    own = (fit >= 0) & ~fell
                    q[own] = self._fits[code].quantile[a][fit[own]]
                tail = t.append_column("tail", pa.array(np.full(t.num_rows, a)))
                loss = pa.array((-q * np.sqrt(v1))[keep])
                var.append(tail.append_column("var", loss).cast(_VAR_SCHEMA))
        return variance, var, not_matured

    def _fit(
        self,
        run: ScoredRun,
        rows: pa.Table,
        code: str,
        method: str,
        fallback: NDArray[np.bool_],
    ) -> NDArray[np.int64] | None:
        """The place of the parameters each GARCH-family row was filtered with, −1 for a
        row served from the EWMA state; None for EWMA and HAR, which need none here."""
        if method not in GARCH_FAMILIES:
            return None
        refit = _day_numbers(rows[f"{code}__refit"])
        sid = rows["security_id"].to_numpy().astype(np.int64)
        lost = np.flatnonzero((refit < 0) & ~fallback)
        if lost.size:
            k = int(lost[0])
            raise InputError(
                f"run {run.run_id}: {code} at {rows['origin_date'][k]} for {sid[k]} has a "
                "value, no refit and no fallback"
            )
        at = np.where(refit < 0, -1, self._fits[code].find((sid << 16) | np.maximum(refit, 0)))
        absent = np.flatnonzero((refit >= 0) & (at < 0))
        if absent.size:
            k = int(absent[0])
            named = rows[f"{code}__refit"][k].as_py()
            raise InputError(
                f"run {run.run_id}: the parameters of {code}'s refit of {named} for security "
                f"{sid[k]} are in no run given; pass the run that made that refit",
                security_id=int(sid[k]),
                refit=named.isoformat(),
            )
        return at


def _params(run: ScoredRun, refits: set[date]) -> pa.Table | None:
    """The GARCH-family fits of ``run`` whose training ended on one of ``refits``."""
    if not refits:
        return None
    columns = ["security_id", "series_code", "training_end", "horizon_sessions", "omega", "alpha",
               "beta", "gamma", "kappa", *VAR_TAILS.values()]  # fmt: skip
    t = run.dataset("security_param", columns=columns, where=[("training_end", "in", refits)])
    return None if t is None else t.filter(pc.is_null(t["horizon_sessions"]))


def vol_forecasts(
    runs: Sequence[ScoredRun],
    origins: set[date],
    sessions: Sequence[date],
    as_of: date,
    params_from: Sequence[ScoredRun] | None = None,
) -> Forecasts:
    """The forecasts of ``runs`` at ``origins`` whose target has matured as of
    ``as_of`` (module docstring, step 3), of every security: :class:`ModelOrigins`."""
    return ModelOrigins(runs, origins, params_from).forecasts(sessions, as_of)


# ---------------------------------------------------------------------------------------
# A month's forecasts and targets, paired
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelMonths:
    """A model's runs and the months of origin of them to score."""

    runs: Sequence[ScoredRun]
    months: Sequence[date]
    origins: Sequence[date]  # those of the months, before the as-of

    def of(self, month: date) -> set[date]:
        return {o for o in self.origins if o.replace(day=1) == month}


@dataclass
class ScoredMonth:
    """One month of origin: each model's pairs and hits, and the targets they read, in
    the artifact's columns."""

    month: date
    variance: dict[str, M.VariancePairs] = field(default_factory=dict)
    var: dict[str, M.Hits] = field(default_factory=dict)
    targets: list[pa.Table] = field(default_factory=list)
    pending: list[pa.Table] = field(default_factory=list)
    refused: dict[str, int] = field(default_factory=dict)
    lineage: list[dict[str, Any]] = field(default_factory=list)
    not_matured: int = 0


def scored_months(
    source: Source,
    models: Mapping[str, ModelMonths],
    sessions: Sequence[date],
    as_of: date,
    batch_size: int = READ_BATCH_SIZE,
    labels: Mapping[str, M.Labels] | None = None,
) -> Iterator[ScoredMonth]:
    """Every month of origin of ``models``, in order, its forecasts paired with their
    targets (module docstring, steps 3 and 4) and labelled with each model's regime,
    size and liquidity slices. Within a month the securities are taken
    ``batch_size`` at a time: only the pairs, a few numbers a forecast, are kept."""
    position = {d: i for i, d in enumerate(sessions)}
    last = position[as_of]
    for month in sorted({m for mm in models.values() for m in mm.months}):
        out = ScoredMonth(month)
        given = {
            spec: ModelOrigins(
                [r for r in mm.runs if set(r.origins()) & mm.of(month)], mm.of(month), mm.runs
            )
            for spec, mm in models.items()
            if month in mm.months
        }
        ids = sorted({s for g in given.values() for s in g.security_ids()})
        first = min(min(mm.of(month)) for spec, mm in models.items() if spec in given)
        ends = [
            position[o] + h
            for spec in given
            for o in models[spec].of(month)
            for s in given[spec].model.series
            for h in _horizons(given[spec].model, s.code)
            if position[o] + h <= last
        ]
        reader: TargetReader | None = None
        variance: dict[str, list[M.VariancePairs]] = defaultdict(list)
        var: dict[str, list[M.Hits]] = defaultdict(list)
        for batch in batches(ids, batch_size):
            made = {spec: g.forecasts(sessions, as_of, batch) for spec, g in given.items()}
            out.not_matured += sum(f.not_matured for f in made.values())
            requests = M.requests([t for f in made.values() for t in (f.variance, f.var)])
            if not requests:
                continue
            if reader is None:
                reader = TargetReader(source, first, sessions[max(ends)], ids, as_of)
            targets = reader.targets(requests, batch_size=batch_size)
            frame = M.target_lookup(targets)
            for spec, f in made.items():
                label = (labels or {}).get(spec)
                if f.variance.num_rows:
                    variance[spec].append(M.pair_variance(f.variance, frame, label))
                if f.var.num_rows:
                    var[spec].append(M.pair_var(f.var, frame, sessions=sessions, labels=label))
            if targets.table.num_rows:
                out.targets.append(_cast("security_target", targets.artifact()))
            if targets.pending.num_rows:
                out.pending.append(targets.pending)
            for k, v in _refused(targets).items():
                out.refused[k] = out.refused.get(k, 0) + v
        if reader is not None:
            out.lineage = reader.lineage
        out.variance = {spec: M.concat(parts) for spec, parts in variance.items()}
        out.var = {spec: M.concat(parts) for spec, parts in var.items()}
        del given, reader, variance, var
        release()
        yield out


# ---------------------------------------------------------------------------------------
# A score run
# ---------------------------------------------------------------------------------------


def _months(days: Sequence[date]) -> list[date]:
    return sorted({d.replace(day=1) for d in days})


def _month_sessions(sessions: Sequence[date], month: date) -> list[date]:
    nxt = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
    return [d for d in sessions if month <= d < nxt]


def check_whole_months(
    runs: Sequence[ScoredRun],
    months: Sequence[date],
    sessions: Sequence[date],
    as_of: date,
    first_origin: date,
) -> dict[date, list[ScoredRun]]:
    """The runs that give each origin of the months scored, refusing (exit 3) a month
    that is not whole and an origin with two runs of one provenance."""
    by_origin: dict[date, list[ScoredRun]] = defaultdict(list)
    for run in runs:
        for o in run.origins():
            for other in by_origin[o]:
                if other.provenance == run.provenance:
                    raise InputError(
                        f"origin {o} is in runs {other.run_id} and {run.run_id}, both "
                        f"{run.provenance}: score the one fafnir designates",
                        origin=o.isoformat(),
                    )
            by_origin[o].append(run)
    missing: list[str] = []
    for month in months:
        for d in _month_sessions(sessions, month):
            if d < first_origin or d >= as_of:
                continue
            if d not in by_origin:
                missing.append(d.isoformat())
    if missing:
        raise InputError(
            f"a month of origin is scored whole, and {len(missing)} of its origins are in "
            f"no run given (first {missing[0]})",
            missing=missing[:20],
        )
    return by_origin


@dataclass(frozen=True)
class ScoreResult:
    """What a score run wrote, or found written before."""

    as_of: date
    targets: Mapping[str, Any] | None
    models: Sequence[Mapping[str, Any]]
    not_matured: int
    purpose: str

    def summary(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "targets": self.targets,
            "models": list(self.models),
            "not_matured": self.not_matured,
            "purpose": self.purpose,
        }


def score(
    artifacts: Sequence[Path],
    as_of: date,
    source: SourceFactory,
    out: Path,
    run_type: RunType,
    *,
    git_sha: str,
    models: Mapping[str, ModelVersion] | None = None,
    provenance_of: Mapping[str, str] | None = None,
    months: tuple[date, date] | None = None,
    config: M.DiagnosticsConfig = M.DIAGNOSTICS_V1,
    batch_size: int = READ_BATCH_SIZE,
    purpose: str = "score",
    market_history: Path | None = None,
) -> ScoreResult:
    """Score the runs ``artifacts`` as of ``as_of`` into ``out`` (module docstring).
    ``months`` (first, last; first days) limits the months of origin scored; by default
    every month of the runs' origins with a forecast matured. ``purpose`` is
    ``rescore_pending`` when fafnir asks for the run because pending targets resolved
    (fafnir ADR 0040 §8), else ``score``; the manifest states it, and it is in the run
    id. ``market_history`` is the file the regimes rank an origin against
    (:mod:`norn.slices`); without one there are no regime slices, a stated limitation."""
    if purpose not in PURPOSES:
        raise UsageError(f"a score run's purpose is one of {PURPOSES}: {purpose!r}")
    started = datetime.now(UTC)
    if not artifacts:
        raise UsageError("a score run is given at least one run (--artifact)")
    runs = [read_run(Path(a), models, provenance_of) for a in artifacts]
    by_model: dict[str, list[ScoredRun]] = defaultdict(list)
    for run in runs:
        by_model[run.model.spec].append(run)
    src = source()
    first = min(min(r.origins()) for r in runs)
    calendar = src.calendar(first - timedelta(days=14), as_of)
    sessions = sorted(
        d
        for d, is_open in zip(
            calendar.table["date"].to_pylist(), calendar.table["is_open"].to_pylist(), strict=True
        )
        if is_open
    )
    if as_of not in sessions:
        raise InputError(f"the as-of {as_of} is not an XNYS session")
    asked: dict[str, ModelMonths] = {}
    for spec, group in sorted(by_model.items()):
        config_ = group[0].model.config
        assert isinstance(config_, WalkForwardConfig)
        given = sorted({o for r in group for o in r.origins() if o < as_of})
        scored = _months(given)
        if months is not None:
            scored = [m for m in scored if months[0] <= m <= months[1]]
        if not scored:
            raise InputError(f"{spec}: no origin of the runs given has a target matured by {as_of}")
        check_whole_months(group, scored, sessions, as_of, config_.forecast_origin_start)
        asked[spec] = ModelMonths(
            group, scored, [o for o in given if o.replace(day=1) in set(scored)]
        )
    labels = {spec: make_labels(src, mm, market_history, batch_size) for spec, mm in asked.items()}
    release()
    results = {spec: _ModelScore(mm) for spec, mm in asked.items()}
    collected = ScoredMonth(as_of)  # every month's targets, for the realized set
    for month in scored_months(src, asked, sessions, as_of, batch_size, labels):
        collected.targets += month.targets
        collected.pending += month.pending
        collected.lineage += month.lineage
        collected.not_matured += month.not_matured
        for k, v in month.refused.items():
            collected.refused[k] = collected.refused.get(k, 0) + v
        for spec, pairs in month.variance.items():
            results[spec].add(pairs, month.var.get(spec))
        release()
    if not any(r.accuracy for r in results.values()):
        raise InputError(f"nothing has matured as of {as_of} in the runs given")
    reads = unique_lineage([calendar.lineage, *collected.lineage])
    refused = dict(sorted(collected.refused.items()))
    code = code_block(git_sha)
    targets_out = _write_targets(collected, reads, out, run_type, code, config, started, purpose)
    not_matured = collected.not_matured
    limits = limitations(market_history)
    del collected
    release()
    written = [
        _write_accuracy(
            r,
            refused,
            unique_lineage([*reads, *labels[spec].lineage]),
            out,
            run_type,
            code,
            config,
            started,
            purpose,
            limits,
        )
        | {"model": spec, "months": [m.isoformat()[:7] for m in r.asked.months]}
        for spec, r in results.items()
        if r.accuracy
    ]
    return ScoreResult(as_of, targets_out, written, not_matured, purpose)


def make_labels(
    source: Source,
    asked: ModelMonths,
    market_history: Path | None,
    batch_size: int = READ_BATCH_SIZE,
) -> SL.OriginSlices:
    """The slices of a model's origins (:func:`norn.slices.origin_slices`), its regimes
    from the market history at ``market_history``."""
    model = asked.runs[0].model
    history = None if market_history is None else SL.MarketHistory.read(market_history, model)
    return SL.origin_slices(source, model, asked.origins, history, batch_size=batch_size)


def limitations(market_history: Path | None) -> list[Limitation]:
    """What a score run or a report did not do."""
    return [LIMIT_NOT_SCORED, *([LIMIT_NO_REGIMES] if market_history is None else [])]


@dataclass
class _ModelScore:
    """One model's accuracy as its months are scored: the accuracy rows, the whole run's
    statistics, and the securities at each origin."""

    asked: ModelMonths
    accuracy: list[pa.Table] = field(default_factory=list)
    statistics: M.RunStatistics = field(default_factory=M.RunStatistics)
    universe: dict[date, int] = field(default_factory=dict)

    def add(self, pairs: M.VariancePairs, hits: M.Hits | None) -> None:
        model = self.asked.runs[0].model
        self.accuracy.append(
            M.variance_rows(pairs, benchmark_of=benchmarks(model), cadence="daily")
        )
        if hits is not None:
            self.accuracy.append(M.var_rows(hits))
        self.statistics.add(pairs, hits)
        self.universe.update(pairs.entities_by_origin())


def benchmarks(model: ModelVersion) -> dict[str, str]:
    """Each challenger's benchmark, of the model's own series."""
    codes = {s.code for s in model.series}
    out = {}
    for s in model.series:
        bench = L.definition_of(model, s.code).benchmark
        if bench is not None and bench in codes:
            out[s.code] = bench
    return out


def _refused(targets: Targets) -> dict[str, int]:
    out: dict[str, int] = {}
    for (measure, reason), n in targets.counts().items():
        key = f"{measure}_{reason}"
        out[key] = out.get(key, 0) + n
    return out


def _written(run_id: str, path: Path, manifest: Mapping[str, Any], made: bool) -> dict[str, Any]:
    rows: dict[str, int] = {}
    for e in manifest["outputs"]:  # a dataset has a file per year
        rows[e["dataset"]] = rows.get(e["dataset"], 0) + int(e["row_count"])
    return {
        "run_id": run_id,
        "artifact": str(path),
        "status": "written" if made else "written_before",
        "outputs": rows,
    }


def _cast(dataset: str, table: pa.Table) -> pa.Table:
    """``table`` in its dataset's types (with or without its ``run_id``): the targets are
    computed in float64 and stored in float32 (fafnir ADR 0038 §4); accuracy is computed
    from the float64 values."""
    schema = pa.schema([f for f in fixed_schema(dataset) if f.name in table.schema.names])
    return table.select(schema.names).cast(schema)


def _existing(out: Path, run_id: str) -> tuple[Path, dict[str, Any]] | None:
    final = out / run_id
    if (final / "manifest.json").is_file():
        return final, json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    return None


def _write_targets(
    scored: ScoredMonth,
    reads: Sequence[Mapping[str, Any]],
    out: Path,
    run_type: RunType,
    code: Mapping[str, str],
    config: M.DiagnosticsConfig,
    started: datetime,
    purpose: str,
) -> dict[str, Any] | None:
    """The realized-set artifact of the targets: ``security_target`` and
    ``pending_target``; None when no request has a row (every one refused)."""
    if not scored.targets:
        return None
    keys = [("security_id", "ascending"), ("origin_date", "ascending"),
            ("horizon_sessions", "ascending")]  # fmt: skip
    table = pa.concat_tables(scored.targets).sort_by(keys)
    per_origin = table.group_by("origin_date").aggregate([("security_id", "count_distinct")])
    origins = sorted(per_origin["origin_date"].to_pylist())
    sizes = per_origin["security_id_count_distinct"].to_pylist()
    run_id = derive_run_id(
        model=None,
        run_type=run_type,
        origins=origins,
        code=code,
        state=None,
        diagnostics=config.as_dict(),
        inputs=reads,
        purpose=purpose,
    )
    found = _existing(out, run_id)
    if found is not None:
        return _written(run_id, found[0], found[1], False)
    tables = {"security_target": _cast("security_target", with_run_id(table, run_id))}
    if scored.pending:
        pending = pa.concat_tables(scored.pending).sort_by(keys)
        tables["pending_target"] = _cast("pending_target", with_run_id(pending, run_id))
    counts = WR.derive_counts(tables, origins)
    artifact = WR.write_artifact(
        out,
        RunInfo(
            run_id=run_id,
            run_type=run_type,
            model=None,
            origins=tuple(origins),
            code=code,
            diagnostics=config.as_dict(),
            started_at=started,
            finished_at=max(started, datetime.now(UTC)),
            host=socket.gethostname(),
            inputs=list(reads),
            limitations=[LIMIT_NOT_SCORED],
            purpose=purpose,
        ),
        tables,
        Counts(
            universe=(min(sizes), max(sizes)),
            refused=dict(sorted(scored.refused.items())),
            pending=counts["pending"],
        ),
    )
    return _written(run_id, artifact.path, artifact.manifest, True)


def _write_accuracy(
    score_: _ModelScore,
    refused: Mapping[str, int],
    reads: Sequence[Mapping[str, Any]],
    out: Path,
    run_type: RunType,
    code: Mapping[str, str],
    config: M.DiagnosticsConfig,
    started: datetime,
    purpose: str,
    limits: Sequence[Limitation],
) -> dict[str, Any]:
    """One model's accuracy and judged evaluation statistics, as an artifact of it."""
    runs = score_.asked.runs
    named = runs[0].manifest["model"]
    ref = ModelRef(named["name"], named["version"], named["model_family"], named["config_hash"])
    accuracy = pa.concat_tables(score_.accuracy)
    diagnostic = M.judge(score_.statistics.table(), config)
    origins = sorted(score_.universe)
    inputs = [*(r.input_block() for r in sorted(runs, key=lambda r: r.run_id)), *reads]
    run_id = derive_run_id(
        model=ref,
        run_type=run_type,
        origins=origins,
        code=code,
        state=None,
        diagnostics=config.as_dict(),
        inputs=inputs,
        purpose=purpose,
    )
    found = _existing(out, run_id)
    result: dict[str, Any]
    if found is not None:
        result = _written(run_id, found[0], found[1], False)
    else:
        tables = {
            "accuracy": with_run_id(accuracy, run_id),
            "diagnostic": with_run_id(diagnostic, run_id),
        }
        artifact = WR.write_artifact(
            out,
            RunInfo(
                run_id=run_id,
                run_type=run_type,
                model=ref,
                origins=tuple(origins),
                code=code,
                diagnostics=config.as_dict(),
                started_at=started,
                finished_at=max(started, datetime.now(UTC)),
                host=socket.gethostname(),
                inputs=inputs,
                limitations=list(limits),
                purpose=purpose,
            ),
            tables,
            Counts(
                universe=(min(score_.universe.values()), max(score_.universe.values())),
                refused=refused,
            ),
        )
        result = _written(run_id, artifact.path, artifact.manifest, True)
    result["runs_scored"] = [r.run_id for r in runs]
    result["breaches"] = M.breaches(diagnostic)
    return result


# ---------------------------------------------------------------------------------------
# norn diagnose
# ---------------------------------------------------------------------------------------


def _fit_records(run: ScoredRun) -> list[M.FitRecord]:
    t = run.dataset("security_param")
    if t is None:
        return []
    out = []
    for r in t.to_pylist():
        d = L.definition_of(run.model, r["series_code"])
        out.append(
            M.FitRecord(
                series_code=r["series_code"],
                method=d.method,
                level=M.LEVEL_SECURITY,
                entity_code=None,
                security_id=int(r["security_id"]),
                refit_date=r["refit_date"],
                converged=r["converged"],
                fallback_reason=r["fallback_reason"],
                params={c: r[c] for c in PARAM_COLUMNS},
            )
        )
    return out


def _output_rows(run: ScoredRun) -> list[dict[str, Any]]:
    state = run.dataset("security_state")
    rows: list[dict[str, Any]] = []
    if state is None:
        return rows
    for s in run.model.series:
        value = state[f"{s.code}__var_h1"]
        n = len(value) - value.null_count
        served = int(
            pc.sum(
                pc.and_(pc.is_valid(value), pc.fill_null(state[f"{s.code}__fallback"], False))
            ).as_py()
            or 0
        )
        rows.append(
            {
                "series_code": s.code,
                "origin_date": None,
                "scope": "output",
                "name": "fallback_share",
                "level": M.LEVEL_SECURITY,
                "entity_code": None,
                "value": served / n if n else None,
            }
        )
    return rows


@dataclass(frozen=True)
class Diagnosis:
    """An artifact's statistics, judged."""

    run_id: str
    judged: pa.Table
    config: M.DiagnosticsConfig
    judged_under: str  # recorded | current | file
    limitations: Sequence[str]

    def breaches(self) -> list[dict[str, Any]]:
        return M.breaches(self.judged)

    def summary(self) -> dict[str, Any]:
        from norn.artifacts.manifest import diagnostics_block

        return {
            "run_id": self.run_id,
            "rows": self.judged.num_rows,
            "breaches": self.breaches(),
            "judged_under": self.judged_under,
            "diagnostics_config_hash": diagnostics_block(self.config.as_dict())["config_hash"],
            "limitations": list(self.limitations),
        }


_KEY = ("series_code", "origin_date", "scope", "name", "level", "entity_code")


def diagnose(
    artifact: Path,
    *,
    config: M.DiagnosticsConfig | None = None,
    models: Mapping[str, ModelVersion] | None = None,
) -> Diagnosis:
    """Judge an artifact's statistics (module docstring). Raises nothing on a breach:
    :func:`check` does."""
    manifest_path = Path(artifact) / "manifest.json"
    manifest = read_original(manifest_path)
    stored_rows: list[dict[str, Any]] = []
    for e in manifest["outputs"]:
        if e["dataset"] == "diagnostic":
            t = pq.read_table(Path(artifact) / e["path"])
            stored_rows += t.select(
                ["series_code", "origin_date", "scope", "name", "level", "entity_code", "value"]
            ).to_pylist()
    derived: list[dict[str, Any]] = []
    limitations: list[str] = []
    named = manifest["model"]
    if named is not None and named["model_family"] == "volatility":
        run = ScoredRun(
            Path(artifact), manifest, _resolve(named, models or {}), str(manifest["provenance"]), ""
        )
        records = _fit_records(run)
        if records:
            derived += M.fit_diagnostics(records, (config or M.DIAGNOSTICS_V1).fit).to_pylist()
            limitations.append(LIMIT_FIT_RESIDUALS.code)
        derived += _output_rows(run)
    stored_keys = {tuple(r[k] for k in _KEY) for r in stored_rows}
    rows = stored_rows + [r for r in derived if tuple(r[k] for k in _KEY) not in stored_keys]
    recorded = manifest["diagnostics"]["config"]
    if config is not None:
        under, judge_with = "file", config
    elif recorded:
        under, judge_with = (
            "recorded",
            M.diagnostics_from_dict(recorded, f"{manifest_path}: diagnostics"),
        )
    else:
        under, judge_with = "current", M.DIAGNOSTICS_V1
    table = M._diagnostic_table(rows)
    return Diagnosis(
        str(manifest["run_id"]), M.judge(table, judge_with), judge_with, under, limitations
    )


def check(diagnosis: Diagnosis) -> dict[str, Any]:
    """The diagnosis' summary, or :class:`~norn.errors.ThresholdBreach` (exit 5) with the
    breaches listed."""
    summary = diagnosis.summary()
    found = summary["breaches"]
    if found:
        raise ThresholdBreach(
            f"run {diagnosis.run_id}: {len(found)} diagnostic threshold(s) breached",
            **{k: v for k, v in summary.items()},
        )
    return summary


def load_diagnostics(path: Path) -> M.DiagnosticsConfig:
    """``--diagnostics FILE``: a configuration as the manifest records it."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"{path}: not a readable diagnostics configuration ({exc})") from exc
    return M.diagnostics_from_dict(doc, str(path))


def load_provenance(path: Path) -> dict[str, str]:
    """``--provenance FILE``: fafnir's provenance of each run, {run_id: live|backfilled}."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"{path}: not a readable provenance file ({exc})") from exc
    if not isinstance(doc, dict) or any(v not in M.PROVENANCES for v in doc.values()):
        raise InputError(f"{path}: a provenance file maps run ids to live or backfilled")
    return {str(k): str(v) for k, v in doc.items()}
