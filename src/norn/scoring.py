"""A score run and ``norn diagnose`` (A8-4, norn#34; ADR 0007; methodology §9, §10).

**A score run** (:func:`score`) scores the forecasts of the runs it is given, volatility
return or CMA models', as of a session. For a volatility model's:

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
3. **Forecasts.** On daily origins, the horizons a series serves up to 63 sessions
   (:func:`daily_horizons`): EWMA, GARCH-t and GJR-skew-t at 1, 5, 10, 21 and 63
   (σ²_{t+k|t} by :func:`norn.volatility.garch.fitted_session_variances`, from the state and
   the parameters of the refit the row names, ``__refit``, found in any given run of the
   model; a row served from the EWMA state, φ = 1); HAR at 1, 5 and 21 from its stored
   values, split evenly over the window's sessions (V^c = n_c V_HAR(h)/h, §9.1). On
   month-end origins alone, the horizons above 63 sessions and HAR's stored ones
   (:func:`month_end_horizons`): a challenger's capped and blended toward the V̄ of its
   origin's own refit (:func:`norn.volatility.garch.blended_session_variances`), and
   not scored where that refit gave none, as it is not served; the EWMA benchmark's
   flat; HAR's as stored. These are a track record, without a significance claim (§9.6).
   VaR and ES at 95% and 99% for every family but HAR, losses about the risk-free
   return, −q_a √V_t(h) and e_a √V_t(h), the constants the fit's (Normal for EWMA and
   for every fallback row, §6.11): one session on every origin, ten sessions on every
   tenth session from the model's first origin, so that no two windows overlap (§9.4).
   Forecasts whose target has not matured as of the as-of are left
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

**A return model's run** (§9.5) is scored the same way on its month-end origins: M̂, its
predictive standard deviation and F(h) from ``security_monthend``, against the realized
cumulative log total return (:mod:`norn.evaluation.returns`). A month of it is whole with
its month-end, and its slices are its variance model's.

**A CMA model's run** (§9.6) is scored on its month-end origins too: the annualized
return and volatility of every class and aggregate over 3, 5 and 10 years against what
the 12·Y months after the origin realized (:mod:`norn.cma_scoring`,
:mod:`norn.evaluation.track_record`), a track record with no test. Its aggregates'
variance is also scored on daily returns as a volatility model's is, against the target
aggregate, whose rows go to the realized set (``aggregate_target``). It has no regime,
size or liquidity slices.

Not scored here, and stated in every score artifact's limitations: fu's one-day risk
forecasts, which the evaluation report scores (:mod:`norn.fu_risk`), since an accuracy
row is of a registered norn series. The whole-period comparison a promotion rests on is
:func:`norn.report.report`'s (A8-5).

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

from norn import cma_scoring as CS
from norn import library as L
from norn import slices as SL
from norn._planned import planned
from norn.artifacts import writer as WR
from norn.artifacts.assemble import FALLBACK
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
from norn.evaluation import returns as RT
from norn.evaluation import track_record as TR
from norn.fu_risk import FuEvidence
from norn.model import (
    ModelVersion,
    UsCmaConfig,
    UsRetConfig,
    WalkForwardConfig,
    resolve_model,
)
from norn.realized import TargetReader, Targets, open_sessions
from norn.reproduce import read_original
from norn.run import SourceFactory, derive_run_id, release, unique_lineage, with_run_id
from norn.volatility.garch import (
    blended_session_variances,
    fitted_session_variances,
    normal_tail_constants,
)

#: The largest horizon a score run derives from the daily state (methodology §6.5: the
#: exact term structure). Above it the blend needs the month-end's V̄, and the horizon is
#: scored on month-end origins alone (§9.6).
MAX_SCORED_HORIZON = 63
#: HAR's horizons stored in the daily state (``security_state``).
HAR_DAILY = {1: "__var_h1", 5: "__var_h5", 21: "__var_h21"}
#: The VaR tails scored, with the parameter columns of each quantile and shortfall.
VAR_TAILS = {0.05: ("z_q95", "z_es95"), 0.01: ("z_q99", "z_es99")}
GARCH_FAMILIES = ("garch_t", "gjr_skewt")
SCORED_METHODS = ("ewma", *GARCH_FAMILIES, "har_rv")
RETURN_METHODS = ("shrunk_mean", "capm")
#: The manifest input that names a run a score run scored.
NORN_RUN = "norn_run"

LIMIT_NOT_SCORED = Limitation(
    "scoring_partial",
    "Scored: a volatility model's variance, VaR and ES forecasts, a return model's "
    "expected returns, and a CMA model's returns and volatilities of classes and "
    "aggregates. fu's one-day risk forecasts are scored in the evaluation report of a "
    "volatility model (norn report, methodology 9.9), not in accuracy rows, which are of "
    "a registered norn series.",
)
LIMIT_TRACK_RECORD = Limitation(
    "track_record",
    "CMAs and 3-10-year volatilities are scored on month-end vintages whose windows "
    "overlap almost entirely: errors, without a test or a claim of significance "
    "(methodology 9.6). A class's realized figures are in the accuracy rows, not in "
    "aggregate_target, whose variance is of daily returns; covariances and the "
    "reverse-optimization cross-check are not scored.",
)
LIMIT_RETURN_MEASURES = Limitation(
    "return_measures_partial",
    "The decay of the information coefficient over later windows and the Pesaran-"
    "Timmermann test (methodology 9.5) are not computed.",
)
LIMIT_ES_SIMULATION = Limitation(
    "es_p_value_simulated",
    f"The ES p-values are simulated ({M.ES_DRAWS} histories, seed {M.ES_SEED}): in a "
    "history every security of an origin takes one draw, as if the cross-section moved "
    "together, so a p-value never overstates the evidence. The VaR tests pool securities "
    "as independent, which does.",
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
    methods = {"volatility": SCORED_METHODS, "return": RETURN_METHODS}
    if is_cma(run.model):
        return run
    if run.model.model_family not in methods:
        planned("VM-A8", f"Scoring a {run.model.model_family} model's run", 88)
    for s in run.model.series:
        d = L.definition_of(run.model, s.code)
        if d.level != M.LEVEL_SECURITY or d.method not in methods[run.model.model_family]:
            planned("VM-A8", f"Scoring {d.level} series of method {d.method}", 88)
    return run


def is_return(model: ModelVersion) -> bool:
    """Whether a model's forecasts are returns, made at month-ends."""
    return model.model_family == "return"


def is_cma(model: ModelVersion) -> bool:
    """Whether a model's forecasts are CMAs and long-horizon volatilities, month-end."""
    return model.model_family == "cma"


def first_origin(model: ModelVersion) -> date:
    """The model's ``forecast_origin_start``."""
    config = model.config
    assert isinstance(config, WalkForwardConfig | UsRetConfig | UsCmaConfig)
    return config.forecast_origin_start


def return_baselines(model: ModelVersion) -> dict[str, tuple[str, ...]]:
    """What each series of a return model is compared with (§9.5): zero excess, and for
    the CAPM-implied return the model's James–Stein mean."""
    method = {s.code: L.definition_of(model, s.code).method for s in model.series}
    shrunk = tuple(c for c, m in method.items() if m == "shrunk_mean")
    return {c: (RT.ZERO_EXCESS, *(shrunk if m == "capm" else ())) for c, m in method.items()}


# ---------------------------------------------------------------------------------------
# Forecasts from the stored state
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Forecasts:
    """A model's forecasts in the evaluation layer's tables, with what was left out."""

    variance: pa.Table
    var: pa.Table
    returns: pa.Table
    not_matured: int = 0

    def tables(self) -> list[pa.Table]:
        return [t for t in (self.variance, self.var, self.returns) if t.num_rows]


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
_VAR_SCHEMA = pa.schema(
    [
        *_COMMON,
        ("horizon_sessions", pa.int32()),
        ("tail", pa.float64()),
        ("var", pa.float64()),
        ("es", pa.float64()),
        ("nu", pa.float64()),
        ("skew_lambda", pa.float64()),
    ]
)

_RETURN_SCHEMA = pa.schema(
    [
        *_COMMON,
        ("horizon_sessions", pa.int32()),
        ("expected", pa.float64()),
        ("sd", pa.float64()),
        ("zero", pa.float64()),
    ]
)

_N = normal_tail_constants(tuple(VAR_TAILS))
#: The Normal's quantile and shortfall at each tail (§6.11).
_NORMAL = {a: (_N.quantile(a), _N.shortfall(a)) for a in VAR_TAILS}

FloatArray = NDArray[np.float64]


def daily_horizons(model: ModelVersion, code: str) -> tuple[int, ...]:
    """The horizons of a series scored on every daily origin."""
    d = L.definition_of(model, code)
    if d.method == "har_rv":
        return tuple(h for h in d.horizons if h in HAR_DAILY)
    return tuple(h for h in d.horizons if h <= MAX_SCORED_HORIZON)


def month_end_horizons(model: ModelVersion, code: str) -> tuple[int, ...]:
    """The horizons of a series scored on month-end origins alone: those above 63
    sessions, whose blend rests on the month-end's V̄, and HAR's stored ones."""
    daily = daily_horizons(model, code)
    return tuple(h for h in L.definition_of(model, code).horizons if h not in daily)


def track_record(model: ModelVersion) -> frozenset[tuple[str, int]]:
    """The (series, horizon) pairs reported without a significance claim (§9.6)."""
    return frozenset((s.code, h) for s in model.series for h in month_end_horizons(model, s.code))


def var_horizons(model: ModelVersion) -> tuple[int, ...]:
    """The horizons of VaR and ES (``var_horizons``, §6.11)."""
    config = model.config
    assert isinstance(config, WalkForwardConfig)
    return config.garch.var_horizons


def is_month_end(sessions: Sequence[date], i: int) -> bool:
    """Whether session ``i`` is its month's last, by a calendar read past it."""
    return i + 1 < len(sessions) and sessions[i + 1].month != sessions[i].month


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
    shortfall: Mapping[float, FloatArray]
    nu: FloatArray
    skew: FloatArray

    @staticmethod
    def of(params: pa.Table | None, code: str) -> _Fits:
        if params is None:
            none = np.zeros(0)
            tails = dict.fromkeys(VAR_TAILS, none)
            return _Fits(none.astype(np.int64), none, none, tails, tails, none, none)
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
            {a: _floats(t, q) for a, (q, _) in VAR_TAILS.items()},
            {a: _floats(t, e) for a, (_, e) in VAR_TAILS.items()},
            _floats(t, "nu"),
            np.nan_to_num(_floats(t, "skew_lambda")),
        )

    def find(self, key: NDArray[np.int64]) -> NDArray[np.int64]:
        """Each key's place, −1 where there is no such fit."""
        if self.key.size == 0:
            return np.full(key.size, -1, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.key, key), self.key.size - 1)
        return np.where(self.key[at] == key, at, -1)


def _positions(run: ScoredRun, rows: pa.Table, days: NDArray[np.int64]) -> NDArray[np.int64]:
    """The place of each row's origin among the sessions ``days``."""
    origin = _day_numbers(rows["origin_date"])
    i = np.searchsorted(days, origin)
    if np.any(i >= days.size) or np.any(days[np.minimum(i, days.size - 1)] != origin):
        raise InputError(f"run {run.run_id}: an origin is not an XNYS session")
    return np.asarray(i, dtype=np.int64)


def _month_ends(days: NDArray[np.int64]) -> NDArray[np.bool_]:
    """Whether each session is its month's last; the last session's month is not known to
    have ended."""
    month = days.astype("datetime64[D]").astype("datetime64[M]")
    return np.append(month[1:] != month[:-1], False)


def _common(run: ScoredRun, code: str, rows: pa.Table, fallback: pa.ChunkedArray) -> pa.Table:
    """The columns of every forecast table, of ``rows``."""
    n = rows.num_rows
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
    return pa.table(base).select([name for name, _ in _COMMON])


@dataclass(frozen=True)
class _Stored:
    """One run's rows of the origins asked: the daily state, HAR's month-end horizons
    and the month-end refits' V̄."""

    run: ScoredRun
    state: pa.Table
    monthend: pa.Table | None
    anchors: pa.Table | None

    def of(self, security_ids: Sequence[int]) -> _Stored:
        ids = pa.array(security_ids, pa.int64())

        def some(t: pa.Table) -> pa.Table:
            return t.filter(pc.is_in(t["security_id"], value_set=ids))

        return _Stored(
            self.run,
            some(self.state),
            None if self.monthend is None else some(self.monthend),
            None if self.anchors is None else some(self.anchors),
        )

    def stored(self, code: str, horizons: Sequence[int]) -> Iterator[tuple[int, pa.Table]]:
        """HAR's rows with a value at each month-end horizon."""
        if self.monthend is None:
            return
        t = self.monthend
        mine = t.filter(pc.and_(pc.equal(t["series_code"], code), pc.is_valid(t["variance"])))
        for h in horizons:
            rows = mine.filter(pc.equal(mine["horizon_sessions"], h))
            if rows.num_rows:
                yield h, rows

    def anchors_of(self, code: str, rows: pa.Table, month_end: NDArray[np.bool_]) -> FloatArray:
        """V̄ of each month-end row of the state, from its own origin's refit; NaN where
        the refit refused it, and off the month-ends. A month-end refits every security,
        so a row without a refit is refused."""
        out = np.full(rows.num_rows, math.nan)
        at = np.flatnonzero(month_end)
        sid = rows["security_id"].to_numpy().astype(np.int64)[at]
        key = (sid << 16) | _day_numbers(rows["origin_date"])[at]
        found = np.zeros(at.size, dtype=np.bool_)
        if self.anchors is not None:
            t = self.anchors.filter(pc.equal(self.anchors["series_code"], code))
            theirs = t["security_id"].to_numpy().astype(np.int64) << 16
            theirs = theirs | _day_numbers(t["refit_date"])
            order = np.argsort(theirs)
            if order.size:
                j = np.minimum(np.searchsorted(theirs[order], key), order.size - 1)
                found = theirs[order][j] == key
                values = _floats(t, "long_run_var_shrunk")[order][j]
                out[at[found]] = values[found]
        if not found.all():
            k = int(np.flatnonzero(~found)[0])
            raise InputError(
                f"run {self.run.run_id} has no refit of {code} for security {sid[k]} on "
                f"{rows['origin_date'][int(at[k])]}, a month-end, where every security is "
                "refitted",
                security_id=int(sid[k]),
            )
        return out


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
        self._parts: list[_Stored] = []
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
            self._parts.append(_Stored(run, state, *self._month_end(run, origins, days)))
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

    def _month_end(
        self, run: ScoredRun, origins: set[date], days: pa.Array
    ) -> tuple[pa.Table | None, pa.Table | None]:
        """What the month-end origins of a run hold beside the state: HAR's stored
        horizons (``security_monthend``), and each refit's V̄ (``security_param``,
        accepted or not), which the refit of the origin itself gives (§6.6, §6.10)."""
        har = [code for code, method in self._series if method == "har_rv"]
        garch = [code for code, method in self._series if method in GARCH_FAMILIES]
        columns = ["security_id", "origin_date", "series_code", "horizon_sessions", "variance",
                   "flags", "input_dq"]  # fmt: skip
        stored = run.dataset("security_monthend", (min(origins), max(origins)), columns)
        if stored is not None:
            stored = stored.filter(
                pc.and_(
                    pc.is_in(stored["origin_date"], value_set=days),
                    pc.is_in(stored["series_code"], value_set=pa.array(har, pa.string())),
                )
            )
        columns = ["security_id", "series_code", "refit_date", "horizon_sessions",
                   "long_run_var_shrunk"]  # fmt: skip
        where = [("refit_date", "in", origins), ("series_code", "in", garch)]
        anchors = run.dataset("security_param", columns=columns, where=where) if garch else None
        if anchors is not None:
            anchors = anchors.filter(pc.is_null(anchors["horizon_sessions"]))
        return stored, anchors

    def security_ids(self) -> list[int]:
        """Every security with a row."""
        ids: set[int] = set()
        for part in self._parts:
            ids |= set(pc.unique(part.state["security_id"]).to_pylist())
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
        config = self.model.config
        assert isinstance(config, WalkForwardConfig)
        start = np.datetime64(config.forecast_origin_start).astype(np.int64)
        if days[0] > start:
            raise InputError(
                f"the sessions given start on {sessions[0]}, after the model's first origin: "
                "the ten-day VaR's origins are counted from it"
            )
        grid = int(np.searchsorted(days, start))
        variance: list[pa.Table] = []
        var: list[pa.Table] = []
        not_matured = 0
        for whole in self._parts:
            part = whole if security_ids is None else whole.of(security_ids)
            state = part.state
            for code, method in self._series:
                rows = state.filter(pc.is_valid(state[f"{code}__var_h1"]))
                if rows.num_rows == 0:
                    continue  # absent: refused or short, counted by the run that made it
                made = self._series_forecasts(part, rows, code, method, days, last, grid)
                variance += made[0]
                var += made[1]
                not_matured += made[2]
        return Forecasts(
            pa.concat_tables(variance) if variance else _VARIANCE_SCHEMA.empty_table(),
            pa.concat_tables(var) if var else _VAR_SCHEMA.empty_table(),
            _RETURN_SCHEMA.empty_table(),
            not_matured,
        )

    def _series_forecasts(
        self,
        part: _Stored,
        rows: pa.Table,
        code: str,
        method: str,
        days: NDArray[np.int64],
        last: int,
        grid: int,
    ) -> tuple[list[pa.Table], list[pa.Table], int]:
        """One series' forecasts of one run: the variance and the VaR tables, and how
        many have not matured. ``grid`` is the place of the model's first origin among
        the sessions, from which the ten-day origins are counted."""
        run, n = part.run, rows.num_rows
        i = _positions(run, rows, days)
        v1 = _floats(rows, f"{code}__var_h1")
        fallback = pc.fill_null(rows[f"{code}__fallback"], False)
        fell = np.asarray(fallback.to_numpy(), dtype=np.bool_)
        fit = self._fit(run, rows, code, method, fell)
        common = _common(run, code, rows, fallback)
        month_end = _month_ends(days)[i]
        variance: list[pa.Table] = []
        not_matured = 0

        def matured(table: pa.Table, keep: NDArray[np.bool_], h: int) -> pa.Table:
            t = table.filter(pa.array(keep))
            return t.append_column("horizon_sessions", pa.array(np.full(t.num_rows, h, np.int32)))

        def add(table: pa.Table, keep: NDArray[np.bool_], h: int, sv: FloatArray) -> None:
            lists = pa.ListArray.from_arrays(
                pa.array(np.arange(sv.shape[0] + 1, dtype=np.int32) * h), pa.array(sv.ravel())
            )
            t = matured(table, keep, h).append_column("session_variance", lists)
            variance.append(t.cast(_VARIANCE_SCHEMA))

        phi, omega = np.ones(n), np.zeros(n)
        if fit is not None:
            own = fit >= 0
            phi[own] = self._fits[code].phi[fit[own]]
            omega[own] = self._fits[code].omega[fit[own]]
        for h in daily_horizons(self.model, code):
            keep = i + h <= last
            not_matured += int(np.count_nonzero(~keep))
            if method == "har_rv":
                stored = _floats(rows, f"{code}{HAR_DAILY[h]}")
                keep &= ~np.isnan(stored)
                sv = np.repeat(stored[keep][:, None] / h, h, axis=1)
            else:
                sv = fitted_session_variances(v1[keep], phi[keep], omega[keep], h)
            if keep.any():
                add(common, keep, h, sv)
        above = month_end_horizons(self.model, code)
        if method == "har_rv":
            for h, stored_rows in part.stored(code, above):
                k = _positions(run, stored_rows, days)
                keep = k + h <= last
                not_matured += int(np.count_nonzero(~keep))
                if keep.any():
                    fell_back = pc.not_equal(pc.bit_wise_and(stored_rows["flags"], FALLBACK), 0)
                    v = _floats(stored_rows, "variance")[keep]
                    sv = np.repeat(v[:, None] / h, h, axis=1)
                    add(_common(run, code, stored_rows, fell_back), keep, h, sv)
            return variance, [], not_matured
        if month_end.any() and above:
            config = self.model.config
            assert isinstance(config, WalkForwardConfig)
            anchor = part.anchors_of(code, rows, month_end) if fit is not None else None
            for h in above:
                keep = month_end & (i + h <= last)
                not_matured += int(np.count_nonzero(month_end & ~keep))
                if anchor is None:  # the EWMA benchmark: never capped or blended (§6.2)
                    sv = fitted_session_variances(v1[keep], phi[keep], omega[keep], h)
                else:  # without a V̄ the horizon is not served (§6.10), so not scored
                    keep &= ~np.isnan(anchor)
                    sv = blended_session_variances(
                        v1[keep], phi[keep], omega[keep], h, anchor[keep], config.garch
                    )
                if keep.any():
                    add(common, keep, h, sv)
        var: list[pa.Table] = []
        for h in var_horizons(self.model):
            on = (i - grid) % h == 0  # windows that do not overlap (§9.4)
            keep = on & (i + h <= last)
            not_matured += len(VAR_TAILS) * int(np.count_nonzero(on & ~keep))
            if not keep.any():
                continue
            t = matured(common, keep, h)
            total = fitted_session_variances(v1[keep], phi[keep], omega[keep], h).sum(axis=1)
            for a, normal in _NORMAL.items():
                q, e, nu, skew = (np.full(n, x) for x in (*normal, math.nan, math.nan))
                if fit is not None:
                    own = (fit >= 0) & ~fell
                    fits, at = self._fits[code], fit[own]
                    q[own], e[own] = fits.quantile[a][at], fits.shortfall[a][at]
                    nu[own], skew[own] = fits.nu[at], fits.skew[at]
                values = {
                    "tail": np.full(t.num_rows, a),
                    "var": -q[keep] * np.sqrt(total),
                    "es": e[keep] * np.sqrt(total),
                    "nu": nu[keep],
                    "skew_lambda": skew[keep],
                }
                made = t
                for name, value in values.items():
                    made = made.append_column(name, pa.array(value, from_pandas=True))
                var.append(made.cast(_VAR_SCHEMA))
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


class ReturnOrigins:
    """What a return model's runs hold for a set of month-end origins, as
    :class:`ModelOrigins` holds a volatility model's: the rows of ``security_monthend``,
    M̂ = ``exp_log_return``, its sd and F(h) = ``rf_component`` (§7.6)."""

    def __init__(self, runs: Sequence[ScoredRun], origins: set[date]) -> None:
        if not runs:
            raise InputError("no run to score")
        self.model = runs[0].model
        self._parts: list[tuple[ScoredRun, pa.Table]] = []
        if not origins:
            return
        columns = ["security_id", "origin_date", "series_code", "horizon_sessions",
                   "exp_log_return", "pred_sd", "rf_component", "flags", "input_dq"]  # fmt: skip
        days = pa.array(sorted(origins), pa.date32())
        for run in runs:
            rows = run.dataset("security_monthend", (min(origins), max(origins)), columns)
            if rows is None:
                continue
            self._parts.append((run, rows.filter(pc.is_in(rows["origin_date"], value_set=days))))

    def security_ids(self) -> list[int]:
        """Every security with a row."""
        return sorted({s for _, t in self._parts for s in pc.unique(t["security_id"]).to_pylist()})

    def forecasts(
        self, sessions: Sequence[date], as_of: date, security_ids: Sequence[int] | None = None
    ) -> Forecasts:
        """As :meth:`ModelOrigins.forecasts`."""
        days = np.array(sessions, dtype="datetime64[D]").astype(np.int64)
        last = sessions.index(as_of)
        made: list[pa.Table] = []
        not_matured = 0
        for run, whole in self._parts:
            rows = whole
            if security_ids is not None:
                ids = pa.array(security_ids, pa.int64())
                rows = whole.filter(pc.is_in(whole["security_id"], value_set=ids))
            h = rows["horizon_sessions"].to_numpy().astype(np.int64)
            keep = _positions(run, rows, days) + h <= last
            not_matured += int(np.count_nonzero(~keep))
            rows = rows.filter(pa.array(keep))
            fell = pc.not_equal(pc.bit_wise_and(rows["flags"], FALLBACK), 0)
            for s in self.model.series:
                mine = pc.equal(rows["series_code"], s.code)
                t = rows.filter(mine)
                if t.num_rows == 0:
                    continue
                table = _common(run, s.code, t, fell.filter(mine))
                for name, column in (
                    ("horizon_sessions", "horizon_sessions"),
                    ("expected", "exp_log_return"),
                    ("sd", "pred_sd"),
                    ("zero", "rf_component"),
                ):
                    table = table.append_column(name, t[column])
                made.append(table.cast(_RETURN_SCHEMA))
        return Forecasts(
            _VARIANCE_SCHEMA.empty_table(),
            _VAR_SCHEMA.empty_table(),
            pa.concat_tables(made) if made else _RETURN_SCHEMA.empty_table(),
            not_matured,
        )


def _params(run: ScoredRun, refits: set[date]) -> pa.Table | None:
    """The GARCH-family fits of ``run`` whose training ended on one of ``refits``."""
    if not refits:
        return None
    columns = ["security_id", "series_code", "training_end", "horizon_sessions", "omega", "alpha",
               "beta", "gamma", "kappa", "nu", "skew_lambda",
               *(c for pair in VAR_TAILS.values() for c in pair)]  # fmt: skip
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
    returns: dict[str, RT.ReturnPairs] = field(default_factory=dict)
    targets: list[pa.Table] = field(default_factory=list)
    pending: list[pa.Table] = field(default_factory=list)
    aggregate: list[pa.Table] = field(default_factory=list)
    refused: dict[str, int] = field(default_factory=dict)
    lineage: list[dict[str, Any]] = field(default_factory=list)
    not_matured: int = 0


def _reached(model: ModelVersion, month_end: bool) -> set[int]:
    """The horizons a model's forecasts of an origin are scored at."""
    out: set[int] = set()
    if is_return(model):
        return {h for s in model.series for h in L.definition_of(model, s.code).horizons}
    for s in model.series:
        out |= set(daily_horizons(model, s.code))
        if month_end:
            out |= set(month_end_horizons(model, s.code))
        if L.definition_of(model, s.code).method != "har_rv":
            out |= set(var_horizons(model))
    return out


def scored_months(
    source: Source,
    models: Mapping[str, ModelMonths],
    sessions: Sequence[date],
    as_of: date,
    batch_size: int = READ_BATCH_SIZE,
    labels: Mapping[str, M.Labels] | None = None,
    fu: FuEvidence | None = None,
) -> Iterator[ScoredMonth]:
    """Every month of origin of ``models``, in order, its forecasts paired with their
    targets (module docstring, steps 3 and 4) and labelled with each model's regime,
    size and liquidity slices. Within a month the securities are taken
    ``batch_size`` at a time: only the pairs, a few numbers a forecast, are kept. ``fu``
    takes fu's one-day risk forecasts on the same targets, for a report of one volatility
    model (:mod:`norn.fu_risk`)."""
    position = {d: i for i, d in enumerate(sessions)}
    last = position[as_of]
    for month in sorted({m for mm in models.values() for m in mm.months}):
        out = ScoredMonth(month)
        given: dict[str, ModelOrigins | ReturnOrigins] = {}
        for spec, mm in models.items():
            if month not in mm.months:
                continue
            runs = [r for r in mm.runs if set(r.origins()) & mm.of(month)]
            given[spec] = (
                ReturnOrigins(runs, mm.of(month))
                if is_return(runs[0].model)
                else ModelOrigins(runs, mm.of(month), mm.runs)
            )
        ids = sorted({s for g in given.values() for s in g.security_ids()})
        first = min(min(mm.of(month)) for spec, mm in models.items() if spec in given)
        ends = [
            position[o] + h
            for spec in given
            for o in models[spec].of(month)
            for h in _reached(given[spec].model, is_month_end(sessions, position[o]))
            if position[o] + h <= last
        ]
        reader: TargetReader | None = None
        variance: dict[str, list[M.VariancePairs]] = defaultdict(list)
        var: dict[str, list[M.Hits]] = defaultdict(list)
        returns: dict[str, list[RT.ReturnPairs]] = defaultdict(list)
        if fu is not None:
            asked = sorted({o for spec in given for o in models[spec].of(month)})
            fu.begin(source, ids, asked, sessions, as_of)
        for batch in batches(ids, batch_size):
            made = {spec: g.forecasts(sessions, as_of, batch) for spec, g in given.items()}
            out.not_matured += sum(f.not_matured for f in made.values())
            requests = M.requests([t for f in made.values() for t in f.tables()])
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
                    if fu is not None:
                        fu.add(f.variance, frame, label)
                if f.var.num_rows:
                    var[spec].append(M.pair_var(f.var, frame, sessions=sessions, labels=label))
                if f.returns.num_rows:
                    returns[spec].append(RT.pair_returns(f.returns, frame, label))
            if targets.table.num_rows:
                out.targets.append(_cast("security_target", targets.artifact()))
            if targets.pending.num_rows:
                out.pending.append(targets.pending)
            for k, v in _refused(targets).items():
                out.refused[k] = out.refused.get(k, 0) + v
        if fu is not None:
            fu.end()
        if reader is not None:
            out.lineage = reader.lineage
        out.variance = {spec: M.concat(parts) for spec, parts in variance.items()}
        out.var = {spec: M.concat(parts) for spec, parts in var.items()}
        out.returns = {spec: M.concat(parts) for spec, parts in returns.items()}
        del given, reader, variance, var, returns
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
    that is not whole and an origin with two runs of one provenance. A volatility
    model's month is whole with every session of it, a return or CMA model's with its
    month-end."""
    month_ends = is_return(runs[0].model) or is_cma(runs[0].model)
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
            if month_ends and not is_month_end(sessions, sessions.index(d)):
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
    calendar = src.calendar(calendar_start(first, runs), as_of)
    sessions = open_sessions(calendar.table)
    if as_of not in sessions:
        raise InputError(f"the as-of {as_of} is not an XNYS session")
    asked: dict[str, ModelMonths] = {}
    for spec, group in sorted(by_model.items()):
        given = sorted({o for r in group for o in r.origins() if o < as_of})
        scored = _months(given)
        if months is not None:
            scored = [m for m in scored if months[0] <= m <= months[1]]
        if not scored:
            raise InputError(f"{spec}: no origin of the runs given has a target matured by {as_of}")
        check_whole_months(group, scored, sessions, as_of, first_origin(group[0].model))
        asked[spec] = ModelMonths(
            group, scored, [o for o in given if o.replace(day=1) in set(scored)]
        )
    cmas = {spec: mm for spec, mm in asked.items() if is_cma(mm.runs[0].model)}
    of_securities = {spec: mm for spec, mm in asked.items() if spec not in cmas}
    labels = {
        spec: make_labels(src, mm, market_history, batch_size, models)
        for spec, mm in of_securities.items()
    }
    release()
    results = {spec: _ModelScore(mm) for spec, mm in asked.items()}
    collected = ScoredMonth(as_of)  # every month's targets, for the realized set
    for month in scored_months(src, of_securities, sessions, as_of, batch_size, labels):
        collected.targets += month.targets
        collected.pending += month.pending
        collected.lineage += month.lineage
        collected.not_matured += month.not_matured
        for k, v in month.refused.items():
            collected.refused[k] = collected.refused.get(k, 0) + v
        for spec, pairs in month.variance.items():
            results[spec].add(pairs, month.var.get(spec))
        for spec, made in month.returns.items():
            results[spec].add_returns(made)
        release()
    if cmas:
        long = CS.score_cma(src, cmas, as_of, batch_size)
        collected.aggregate += long.targets
        collected.lineage += long.lineage
        collected.not_matured += long.not_matured
        for k, v in long.refused.items():
            collected.refused[k] = collected.refused.get(k, 0) + v
        for spec, vintages in long.vintages.items():
            results[spec].add_vintages(vintages, long.variance.get(spec))
        del long
        release()
    if not any(r.accuracy for r in results.values()):
        raise InputError(f"nothing has matured as of {as_of} in the runs given")
    reads = unique_lineage([calendar.lineage, *collected.lineage])
    refused = dict(sorted(collected.refused.items()))
    code = code_block(git_sha)
    targets_out = _write_targets(collected, reads, out, run_type, code, config, started, purpose)
    not_matured = collected.not_matured
    del collected
    release()
    written = [
        _write_accuracy(
            r,
            refused,
            unique_lineage([*reads, *(labels[spec].lineage if spec in labels else [])]),
            out,
            run_type,
            code,
            config,
            started,
            purpose,
            limitations(r.asked.runs[0].model, market_history),
        )
        | {"model": spec, "months": [m.isoformat()[:7] for m in r.asked.months]}
        for spec, r in results.items()
        if r.accuracy
    ]
    return ScoreResult(as_of, targets_out, written, not_matured, purpose)


def calendar_start(first: date, runs: Sequence[ScoredRun]) -> date:
    """Where the calendar read starts: before the first origin scored, and no later than
    any model's first origin, from which the ten-day VaR's origins are counted."""
    return min([first, *(first_origin(r.model) for r in runs)]) - timedelta(days=14)


def make_labels(
    source: Source,
    asked: ModelMonths,
    market_history: Path | None,
    batch_size: int = READ_BATCH_SIZE,
    models: Mapping[str, ModelVersion] | None = None,
) -> SL.OriginSlices:
    """The slices of a model's origins (:func:`norn.slices.origin_slices`), its regimes
    from the market history at ``market_history``. A return model's market, size buckets
    and screen are its variance model's (§7.6), one of ``models`` or a built-in one."""
    model = asked.runs[0].model
    if isinstance(model.config, UsRetConfig):
        model = L.resolve_input(model.config.variance_model, models, flag="--model-file")
    history = None if market_history is None else SL.MarketHistory.read(market_history, model)
    return SL.origin_slices(source, model, asked.origins, history, batch_size=batch_size)


def limitations(model: ModelVersion, market_history: Path | None) -> list[Limitation]:
    """What a score run of ``model`` did not do, or did by an approximation."""
    if is_cma(model):
        return [LIMIT_NOT_SCORED, LIMIT_TRACK_RECORD]
    return [
        LIMIT_NOT_SCORED,
        *([LIMIT_NO_REGIMES] if market_history is None else []),
        LIMIT_RETURN_MEASURES if is_return(model) else LIMIT_ES_SIMULATION,
    ]


@dataclass
class _ModelScore:
    """One model's accuracy as its months are scored: the accuracy rows, the whole run's
    statistics, and the securities at each origin."""

    asked: ModelMonths
    accuracy: list[pa.Table] = field(default_factory=list)
    statistics: M.RunStatistics = field(default_factory=M.RunStatistics)
    returns: RT.ReturnLosses | None = None
    record: TR.TrackRecord | None = None
    universe: dict[date, int] = field(default_factory=dict)

    def add(self, pairs: M.VariancePairs, hits: M.Hits | None) -> None:
        model = self.asked.runs[0].model
        self.accuracy.append(
            M.variance_rows(
                pairs,
                benchmark_of=benchmarks(model),
                cadence="daily",
                track_record=track_record(model),
            )
        )
        if hits is not None:
            self.accuracy.append(M.var_rows(hits))
        self.statistics.add(pairs, hits)
        self.universe.update(pairs.entities_by_origin())

    def add_returns(self, pairs: RT.ReturnPairs) -> None:
        baselines = return_baselines(self.asked.runs[0].model)
        self.accuracy.append(RT.return_rows(pairs, baselines=baselines))
        if self.returns is None:
            self.returns = RT.ReturnLosses(baselines)
        self.returns.add(pairs)
        self.universe.update(pairs.entities_by_origin())

    def add_vintages(
        self, vintages: Sequence[TR.Vintage], variance: M.VariancePairs | None
    ) -> None:
        """A CMA model's forecasts, every month's at once."""
        self.record = TR.TrackRecord(benchmarks(self.asked.runs[0].model))
        self.record.add(vintages)
        self.accuracy.append(self.record.rows())
        if variance is not None:
            self.accuracy.append(M.variance_rows(variance, benchmark_of={}, cadence="month_end"))
            self.statistics.add(variance, None)
        self.universe.update(self.record.entities_by_origin())

    def diagnostics(self) -> pa.Table:
        """The whole run's statistics."""
        if self.record is not None:
            return pa.concat_tables([self.record.table(), self.statistics.table()])
        return (self.returns if self.returns is not None else self.statistics).table()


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


def _ordered_by(*entity: str) -> list[tuple[str, str]]:
    return [(c, "ascending") for c in (*entity, "origin_date", "horizon_sessions")]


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
    """The realized-set artifact of the targets: ``security_target``, ``pending_target``
    and ``aggregate_target``; None when no request has a row (every one refused)."""
    if not (scored.targets or scored.aggregate):
        return None
    tables: dict[str, pa.Table] = {}
    seen: list[pa.Table] = []
    if scored.targets:
        whole = pa.concat_tables(scored.targets).sort_by(_ordered_by("security_id"))
        tables["security_target"] = whole
        seen.append(whole.select(["origin_date", "security_id"]).rename_columns(["o", "e"]))
    if scored.pending:
        tables["pending_target"] = pa.concat_tables(scored.pending).sort_by(
            _ordered_by("security_id")
        )
    if scored.aggregate:
        whole = pa.concat_tables(scored.aggregate).sort_by(_ordered_by("level", "entity_code"))
        tables["aggregate_target"] = whole
        seen.append(whole.select(["origin_date", "entity_code"]).rename_columns(["o", "e"]))
    entities: dict[date, int] = defaultdict(int)
    for t in seen:
        per = t.group_by("o").aggregate([("e", "count_distinct")])
        for o, n in zip(per["o"].to_pylist(), per["e_count_distinct"].to_pylist(), strict=True):
            entities[o] += int(n)
    origins = sorted(entities)
    sizes = list(entities.values())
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
    tables = {name: _cast(name, with_run_id(t, run_id)) for name, t in tables.items()}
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
    diagnostic = M.judge(score_.diagnostics(), config)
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
