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
   (σ²_{t+k|t} by :func:`norn.volatility.garch.session_variances`, from the state and
   the parameters of the refit the row names, ``__refit``, found in any given run of the
   model; a row served from the EWMA state, φ = 1); HAR at 1, 5 and 21 from its stored
   values, split evenly over the window's sessions (V^c = n_c V_HAR(h)/h, §9.1); and
   one-session VaR at 95% and 99% for every family but HAR, the loss about the
   risk-free return −q_a σ_{t+1|t}, q_a the fit's (Normal for EWMA and for every
   fallback row, §6.11). Forecasts whose target has not matured as of the as-of are left
   for a later run and counted (``not_matured``), never read (invariant 9).
4. **Targets** for every forecast that has matured (:func:`norn.realized.realized_targets`),
   with the pending rule.
5. **Artifacts.** Every one states the run's ``purpose`` (``score``, or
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
§9.6); a run of those is refused. Regime, size and liquidity slices come later too
(A8-6, norn#88). The whole-period comparison a promotion rests on is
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from norn import library as L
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
from norn.data import READ_BATCH_SIZE
from norn.errors import InputError, ThresholdBreach, UsageError
from norn.evaluation import model as M
from norn.model import ModelVersion, WalkForwardConfig, resolve_model
from norn.realized import Targets, realized_targets
from norn.reproduce import read_original
from norn.run import SourceFactory, derive_run_id, release, unique_lineage, with_run_id
from norn.volatility.garch import session_variances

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
    "horizons, the ten-day VaR, ES, aggregates, returns and CMAs; regime, size and "
    "liquidity slices (A8-6, norn#88).",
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
    ) -> pa.Table | None:
        """Every file of ``name`` the manifest lists, as one table, or None. ``within``
        (first, last origin) reads only the files whose dates meet it, and only their
        rows of those origins; ``columns``, only those columns."""
        parts = []
        wanted = None if columns is None else list(columns)
        for e in self.manifest["outputs"]:
            if e["dataset"] != name:
                continue
            if within is None:
                parts.append(pq.read_table(self.path / e["path"], columns=wanted))
                continue
            if e["date_to"] < within[0].isoformat() or e["date_from"] > within[1].isoformat():
                continue
            parts.append(
                pq.read_table(
                    self.path / e["path"],
                    columns=wanted,
                    filters=[("origin_date", ">=", within[0]), ("origin_date", "<=", within[1])],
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


@dataclass
class Forecasts:
    """A model's forecasts in the evaluation layer's tables, with what was left out."""

    variance: list[dict[str, Any]] = field(default_factory=list)
    var: list[dict[str, Any]] = field(default_factory=list)
    not_matured: int = 0

    def tables(self) -> tuple[pa.Table, pa.Table | None]:
        variance = pa.Table.from_pylist(self.variance, schema=_VARIANCE_SCHEMA)
        var = pa.Table.from_pylist(self.var, schema=_VAR_SCHEMA) if self.var else None
        return variance, var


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


def fits(runs: Sequence[ScoredRun]) -> dict[tuple[int, str, date], dict[str, Any]]:
    """Every GARCH-family fit of the runs, by (security, series, training_end)."""
    out: dict[tuple[int, str, date], dict[str, Any]] = {}
    for run in runs:
        t = run.dataset("security_param")
        if t is None:
            continue
        t = t.filter(pc.is_null(t["horizon_sessions"]))
        for r in t.select(
            ["security_id", "series_code", "training_end", *PARAM_COLUMNS]
        ).to_pylist():
            out[(int(r["security_id"]), r["series_code"], r["training_end"])] = r
    return out


def _horizons(model: ModelVersion, code: str) -> tuple[int, ...]:
    d = L.definition_of(model, code)
    if d.method == "har_rv":
        return tuple(h for h in d.horizons if h in HAR_DAILY)
    return tuple(h for h in d.horizons if h <= MAX_SCORED_HORIZON)


def vol_forecasts(
    runs: Sequence[ScoredRun],
    origins: set[date],
    sessions: Sequence[date],
    as_of: date,
    params_from: Sequence[ScoredRun] | None = None,
    *,
    params: Mapping[tuple[int, str, date], Mapping[str, Any]] | None = None,
) -> Forecasts:
    """The forecasts of ``runs`` at ``origins`` whose target has matured as of
    ``as_of`` (module docstring, step 3). ``params_from`` are the runs whose
    ``security_param`` the rows' refits are found in (default ``runs``); ``params``,
    their fits already read (:func:`fits`), in place of it."""
    if not runs:
        raise InputError("no run to score")
    if not origins:
        return Forecasts()
    model = runs[0].model
    assert isinstance(model.config, WalkForwardConfig)
    garch = model.config.garch
    if params is None:
        params = fits(params_from if params_from is not None else runs)
    position = {d: i for i, d in enumerate(sessions)}
    last = position.get(as_of)
    if last is None:
        raise InputError(f"the as-of {as_of} is not an XNYS session")
    out = Forecasts()
    for run in runs:
        state = run.dataset("security_state", (min(origins), max(origins)))
        if state is None:
            continue
        state = state.filter(
            pc.is_in(state["origin_date"], value_set=pa.array(sorted(origins), pa.date32()))
        )
        for s in model.series:
            d = L.definition_of(model, s.code)
            horizons = _horizons(model, s.code)
            cols = [f"{s.code}{c}" for c in ("__var_h1", "__refit", "__fallback")]
            if d.method == "har_rv":
                cols += [f"{s.code}__var_h5", f"{s.code}__var_h21"]
            rows = state.select(["security_id", "origin_date", "input_dq", *cols]).to_pylist()
            for r in rows:
                v1 = r[f"{s.code}__var_h1"]
                if v1 is None:
                    continue  # absent: refused or short, counted by the run that made it
                origin = r["origin_date"]
                i = position.get(origin)
                if i is None:
                    raise InputError(f"run {run.run_id}: origin {origin} is not an XNYS session")
                sid = int(r["security_id"])
                fallback = bool(r[f"{s.code}__fallback"])
                base = {
                    "series_code": s.code,
                    "level": M.LEVEL_SECURITY,
                    "entity_code": None,
                    "security_id": sid,
                    "origin_date": origin,
                    "provenance": run.provenance,
                    "input_dq": bool(r["input_dq"]),
                    "fallback": fallback,
                }
                fit = _fit(d.method, r, s.code, sid, params, run)
                for h in horizons:
                    if i + h > last:
                        out.not_matured += 1
                        continue
                    sv = _session_variances(d.method, r, s.code, fit, h, garch)
                    if sv is None:
                        continue
                    out.variance.append({**base, "horizon_sessions": h, "session_variance": sv})
                if d.method == "har_rv":
                    continue
                if i + 1 > last:
                    out.not_matured += len(VAR_TAILS)
                    continue
                sd = math.sqrt(float(v1))
                for a, column in VAR_TAILS.items():
                    q = _NORMAL_Q[a] if fit is None or fallback else float(fit[column])
                    out.var.append({**base, "tail": a, "var": -q * sd})
    return out


def _fit(
    method: str,
    row: Mapping[str, Any],
    code: str,
    sid: int,
    params: Mapping[tuple[int, str, date], Mapping[str, Any]],
    run: ScoredRun,
) -> Mapping[str, Any] | None:
    """The parameters a GARCH-family row was filtered with, or None for a row served from
    the EWMA state (and for EWMA and HAR, which need none here)."""
    if method not in GARCH_FAMILIES:
        return None
    refit = row[f"{code}__refit"]
    if refit is None:
        if not row[f"{code}__fallback"]:
            raise InputError(
                f"run {run.run_id}: {code} at {row['origin_date']} for {sid} has a value, no "
                "refit and no fallback"
            )
        return None
    fit = params.get((sid, code, refit))
    if fit is None:
        raise InputError(
            f"run {run.run_id}: the parameters of {code}'s refit of {refit} for security "
            f"{sid} are in no run given; pass the run that made that refit",
            security_id=sid,
            refit=refit.isoformat(),
        )
    return fit


def _session_variances(
    method: str,
    row: Mapping[str, Any],
    code: str,
    fit: Mapping[str, Any] | None,
    h: int,
    garch: Any,
) -> list[float] | None:
    v1 = float(row[f"{code}__var_h1"])
    if method == "har_rv":
        value = row[f"{code}{HAR_DAILY[h]}"]
        if value is None:
            return None
        return [float(value) / h] * h
    if method == "ewma" or fit is None:
        return [v1] * h
    phi = (
        float(fit["alpha"]) + float(fit["beta"]) + float(fit["gamma"] or 0.0) * float(fit["kappa"])
    )
    bar = fit["long_run_var_shrunk"]
    out = session_variances(
        v1, phi, float(fit["omega"]), h, math.nan if bar is None else float(bar), garch
    )
    return [float(x) for x in out]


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
) -> ScoreResult:
    """Score the runs ``artifacts`` as of ``as_of`` into ``out`` (module docstring).
    ``months`` (first, last; first days) limits the months of origin scored; by default
    every month of the runs' origins with a forecast matured. ``purpose`` is
    ``rescore_pending`` when fafnir asks for the run because pending targets resolved
    (fafnir ADR 0040 §8), else ``score``; the manifest states it, and it is in the run
    id."""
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
    per_model: dict[str, tuple[list[ScoredRun], Forecasts, list[date]]] = {}
    not_matured = 0
    for spec, group in sorted(by_model.items()):
        model = group[0].model
        assert isinstance(model.config, WalkForwardConfig)
        given = sorted({o for r in group for o in r.origins() if o < as_of})
        scored_months = _months(given)
        if months is not None:
            scored_months = [m for m in scored_months if months[0] <= m <= months[1]]
        if not scored_months:
            raise InputError(f"{spec}: no origin of the runs given has a target matured by {as_of}")
        check_whole_months(
            group, scored_months, sessions, as_of, model.config.forecast_origin_start
        )
        wanted = {o for o in given if o.replace(day=1) in scored_months}
        f = vol_forecasts(group, wanted, sessions, as_of)
        not_matured += f.not_matured
        per_model[spec] = (group, f, scored_months)
    requests = sorted(
        {
            (int(r["security_id"]), r["origin_date"], int(h))
            for _, f, _ in per_model.values()
            for r, h in (
                *((r, r["horizon_sessions"]) for r in f.variance),
                *((r, 1) for r in f.var),
            )
        }
    )
    if not requests:
        raise InputError(f"nothing has matured as of {as_of} in the runs given")
    targets = realized_targets(src, requests, as_of, batch_size=batch_size)
    reads = unique_lineage([calendar.lineage, *targets.lineage])
    code = code_block(git_sha)
    targets_out = _write_targets(targets, reads, out, run_type, code, config, started, purpose)
    release()
    lookup = M.target_lookup(targets)
    written = []
    for spec, (group, f, scored_months) in per_model.items():
        written.append(
            _write_accuracy(
                group,
                f,
                lookup,
                targets,
                sessions,
                reads,
                out,
                run_type,
                code,
                config,
                started,
                purpose,
            )
            | {"model": spec, "months": [m.isoformat()[:7] for m in scored_months]}
        )
        release()
    return ScoreResult(as_of, targets_out, written, not_matured, purpose)


def _universe(days: Sequence[date], ids: Sequence[int]) -> tuple[int, int]:
    per: dict[date, set[int]] = defaultdict(set)
    for d, s in zip(days, ids, strict=True):
        per[d].add(s)
    sizes = [len(v) for v in per.values()]
    return (min(sizes), max(sizes)) if sizes else (0, 0)


def _refused(targets: Targets) -> dict[str, int]:
    out: dict[str, int] = {}
    for (measure, reason), n in targets.counts().items():
        key = f"{measure}_{reason}"
        out[key] = out.get(key, 0) + n
    return out


def _written(run_id: str, path: Path, manifest: Mapping[str, Any], made: bool) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "artifact": str(path),
        "status": "written" if made else "written_before",
        "outputs": {e["dataset"]: e["row_count"] for e in manifest["outputs"]},
    }


def _cast(dataset: str, table: pa.Table) -> pa.Table:
    """``table`` in its dataset's types: the targets are computed in float64 and stored in
    float32 (fafnir ADR 0038 §4); accuracy is computed from the float64 values."""
    return table.select(fixed_schema(dataset).names).cast(fixed_schema(dataset))


def _existing(out: Path, run_id: str) -> tuple[Path, dict[str, Any]] | None:
    final = out / run_id
    if (final / "manifest.json").is_file():
        return final, json.loads((final / "manifest.json").read_text(encoding="utf-8"))
    return None


def _write_targets(
    targets: Targets,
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
    table = targets.artifact()
    if table.num_rows == 0:
        return None
    origins = sorted(set(table["origin_date"].to_pylist()))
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
    if targets.pending.num_rows:
        tables["pending_target"] = _cast("pending_target", with_run_id(targets.pending, run_id))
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
            universe=_universe(table["origin_date"].to_pylist(), table["security_id"].to_pylist()),
            refused=_refused(targets),
            pending=counts["pending"],
        ),
    )
    return _written(run_id, artifact.path, artifact.manifest, True)


def _write_accuracy(
    runs: Sequence[ScoredRun],
    forecasts: Forecasts,
    lookup: Mapping[M.Key, M.Target],
    targets: Targets,
    sessions: Sequence[date],
    reads: Sequence[Mapping[str, Any]],
    out: Path,
    run_type: RunType,
    code: Mapping[str, str],
    config: M.DiagnosticsConfig,
    started: datetime,
    purpose: str,
) -> dict[str, Any]:
    """One model's accuracy and judged evaluation statistics, as an artifact of it."""
    model = runs[0].model
    named = runs[0].manifest["model"]
    ref = ModelRef(named["name"], named["version"], named["model_family"], named["config_hash"])
    variance, var = forecasts.tables()
    benchmark_of = {}
    codes = {s.code for s in model.series}
    for s in model.series:
        bench = L.definition_of(model, s.code).benchmark
        if bench is not None and bench in codes:
            benchmark_of[s.code] = bench
    parts = [M.variance_accuracy(variance, lookup, benchmark_of=benchmark_of, cadence="daily")]
    if var is not None:
        parts.append(M.var_accuracy(var, lookup, sessions=sessions))
    accuracy = pa.concat_tables(parts)
    diagnostic = M.judge(M.evaluation_diagnostics(variance, var, lookup, sessions=sessions), config)
    origins = sorted(set(variance["origin_date"].to_pylist()))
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
                limitations=[LIMIT_NOT_SCORED],
                purpose=purpose,
            ),
            tables,
            Counts(
                universe=_universe(
                    variance["origin_date"].to_pylist(), variance["security_id"].to_pylist()
                ),
                refused=_refused(targets),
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
