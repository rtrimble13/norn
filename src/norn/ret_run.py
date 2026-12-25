"""``us_ret_v1``'s run (A5-1, A6-6, norn#19, #29): the shrunk mean and the CAPM-implied
return at every month-end origin, into ``security_monthend`` (methodology §7).

A run of a return model version is one :func:`compute` over the month-end sessions from
``start`` to ``end``. It keeps **no state**: every figure at an origin is made from the
sixty months before it, read by every run, so a run of one month gives the rows a run
of a year gives at that month.

**It reads two other models' runs, from their artifacts** (§7.6), never recomputing them:

- the predictive variance V_i(h) from a run of ``variance_model``: the row of its
  ``return_sd_source`` series at the origin, the parameters of the refit the row was
  filtered with, and the month-end's own V̄ for the horizons above 63 sessions (§6.6).
  A row served by the fallback rule is used and flagged; a row with no value, or a
  horizon above 63 whose V̄ was refused, refuses the benchmarks there
  (``variance_missing``);
- the equity premium from a run of ``cma_model``: US equity's ex-valuation figure and
  cash's at ``erp_cma_horizon_years`` (§7.3). An origin where either was refused
  refuses the CAPM-implied return (``erp_missing``).

Every origin must be one of exactly one run given of each model: an origin in none, or
in two, refuses the run (exit 3), and so does a refit found in no run given. A run whose
configuration is not the one its model version names is refused when it is opened. Each
run read is an input of the manifest (``norn_run``: its id, its manifest's sha256, its
model and its provenance), so it is in the run id. A run given and not read is not.

**What it reads through** ``duk``: the coverage universe at the origins, and from the
first month a window can hold (never before ``history_start``) the prices, the rates and
the aggregates. The bars, the screen, the coverage rule and the aggregates are the
variance model's, whose settings the configuration takes with its version.

**The rows**: one per security covered at the origin, series and horizon that has a
value: ``exp_log_return`` M(h), ``pred_sd`` √V(h), ``rf_component`` F(h), and for the
CAPM-implied return ``beta`` and ``erp`` ERP_a(h). ``variance`` is null: the variance is
another model's. ``input_dq`` and the ``fallback`` flag are the variance row's, whose fit
window holds every month used here. A refused value has no row and is counted by its
reason, one per security, series, origin and horizon.
"""

from __future__ import annotations

import bisect
import json
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from norn import aggregates as AG
from norn import library as L
from norn import returns as RT
from norn import scoring as S
from norn import universe as U
from norn.artifacts import datasets as D
from norn.artifacts import writer as WR
from norn.artifacts.assemble import FALLBACK
from norn.artifacts.manifest import (
    Counts,
    FlagBit,
    Limitation,
    ModelRef,
    RunInfo,
    RunType,
    code_block,
    provenance,
)
from norn.cma_run import BUILDING_BLOCK_EXVAL, CASH, month_end_origins
from norn.data import READ_BATCH_SIZE, Source, batches
from norn.errors import InputError, UsageError
from norn.model import (
    SESSIONS_PER_YEAR,
    GarchConfig,
    ModelVersion,
    UsCmaConfig,
    UsRetConfig,
    WalkForwardConfig,
)
from norn.realized import classify, per_security, session_inputs
from norn.volatility.garch import horizon_variance
from norn.walkforward import Calendar

if TYPE_CHECKING:
    from pathlib import Path

    from norn.run import RunResult, SourceFactory

#: The series of each benchmark (``norn.library.RETURN_SERIES``), by its method in
#: :mod:`norn.returns`.
SERIES: dict[RT.Method, str] = {"js": "sec_ret_shrunk_mean", "capm": "sec_ret_capm"}

FLAG_BITS: tuple[FlagBit, ...] = (
    FlagBit(
        0,
        "fallback",
        "pred_sd is the variance model's value served by its fallback rule (ADR 0005).",
    ),
)
LIMIT_PRED_SD = Limitation(
    "return_parameter_uncertainty",
    "pred_sd is the variance model's alone: the uncertainty of the shrunk mean, of beta "
    "and of the equity premium is excluded, so an interval built from it is too narrow "
    "(methodology §7.5). Both series are benchmarks, with no claim of skill.",
)
LIMIT_PEER_SURVIVAL = Limitation(
    "peer_survivorship",
    "A size bucket's members at the origin are point in time, but each survived its own "
    "window: the peers' past mean returns are biased up (methodology §7.2, §14).",
)

_VAR_COLUMNS = ("var_h1", "refit", "fallback")
_FIT_COLUMNS = ("omega", "alpha", "beta", "gamma", "kappa")
_PARAM_COLUMNS = (
    "security_id",
    "series_code",
    "refit_date",
    "horizon_sessions",
    "training_end",
    *_FIT_COLUMNS,
    "long_run_var_shrunk",
    "run_id",
)
_CMA_COLUMNS = (
    "series_code",
    "asset_class_code",
    "origin_date",
    "horizon_sessions",
    "statistic",
    "assumptions",
    "run_id",
)
#: The CMA row the assumptions are read from: present for every figure served.
_CMA_STATISTIC = "exp_return_geo"


# ---------------------------------------------------------------------------------------
# The runs it reads (§7.6)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Sources:
    """The two model versions a return configuration names, resolved."""

    variance: ModelVersion
    cma: ModelVersion

    @property
    def walk(self) -> WalkForwardConfig:
        config = self.variance.config
        assert isinstance(config, WalkForwardConfig)
        return config


def resolve_sources(
    model: ModelVersion, config: UsRetConfig, models: Mapping[str, ModelVersion] | None = None
) -> Sources:
    """The model versions ``config`` names (``models`` holds those read from files),
    refused (exit 3) if they are not what the benchmarks read."""
    variance = L.resolve_input(config.variance_model, models)
    cma = L.resolve_input(config.cma_model, models)
    code = config.returns.return_sd_source
    if not isinstance(variance.config, WalkForwardConfig):
        raise InputError(f"{model.spec}: variance_model {variance.spec} is not a volatility model")
    if code not in {s.code for s in variance.series}:
        raise InputError(f"{model.spec}: {variance.spec} has no series {code}")
    if L.definition_of(variance, code).method not in ("garch_t", "gjr_skewt"):
        raise InputError(f"{model.spec}: return_sd_source {code} is not a GARCH series")
    if not isinstance(cma.config, UsCmaConfig):
        raise InputError(f"{model.spec}: cma_model {cma.spec} is not a CMA model")
    if config.returns.erp_cma_horizon_years not in cma.config.cma.cma_horizons:
        raise InputError(
            f"{model.spec}: {cma.spec} has no {config.returns.erp_cma_horizon_years}-year CMA"
        )
    return Sources(variance, cma)


def covering(
    runs: Sequence[S.ScoredRun], spec: str, origins: Sequence[date]
) -> dict[date, S.ScoredRun]:
    """The one run of ``spec`` that made each origin, refused (exit 3) for an origin in
    no run given, or in two: which of them a figure is made from is not norn's to
    choose."""
    wanted = set(origins)
    out: dict[date, S.ScoredRun] = {}
    for run in runs:
        if run.model.spec != spec:
            continue
        for o in run.origins():
            if o not in wanted:
                continue
            if o in out:
                raise InputError(
                    f"origin {o} is in runs {out[o].run_id} and {run.run_id} of {spec}: give "
                    "the one to read",
                    origin=o.isoformat(),
                )
            out[o] = run
    missing = [o.isoformat() for o in origins if o not in out]
    if missing:
        raise InputError(
            f"{len(missing)} month-end origins are in no run of {spec} given (first "
            f"{missing[0]}): compute it there first, and name its artifact with --artifact",
            missing=missing[:20],
        )
    return out


@dataclass(frozen=True)
class InputTables:
    """What the origins need of the runs read, as rows, each with its ``run_id``:
    ``state``, the variance series' row per security at each origin (``var_h1``,
    ``refit``, ``fallback``, ``input_dq``); ``params``, every refit of that series in
    the runs given; ``cma``, the ex-valuation equity and cash figures' rows."""

    state: pa.Table
    params: pa.Table
    cma: pa.Table


TableReader = Callable[[Sequence[date]], InputTables]


def input_tables(
    runs: Sequence[S.ScoredRun], sources: Sources, config: UsRetConfig, origins: Sequence[date]
) -> InputTables:
    """The rows the run reads from ``runs`` at ``origins`` (:class:`InputTables`)."""
    code = config.returns.return_sd_source
    by_variance = covering(runs, sources.variance.spec, origins)
    by_cma = covering(runs, sources.cma.spec, origins)
    names = {f"{code}__{c}": c for c in _VAR_COLUMNS}
    states: list[pa.Table] = []
    cmas: list[pa.Table] = []
    for o in origins:
        got = by_variance[o].dataset(
            "security_state", (o, o), ["security_id", "origin_date", "input_dq", *names, "run_id"]
        )
        if got is None or got.num_rows == 0:
            raise InputError(
                f"run {by_variance[o].run_id} lists the origin {o} and has no security_state "
                "row at it",
                origin=o.isoformat(),
            )
        states.append(got.rename_columns([names.get(c, c) for c in got.column_names]))
        rows = by_cma[o].dataset("cma", (o, o), _CMA_COLUMNS)
        if rows is not None:
            cmas.append(rows)
    params: list[pa.Table] = []
    for run in runs:
        if run.model.spec != sources.variance.spec:
            continue
        t = run.dataset("security_param", None, _PARAM_COLUMNS)
        if t is not None:
            mine = pc.and_(pc.equal(t["series_code"], code), pc.is_null(t["horizon_sessions"]))
            params.append(t.filter(mine))
    if not params:
        raise InputError(f"the runs of {sources.variance.spec} given hold no refit of {code}")
    cma_schema = pa.schema([D.fixed_schema("cma").field(c) for c in _CMA_COLUMNS])
    return InputTables(
        pa.concat_tables(states),
        pa.concat_tables(params),
        pa.concat_tables(cmas) if cmas else cma_schema.empty_table(),
    )


@dataclass(frozen=True)
class ServedVariance:
    """V_i(h) as the variance model serves it at an origin, None at a horizon it does
    not, with the row's flags."""

    by_horizon: Mapping[int, float | None]
    fallback: bool
    input_dq: bool


def served_variances(
    tables: InputTables, garch: GarchConfig, horizons: Sequence[int]
) -> tuple[dict[tuple[date, int], ServedVariance], set[str]]:
    """V_i(h) at every (origin, security) of ``tables.state``, and the ids of the runs it
    was made from: the origin's, and any other whose refit a row was filtered with.

    φ = α + β + γκ and ω are the fit's the row names (its ``refit``, the fit's
    ``training_end``), or 1 and 0 for a row served from the EWMA state. V̄, which only a
    horizon above ``blend_start_h`` needs, is the origin's own month-end refit's,
    accepted or not (§6.6, §6.10), not the carried fit's."""
    fits: dict[tuple[int, date], dict[str, tuple[float, ...]]] = {}
    anchors: dict[tuple[str, int, date], float | None] = {}
    for p in tables.params.to_pylist():
        sid = int(p["security_id"])
        anchors[(p["run_id"], sid, p["refit_date"])] = p["long_run_var_shrunk"]
        if p["omega"] is None:
            continue  # a refused refit: its V̄ stands, its parameters do not exist
        values = tuple(float(p[c] or 0.0) if c == "gamma" else float(p[c]) for c in _FIT_COLUMNS)
        fits.setdefault((sid, p["training_end"]), {})[p["run_id"]] = values
    out: dict[tuple[date, int], ServedVariance] = {}
    used: set[str] = set()
    for r in tables.state.to_pylist():
        sid, origin, run_id = int(r["security_id"]), r["origin_date"], r["run_id"]
        used.add(run_id)
        fallback, dq = bool(r["fallback"]), bool(r["input_dq"])
        if r["var_h1"] is None:
            out[(origin, sid)] = ServedVariance(dict.fromkeys(horizons), fallback, dq)
            continue
        refit = r["refit"]
        if refit is None:
            if not fallback:
                raise InputError(
                    f"run {run_id}: security {sid} at {origin} has a variance, no refit and "
                    "no fallback",
                    security_id=sid,
                )
            phi, omega = 1.0, 0.0
        else:
            if refit > origin:
                raise InputError(
                    f"run {run_id}: security {sid} at {origin} names a refit of {refit}, after it",
                    security_id=sid,
                )
            made = fits.get((sid, refit), {})
            if not made:
                raise InputError(
                    f"the parameters of security {sid}'s refit of {refit}, which its row at "
                    f"{origin} was filtered with, are in no run given: name the run that "
                    "made that refit with --artifact too",
                    security_id=sid,
                    refit=refit.isoformat(),
                )
            if run_id not in made and len(set(made.values())) > 1:
                raise InputError(
                    f"the runs given hold different parameters for security {sid}'s refit of "
                    f"{refit}: {', '.join(sorted(made))}",
                    security_id=sid,
                    refit=refit.isoformat(),
                )
            source = run_id if run_id in made else min(made)
            used.add(source)
            omega, alpha, beta, gamma, kappa = made[source]
            phi = alpha + beta + gamma * kappa
        key = (run_id, sid, origin)
        if key not in anchors:
            raise InputError(
                f"run {run_id} has no refit of security {sid} on {origin}: the return "
                "benchmarks are made at month-ends, where every security is refitted",
                security_id=sid,
            )
        bar = anchors[key]
        v1 = float(r["var_h1"])
        by_h: dict[int, float | None] = {}
        for h in horizons:
            if h > garch.blend_start_h and bar is None:
                by_h[h] = None
            else:
                by_h[h] = horizon_variance(v1, phi, omega, h, bar, garch)
        out[(origin, sid)] = ServedVariance(by_h, fallback, dq)
    return out, used


def erp_inputs(
    table: pa.Table, cma: UsCmaConfig, years: int, origins: Sequence[date]
) -> dict[date, RT.ErpInputs | None]:
    """The equity premium's inputs at each origin from the CMA run's rows (§7.3): μ_m and
    s²_m of US equity's ex-valuation figure and μ_c of cash's, as the figures state them
    beside their values. None where either figure, or equity's variance, was refused."""
    proxies = {c.proxy: c.code for c in cma.asset_classes.classes if c.proxy != "etf"}
    wanted = {
        (BUILDING_BLOCK_EXVAL, proxies["market_aggregate"]): "equity",
        (CASH, proxies["dtb3"]): "cash",
    }
    found: dict[tuple[date, str], dict[str, Any]] = {}
    for r in table.to_pylist():
        name = wanted.get((r["series_code"], r["asset_class_code"]))
        if name is None or r["statistic"] != _CMA_STATISTIC:
            continue
        if r["horizon_sessions"] == years * SESSIONS_PER_YEAR:
            found[(r["origin_date"], name)] = json.loads(r["assumptions"])
    out: dict[date, RT.ErpInputs | None] = {}
    for o in origins:
        equity, cash = found.get((o, "equity")), found.get((o, "cash"))
        if equity is None or cash is None or equity["volatility"] is None:
            out[o] = None
            continue
        out[o] = RT.ErpInputs(
            float(equity["mu_log"]), float(equity["volatility"]["variance"]), float(cash["mu_log"])
        )
    return out


# ---------------------------------------------------------------------------------------
# The months behind the benchmarks, and the rows
# ---------------------------------------------------------------------------------------


@dataclass
class Computed:
    """A run's origins and rows (without their run id), what it refused by reason, how
    many securities each origin covers, the runs it read, the lineage of every read and
    the limitations of what it read."""

    origins: list[date]
    table: pa.Table | None
    refused: dict[str, int]
    covered: tuple[int, int]
    used: set[str]
    lineage: list[dict[str, Any]]
    limitations: list[dict[str, str]] = field(default_factory=list)


def _first_of_month_before(day: date, months: int) -> date:
    y, m = divmod(day.year * 12 + day.month - 1 - months, 12)
    return date(y, m + 1, 1)


def _open_days(calendar: pa.Table) -> list[date]:
    return sorted(
        d
        for d, is_open in zip(
            calendar["date"].to_pylist(), calendar["is_open"].to_pylist(), strict=True
        )
        if is_open
    )


def compute_tables(
    source: Source,
    config: UsRetConfig,
    sources: Sources,
    start: date,
    end: date,
    read: TableReader,
    *,
    batch_size: int = READ_BATCH_SIZE,
) -> Computed:
    """Everything a run of ``config`` from ``start`` to ``end`` computes: from
    ``source``, and from the two models' runs as ``read`` gives them at the origins.
    What :func:`compute` writes, and the leakage test compares."""
    from norn.run import release

    if start < config.forecast_origin_start:
        raise UsageError(
            f"the first origin is the first month-end on or after "
            f"{config.forecast_origin_start}: a run starts there or after"
        )
    cfg, wf = config.returns, sources.walk
    # F_t(h) needs the date of session t + h: the published calendar, read ahead.
    ahead = end + timedelta(days=int(cfg.return_horizons[-1] * 7 / 5) + 30)
    lineage: list[dict[str, Any]] = []
    calendar_read = source.calendar(start, ahead)
    lineage.append(calendar_read.lineage)
    days = _open_days(calendar_read.table)
    if not days:
        raise InputError(f"the calendar has no session from {start} to {ahead}")
    origins = month_end_origins(Calendar(tuple(days), ahead), start, end)
    if not origins:
        raise InputError(f"no month-end session from {start} to {end}: a return run's origins")
    first, last = origins[0], origins[-1]

    # The two models' runs, first: without them nothing else is worth reading.
    tables = read(origins)
    variances, used = served_variances(tables, wf.garch, cfg.return_horizons)
    assert isinstance(sources.cma.config, UsCmaConfig)
    erps = erp_inputs(tables.cma, sources.cma.config, cfg.erp_cma_horizon_years, origins)
    del tables
    release()

    # The windows' first month, and the one before it, which says whether a security
    # traded into the window (§7.1). Never before history_start's.
    window = max(cfg.js_window_months, cfg.beta_window_months)
    lo = max(_first_of_month_before(first, window), _first_of_month_before(config.history_start, 1))
    cov = U.coverage(source, first, last, wf.universe, batch_size=batch_size)
    lineage += cov.lineage
    at = pc.is_in(cov.covered["origin"], value_set=pa.array(origins, pa.date32()))
    covered = cov.covered.filter(at).select(["origin", "security_id", "instrument_type"])
    types: dict[date, dict[int, str]] = {o: {} for o in origins}
    for o, s, kind in zip(*(covered[c].to_pylist() for c in covered.column_names), strict=True):
        types[o][int(s)] = kind
    refused: dict[str, int] = {}
    unknown = sum(cov.count(o, U.TYPE_UNKNOWN) for o in origins)
    if unknown:
        refused[U.TYPE_UNKNOWN] = unknown
    limitations = list(cov.limitations)
    del cov, covered, at
    release()

    agg = AG.aggregates(
        source,
        lo,
        last,
        wf.aggregates,
        wf.realized,
        wf.universe,
        final_review=True,
        batch_size=batch_size,
    )
    lineage += agg.lineage
    limitations += agg.limitations
    total = agg.total_returns(AG.MARKET)
    market_returns = agg.series(AG.MARKET, wf.realized)
    sessions, rho = tuple(agg.sessions), agg.rho
    buckets: dict[date, dict[int, int]] = {o: {} for o in origins}
    for o, s, b in zip(
        *(agg.buckets[c].to_pylist() for c in ("review_date", "security_id", "bucket")), strict=True
    ):
        if o in buckets:
            buckets[o][int(s)] = int(b)
    del agg
    release()

    wanted = sorted({s for o in origins for s in (*types[o], *buckets[o])})
    meta = source.universe(lo, last, wanted)
    lineage.append(meta.lineage)
    firsts = {
        int(s): d
        for s, d in zip(
            meta.table["security_id"].to_pylist(),
            meta.table["first_trade_date"].to_pylist(),
            strict=True,
        )
    }
    whole = source.calendar(min([lo, *(d for d in firsts.values() if d is not None)]), ahead)
    lineage.append(whole.lineage)
    every = tuple(_open_days(whole.table))
    schedule = Calendar(every, ahead)
    a, b_ = bisect.bisect_left(every, lo), bisect.bisect_right(every, last)
    if every[a:b_] != sessions:
        raise InputError(f"the aggregates' sessions are not the calendar's from {lo} to {last}")
    months = Calendar(sessions, every[b_] - timedelta(days=1))
    position = {d: i for i, d in enumerate(sessions)}
    everywhere = {d: i for i, d in enumerate(every)}
    size = len(sessions)
    market = RT.monthly_returns(
        months, market_returns.r, ~np.isnan(total), market_returns.screened, rho
    )
    rates = source.rates(first, last)
    lineage.append(rates.lineage)
    rate_pct = dict(
        zip(rates.table["date"].to_pylist(), rates.table["rate_pct"].to_pylist(), strict=True)
    )

    means: dict[date, dict[int, RT.OwnMean | RT.Refused]] = {o: {} for o in origins}
    betas: dict[date, dict[int, RT.OwnBeta | RT.Refused]] = {o: {} for o in origins}
    for batch in batches(wanted, batch_size):
        prices = source.prices(lo, last, batch)
        lineage.append(prices.lineage)
        rows = per_security(
            prices.table, ("total_return", "sessions_spanned", "close_adj"), position, "prices"
        )
        for sid in batch:
            bar_one = firsts.get(sid)
            if bar_one is None or bar_one not in everywhere:
                raise InputError(
                    f"security {sid}: first_trade_date {bar_one} is not an XNYS session",
                    security_id=sid,
                )
            inputs = session_inputs(sid, size, rows.get(sid), None, position.get(bar_one, -1))
            ret = classify(inputs, rho, wf.realized)
            monthly = RT.monthly_returns(months, ret.r, inputs.has_bar, ret.screened, rho)
            for o in origins:
                if sid not in types[o] and sid not in buckets[o]:
                    continue
                since = everywhere[o] - everywhere[bar_one]
                eligible = since >= wf.universe.history_min_returns
                means[o][sid] = RT.own_mean(sid, monthly, o, eligible, cfg)
                if sid in types[o]:
                    betas[o][sid] = RT.own_beta(sid, monthly, market, o, eligible, cfg)
        del prices, rows
    release()

    out = _Rows(refused)
    nothing: Mapping[int, float | None] = dict.fromkeys(cfg.return_horizons)
    for o in origins:
        rf = RT.expected_rf_by_horizon(schedule, o, rate_pct.get(o), cfg)
        shrunk = RT.shrunk_means(o, means[o], buckets[o], cfg, sorted(types[o]))
        vasicek = RT.vasicek_betas(o, betas[o], types[o], cfg)
        erp = erps[o]
        for sid in sorted(types[o]):
            v = variances.get((o, sid), ServedVariance(nothing, False, False))
            js = RT.js_forecasts(shrunk[sid], rf, v.by_horizon, cfg)
            capm = RT.capm_forecasts(vasicek[sid], rf, v.by_horizon, erp, cfg)
            beta = vasicek[sid]
            for x in js:
                out.add("js", x, v, None, None)
            for x in capm:
                premium = None if erp is None or x.horizon is None else erp.erp(x.horizon)
                slope = None if isinstance(beta, RT.Refused) else beta.beta
                out.add("capm", x, v, slope, premium)
    counts = [len(types[o]) for o in origins]
    return Computed(
        origins,
        out.table(),
        out.refused,
        (min(counts), max(counts)),
        used,
        lineage,
        limitations,
    )


class _Rows:
    """``security_monthend``'s columns as they are made, and what was refused."""

    def __init__(self, refused: dict[str, int]) -> None:
        self.refused = refused
        self.schema = D.fixed_schema("security_monthend")
        self.columns: dict[str, list[Any]] = {
            c: [] for c in self.schema.names if c not in ("variance", "run_id")
        }

    def add(
        self,
        method: RT.Method,
        x: RT.ReturnForecast | RT.Refused,
        v: ServedVariance,
        beta: float | None,
        erp: float | None,
    ) -> None:
        if isinstance(x, RT.Refused):
            reason = x.reason.value
            self.refused[reason] = self.refused.get(reason, 0) + 1
            return
        row = {
            "security_id": x.security_id,
            "origin_date": x.origin,
            "series_code": SERIES[method],
            "horizon_sessions": x.horizon,
            "exp_log_return": x.expected,
            "pred_sd": x.sd,
            "beta": beta,
            "rf_component": x.rf,
            "erp": erp,
            "flags": FALLBACK if v.fallback else 0,
            "input_dq": v.input_dq,
        }
        for c, values in self.columns.items():
            values.append(row[c])

    def table(self) -> pa.Table | None:
        n = len(self.columns["security_id"])
        if n == 0:
            return None
        whole = {**self.columns, "variance": [None] * n, "run_id": [""] * n}
        return pa.table(
            {f.name: pa.array(whole[f.name], f.type) for f in self.schema}, schema=self.schema
        )


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------


def open_runs(
    artifacts: Sequence[Path],
    sources: Sources,
    models: Mapping[str, ModelVersion] | None,
    provenance_of: Mapping[str, str] | None,
) -> list[S.ScoredRun]:
    """The runs given, each checked against its manifest and its model's configuration,
    and refused if it is a run of neither model the configuration names, or named
    twice."""
    named = {sources.variance.spec, sources.cma.spec}
    runs: list[S.ScoredRun] = []
    for path in artifacts:
        run = S.open_run(path, models, provenance_of, flag="--input-model-file")
        if run.model.spec not in named:
            raise UsageError(
                f"{path} is a run of {run.model.spec}; this model reads runs of "
                f"{sources.variance.spec} and {sources.cma.spec}"
            )
        if run.run_id in {r.run_id for r in runs}:
            raise UsageError(f"run {run.run_id} is given twice")
        runs.append(run)
    return runs


def compute(
    model: ModelVersion,
    start: date,
    end: date,
    factory: SourceFactory,
    out: Path,
    run_type: RunType,
    git_sha: str,
    started: datetime,
    *,
    artifacts: Sequence[Path],
    input_models: Mapping[str, ModelVersion] | None = None,
    provenance_of: Mapping[str, str] | None = None,
    batch_size: int = READ_BATCH_SIZE,
) -> RunResult:
    """One run of the return model version ``model`` over the month-ends from ``start``
    to ``end``, from the runs in ``artifacts``; see the module."""
    from norn import run as R

    config = model.config
    if not isinstance(config, UsRetConfig):
        raise UsageError(f"{model.spec} is not a return model version")
    ref = ModelRef(model.name, model.version, model.model_family, model.checked())
    sources = resolve_sources(model, config, input_models)
    if not artifacts:
        raise UsageError(
            f"{model.spec} reads runs of {sources.variance.spec} and {sources.cma.spec}: "
            "name their artifacts with --artifact",
            model=model.spec,
        )
    runs = open_runs(artifacts, sources, input_models, provenance_of)
    got = compute_tables(
        factory(),
        config,
        sources,
        start,
        end,
        lambda origins: input_tables(runs, sources, config, origins),
        batch_size=batch_size,
    )
    origins = got.origins
    if got.table is None:
        raise InputError(
            f"{model.spec} has no value at any origin from {origins[0]} to {origins[-1]}",
            refused=dict(sorted(got.refused.items())),
        )
    read = got.used | {r.run_id for r in covering(runs, sources.cma.spec, origins).values()}
    by_id = sorted((r for r in runs if r.run_id in read), key=lambda r: r.run_id)
    inputs = [*(r.input_block() for r in by_id), *R.unique_lineage(got.lineage)]
    code = code_block(git_sha)
    run_id = R.derive_run_id(
        model=ref,
        run_type=run_type,
        origins=origins,
        code=code,
        state=None,
        diagnostics=R.NO_DIAGNOSTICS,
        inputs=inputs,
    )
    tables = {"security_monthend": R.with_run_id(got.table, run_id)}
    counts = WR.derive_counts(tables, origins)
    summary = Counts(
        universe=got.covered,
        refused=dict(sorted(got.refused.items())),
        fallback=counts["fallback"],
        pending=counts["pending"],
        nonconverged=counts["nonconverged"],
        input_dq_rows=counts["input_dq_rows"],
        fits=counts["fits"],
    )
    live = provenance(run_type) == "live" and all(r.provenance == "live" for r in by_id)
    limitations = R._limitations(
        got.limitations,
        [R.LIMIT_DIAGNOSTICS, LIMIT_PRED_SD, LIMIT_PEER_SURVIVAL],
        [] if live else [R.LIMIT_DQ_QUEUE],
    )
    before = R._made_before(out, run_id)
    if before is not None:
        return R.RunResult(run_id, before, R._read_manifest(before), origins=tuple(origins))
    artifact = WR.write_artifact(
        out,
        RunInfo(
            run_id=run_id,
            run_type=run_type,
            model=ref,
            origins=tuple(origins),
            code=code,
            diagnostics=R.NO_DIAGNOSTICS,
            started_at=started,
            finished_at=max(started, datetime.now(started.tzinfo)),
            host=socket.gethostname(),
            inputs=inputs,
            flag_bits=FLAG_BITS,
            limitations=limitations,
        ),
        tables,
        summary,
    )
    return R.RunResult(run_id, artifact.path, artifact.manifest, origins=tuple(origins))
