"""``us_cma_v1``'s run (A5-3, norn#21): the CMAs, the long horizons, the covariance and
the reverse-optimization cross-check at every month-end origin, into their datasets.

A run of a CMA model version is one :func:`compute` over the month-end sessions from
``start`` to ``end``. It keeps **no state**: every figure at an origin is made from the
history that begins at the configuration's ``history_start``, read whole by every run,
so an expanding window (V̄, a sample variance, EY*) starts in the same month whatever
the run's first origin, and a run of one month gives the rows a run of years gives at
that month.

1. **Every class's months** (:func:`norn.cma.asset_class_returns`) from
   ``history_start``: the monthly returns, the presence at each origin, the curve and
   the bill rate at each month-end, and the market's, the size buckets' and the ETFs'
   daily returns. **US equity's blocks** (:func:`norn.cma.equity_months`) over the same
   history.
2. **The walk** of the market, the size buckets and the ETF proxies by the source
   model's configuration (``long_volatility.source_model``, ``us_vol_v1@1``), from a
   cold start at the first origin, which sees every refit a longer walk would have
   used (``norn.walkforward``): its GJR-skew-t row at each month-end is the served
   state §8.5 reads. The aggregates are walked here because no ``us_vol_v1`` run walks
   them yet; the ETFs are read as ``us_vol_v1``'s run reads them. Nothing of the walk is
   written: its rows are the source model's series, not this model's.
3. **At each origin**: the covariance (§8.7), the long horizons (§8.5), the CMAs
   (§8.2-§8.4, and the ETF classes' of §8.11) in their geometric and arithmetic forms
   with their bands (§8.6), the trailing-history benchmark (§8.9) and the cross-check
   (§8.8).

**The datasets** (``norn.artifacts.datasets``): ``cma`` one row per series, class,
origin, horizon and statistic; ``cma_implied`` one row per class the reference weights
name; ``asset_class_covariance`` the packed matrices; ``aggregate_forecast`` the long
horizons, ``level`` ``asset_class`` (``ac_vol_long_gjr_skewt``, ``ac_vol_long_sample``)
or ``aggregate`` (``agg_vol_long_gjr_skewt``), ``variance`` V_t(h) = s²_Y · h/252, the
cumulative variance fafnir stores. A refused value has no row and is counted in the
manifest's ``refused`` by its reason, one per series, class or aggregate, origin and
horizon; a class absent at an origin is counted once per origin under its reason.
"""

from __future__ import annotations

import json
import math
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from norn import cma as C
from norn import covariance as CV
from norn import walkforward as W
from norn.aggregates import aggregate_code
from norn.aggregates import names as agg_names
from norn.artifacts import assemble as A
from norn.artifacts import datasets as D
from norn.artifacts import writer as WR
from norn.artifacts.manifest import (
    Counts,
    Limitation,
    ModelRef,
    RunInfo,
    RunType,
    code_block,
    provenance,
)
from norn.data import Source
from norn.errors import CmaRefusal, InputError, OutputInvariantError, UsageError
from norn.model import ModelVersion, UsCmaConfig, WalkForwardConfig, resolve_model
from norn.realized import Returns
from norn.volatility import longrun as LR

if TYPE_CHECKING:
    from pathlib import Path

    from norn.run import RunResult, SourceFactory

#: The series of each output (``norn.library.CMA_SERIES``).
TRAILING = "ac_cma_trailing"
BUILDING_BLOCK = "ac_cma_building_block"
BUILDING_BLOCK_EXVAL = "ac_cma_building_block_exval"
YIELD_ROLLDOWN = "ac_cma_yield_rolldown"
CASH = "ac_cma_cash"
PAYOUT_GROWTH = "ac_cma_payout_growth"
REAL_YIELD = "ac_cma_real_yield"
CREDIT_SPREAD = "ac_cma_credit_spread"
YIELD_RATIO = "ac_cma_yield_ratio"
CASH_EXCESS = "ac_cma_cash_excess"
VOL_LONG_GJR = "ac_vol_long_gjr_skewt"
VOL_LONG_SAMPLE = "ac_vol_long_sample"
AGG_VOL_LONG_GJR = "agg_vol_long_gjr_skewt"
RO_IMPLIED = "ac_ro_implied"

#: A CMA figure's series, by its method and variant.
_CMA_SERIES = {
    ("building_block", "full"): BUILDING_BLOCK,
    ("building_block", "ex_valuation"): BUILDING_BLOCK_EXVAL,
    ("yield_rolldown", "total"): YIELD_ROLLDOWN,
    ("cash", "total"): CASH,
    ("payout_growth", "ex_valuation"): PAYOUT_GROWTH,
    ("real_yield", "total"): REAL_YIELD,
    ("credit_spread", "total"): CREDIT_SPREAD,
    ("yield_ratio", "total"): YIELD_RATIO,
    ("cash_excess", "total"): CASH_EXCESS,
}

LIMIT_ASSUMPTIONS = Limitation(
    "cma_assumptions",
    "Inflation, real growth and cash's long-run level are the owner's fixed assumptions, "
    "not data, until Phase C; every CMA row states them. A Treasury figure is an "
    "approximation (static curve); the long horizons and the trailing history are a "
    "track record, with no claim of significance.",
)
LIMIT_FUND_CMAS = Limitation(
    "etf_class_cmas",
    "Foreign equity has no valuation term. US core bonds add a stated share of the "
    "high-quality corporate spread to the Treasury curve and take off no default loss. "
    "Municipal bonds are a stated ratio of the Treasury curve, before any tax: their "
    "income is exempt from federal income tax and is not grossed up. Commodities are cash "
    "plus a stated excess. A class with no CMA series has no forward-looking return.",
)
LIMIT_AGGREGATE_DQ = Limitation(
    "aggregate_input_dq",
    "input_dq is set from the proxy's own DQ flags for an ETF class; an aggregate's and "
    "a sample variance's rows carry false: their inputs are screened by §3.2 and their "
    "members' flags are not carried.",
)


def _source_config(config: UsCmaConfig) -> WalkForwardConfig:
    C.served_configs(config)  # the source names the series and is a volatility model
    source = resolve_model(config.long_volatility.source_model).config
    assert isinstance(source, WalkForwardConfig)
    return source


# ---------------------------------------------------------------------------------------
# The walk of the proxies (§8.5)
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Served:
    """Each walked proxy's served GJR-skew-t state at the origins, by code (an aggregate
    by its name, an ETF class by its class code), and where it has none, why."""

    states: dict[str, dict[date, C.ServedState]]
    absent: dict[str, dict[date, str]]
    lineage: list[dict[str, Any]] = field(default_factory=list)


def _anchors(
    series: W.SeriesInputs,
    calendar: W.Calendar,
    lo: date,
    hi: date,
    config: WalkForwardConfig,
) -> dict[date, LR.AnchorResult]:
    """V̄ at every month-end from ``lo`` to ``hi`` for a proxy with no peer (an aggregate,
    or an ETF, which no size bucket holds): its own V^LR (§6.10)."""
    days = calendar.sessions
    x = series.returns.valid_x
    out: dict[date, LR.AnchorResult] = {}
    sid = series.security_id
    for i in np.flatnonzero(calendar.month_end == 1).tolist():
        d = days[i]
        if lo <= d <= hi:
            own = W.long_run_own(sid, x, series.returns, days, i, series, config)
            out[d] = LR.anchors(d, {sid: own}, {}, config.long_run, [sid])[sid]
    return out


def aggregate_inputs(
    security_id: int, ret: Returns, config: WalkForwardConfig
) -> W.SeriesInputs | None:
    """An aggregate's inputs to the walk (§4.3: no range, no fund): covered from its first
    return, EWMA-eligible on ``history_min_ewma_har`` valid returns in Coverage's history
    window. None when it has no return at all."""
    n = ret.valid.size
    has = np.flatnonzero(ret.has_return)
    if has.size == 0:
        return None
    first = int(has[0])
    covered = np.zeros(n, dtype=bool)
    covered[first:] = True
    cum = np.concatenate([[0], np.cumsum(ret.valid.astype(np.int64))])
    i = np.arange(n)
    window = config.universe.history_window
    in_window = cum[i + 1] - cum[np.maximum(i + 1 - window, 0)]
    eligible = in_window >= config.universe.history_min_ewma_har
    return W.SeriesInputs(
        security_id, ret, None, np.zeros(n, dtype=bool), covered, eligible, first, aggregate=True
    )


def _served_from(
    result: W.WalkForwardResult,
    codes: Mapping[int, str],
    origins: Sequence[date],
    series_code: str,
    into: Served,
) -> None:
    """The GJR-skew-t row at each origin: σ²_{t+1|t}, and φ and ω of the parameters in
    force; an EWMA fallback φ = 1 and ω = 0 (§8.5)."""
    model = W.Model.GJR_SKEWT.value
    wanted = set(origins)
    params: dict[tuple[int, date], tuple[float, float]] = {}
    for p in result.params.to_pylist():
        if p["model"] == model:
            phi = p["alpha"] + p["beta"] + p["gamma"] * p["kappa"]
            params[(int(p["security_id"]), p["training_end"])] = (phi, p["omega"])
    for r in result.rows.to_pylist():
        if r["model"] != model or r["horizon"] != 1 or r["origin"] not in wanted:
            continue
        sid, day = int(r["security_id"]), r["origin"]
        if r["fallback_step"] == 2:
            phi, omega = 1.0, 0.0
        else:
            key = (sid, r["training_end"])
            if key not in params:
                raise OutputInvariantError(
                    f"{codes[sid]}: the GJR-skew-t row on {day} has no parameters "
                    f"fitted to {r['training_end']}"
                )
            phi, omega = params[key]
        state = C.ServedState(series_code, day, float(r["value"]), float(phi), float(omega))
        into.states.setdefault(codes[sid], {})[day] = state
    for r in result.absent.to_pylist():
        if r["model"] == model and r["horizon"] == 1 and r["origin"] in wanted:
            into.absent.setdefault(codes[int(r["security_id"])], {})[r["origin"]] = r["reason"]


def walk_proxies(
    source: Source,
    classes: C.AssetClassReturns,
    origins: Sequence[date],
    config: UsCmaConfig,
) -> Served:
    """The source model's GJR-skew-t state at each origin for the market, the size
    buckets and every ETF proxy, walked from a cold start at the first origin."""
    wf = _source_config(config)
    series_code = config.long_volatility.source_series
    first, last = origins[0], origins[-1]
    served = Served({}, {})
    calendar = classes.calendar
    assert calendar is not None
    # The aggregates, on the history's calendar, by negative ids (they are no security).
    codes: dict[int, str] = {}
    aggs: list[W.SeriesInputs] = []
    for k, name in enumerate(agg_names(wf.aggregates)):
        got = aggregate_inputs(-(k + 1), classes.daily[name], wf)
        if got is None:
            continue
        codes[got.security_id] = name
        aggs.append(replace(got, anchors=_anchors(got, calendar, first, last, wf)))
    if aggs:
        walked = W.walk_forward(calendar, aggs, first, last, wf)
        _served_from(walked, codes, origins, series_code, served)
    # The ETFs, read as us_vol_v1's run reads them.
    etf = {c.security_id: c.code for c in config.asset_classes.classes if c.proxy == "etf"}
    ids = sorted(i for i in etf if i is not None)
    if ids:
        trading = source.universe(first, last, ids)
        served.lineage.append(trading.lineage)
        if trading.table.num_rows:
            inputs = W.read_inputs(source, first, last, ids, wf)
            served.lineage.extend(inputs.lineage)
            etfs = [
                replace(s, anchors=_anchors(s, inputs.calendar, first, last, wf))
                for s in inputs.series
            ]
            if etfs:
                walked = W.walk_forward(inputs.calendar, etfs, first, last, wf)
                by_id = {s.security_id: etf[s.security_id] for s in etfs}
                _served_from(walked, by_id, origins, series_code, served)
    return served


# ---------------------------------------------------------------------------------------
# The rows at an origin
# ---------------------------------------------------------------------------------------


class _Tables:
    """The rows of every dataset, and what was refused, by reason."""

    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, Any]]] = {
            "cma": [],
            "cma_implied": [],
            "asset_class_covariance": [],
            "aggregate_forecast": [],
        }
        self.refused: dict[str, int] = {}

    def refuse(self, reason: str, n: int = 1) -> None:
        self.refused[reason] = self.refused.get(reason, 0) + n


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _vol_block(vol: C.LongVolatility | None) -> dict[str, Any] | None:
    if vol is None:
        return None
    return {
        "series": VOL_LONG_GJR if vol.method == "garch" else VOL_LONG_SAMPLE,
        "method": vol.method,
        "variance": vol.variance,
        "n_obs": vol.n_obs,
        "source": vol.source,
        "long_run_variance": vol.long_run_variance,
        "persistence_capped": vol.persistence_capped,
        "fallback": vol.fallback,
        "label": vol.label,
    }


def _statistics(
    out: _Tables,
    series: str,
    code: str,
    origin: date,
    years: int,
    mu: float,
    s2: float | None,
    assumptions: Mapping[str, Any],
    config: UsCmaConfig,
    band: C.AssumptionBand | None = None,
) -> None:
    """A figure's rows: G_Y, and with s²_Y, A_Y, s_Y and the outcome bands (§2.7, §8.6);
    equity's assumption band beside them."""
    h = C.SESSIONS_PER_YEAR * years
    stats: list[tuple[str, float]] = [("exp_return_geo", C.geometric(mu))]
    if s2 is not None:
        stats.append(("exp_return_arith", C.arithmetic(mu, s2)))
        stats.append(("volatility", math.sqrt(s2)))
        for p, q in C.outcome_bands(mu, s2, years, config.cma):
            stats.append((f"outcome_p{round(p * 100):02d}", q))
    if band is not None:
        stats.append(("assumption_low", band.low))
        stats.append(("assumption_high", band.high))
    text = _json(assumptions)
    for name, value in stats:
        if not math.isfinite(value):
            raise OutputInvariantError(f"{series} {code} {origin} Y={years}: {name} = {value!r}")
        out.rows["cma"].append(
            {
                "series_code": series,
                "asset_class_code": code,
                "origin_date": origin,
                "horizon_sessions": h,
                "statistic": name,
                "value": value,
                "assumptions": text,
            }
        )


def _figure_assumptions(
    figure: C.CmaFigure,
    vol: C.LongVolatility | None,
    absent: Sequence[tuple[str, str]],
    config: UsCmaConfig,
    band: C.AssumptionBand | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "mu_log": figure.mu,
        "method": figure.method,
        "variant": figure.variant,
        "components": [{"name": k, "value": v} for k, v in figure.components],
        "assumptions": [
            {"name": k, "value": v, "source": "assumption"} for k, v in figure.assumptions
        ],
        "beside": [{"name": k, "value": v} for k, v in figure.beside],
        "label": figure.label,
        "outcome_band_probs": list(config.cma.cma_band_probs),
        "volatility": _vol_block(vol),
        "absent": [{"class": c, "reason": r} for c, r in absent],
    }
    if band is not None:
        out["assumption_band"] = {
            "step": config.cma.cma_assumption_band,
            "low": {"inflation": band.low_setting[0], "real_growth": band.low_setting[1],
                    "valuation": band.low_setting[2]},
            "high": {"inflation": band.high_setting[0], "real_growth": band.high_setting[1],
                     "valuation": band.high_setting[2]},
            "valuation_refused": None
            if band.valuation_refused is None
            else band.valuation_refused.value,
        }  # fmt: skip
    return out


def _long_rows(
    out: _Tables,
    series: str,
    level: str,
    entity: str,
    got: tuple[C.LongVolatility, ...],
    input_dq: bool,
    config: UsCmaConfig,
) -> None:
    garch = _source_config(config).garch
    for v in got:
        h = v.horizon_sessions
        blend = v.method == "garch" and h > garch.blend_start_h
        out.rows["aggregate_forecast"].append(
            {
                "series_code": series,
                "level": level,
                "entity_code": entity,
                "origin_date": v.month_end,
                "horizon_sessions": h,
                "variance": v.variance * h / C.SESSIONS_PER_YEAR,
                "long_run_variance": v.long_run_variance if blend else None,
                "blend_weight": 1.0 - garch.blend_delta ** (h - garch.blend_start_h)
                if blend
                else None,
                "input_dq": input_dq,
                "flags": A.FALLBACK if v.fallback else 0,
            }
        )


def _garch_long(
    code: str,
    t: date,
    served: Served,
    daily: Returns,
    sessions: Sequence[date],
    config: UsCmaConfig,
    out: _Tables,
    n_horizons: int,
) -> tuple[C.LongVolatility, ...] | None:
    """s²_Y from the served state at ``t`` and the expanding V̄, or None (counted)."""
    state = served.states.get(code, {}).get(t)
    if state is None:
        out.refuse(served.absent.get(code, {}).get(t, "not_covered"), n_horizons)
        return None
    wf = _source_config(config)
    anchor = C.expanding_anchor(code, daily, sessions, t, wf.long_run, wf.realized)
    got = C.garch_long_volatility(code, state, anchor, config)
    if isinstance(got, C.LongVolatilityRefused):
        out.refuse(got.reason.value, n_horizons)
        return None
    return got


@dataclass
class CmaTables:
    """A run's tables (without their run id), what it refused by reason, the classes
    present per origin, and the lineage of every read."""

    tables: dict[str, pa.Table]
    refused: dict[str, int]
    present: tuple[int, int]
    lineage: list[dict[str, Any]]


def _fund_figures(
    t: date,
    present: Sequence[str],
    funds: C.FundInputs,
    curve: C.Curve | None,
    cash: Mapping[int, C.CmaFigure],
    s2: Mapping[tuple[str, int], C.LongVolatility],
    config: UsCmaConfig,
    out: _Tables,
) -> list[tuple[C.CmaFigure, C.AssumptionBand | None]]:
    """The ETF classes' CMAs at ``t`` (§8.11), each present class by the one method the
    configuration gives it. A figure whose input is missing is refused and counted, one
    per horizon."""
    f, base = config.fund_cma, config.cma
    ny = len(base.cma_horizons)
    figures: list[tuple[C.CmaFigure, C.AssumptionBand | None]] = []
    for p in f.payout_growth:
        if p.class_code not in present:
            continue
        payout = funds.payout.get((p.class_code, t))
        if payout is None:
            out.refuse(CmaRefusal.PAYOUT_HISTORY_SHORT.value, ny)
            continue
        figures += [
            (x, C.payout_band(p, payout, x.years, base)) for x in C.payout_cma(p, payout, base)
        ]
    if f.real_yield is not None and f.real_yield.class_code in present:
        real = funds.real.get(t)
        if real is None:
            out.refuse(CmaRefusal.REAL_YIELD_MISSING.value, ny)
        else:
            figures += [(x, None) for x in C.real_yield_cma(f.real_yield, real, base)]
    if f.credit_spread is not None and f.credit_spread.class_code in present:
        corporate = funds.corporate.get(t)
        if corporate is None:
            out.refuse(CmaRefusal.CORPORATE_YIELD_MISSING.value, ny)
        else:
            got = None if curve is None else C.credit_spread_cma(f.credit_spread, curve,
                                                                 *corporate, base)  # fmt: skip
            if got is None:
                out.refuse(CmaRefusal.CURVE_SHORT.value, ny)
            figures += [(x, None) for x in got or ()]
    if f.yield_ratio is not None and f.yield_ratio.class_code in present:
        got = None if curve is None else C.yield_ratio_cma(f.yield_ratio, curve, base)
        if got is None:
            out.refuse(CmaRefusal.CURVE_SHORT.value, ny)
        figures += [(x, None) for x in got or ()]
    if f.cash_excess is not None and f.cash_excess.class_code in present:
        code = f.cash_excess.class_code
        for y in base.cma_horizons:
            at = cash.get(y)
            own = s2.get((code, y))
            of_cash = None if at is None else s2.get((at.class_code, y))
            if at is None:
                out.refuse(CmaRefusal.CASH_MISSING.value)
            elif own is None or of_cash is None:
                out.refuse(CmaRefusal.NO_VOLATILITY.value)
            else:
                x = C.cash_excess_cma(f.cash_excess, at, of_cash.variance, own.variance)
                figures.append((x, None))
    return figures


def cma_tables(
    source: Source,
    config: UsCmaConfig,
    origins: Sequence[date],
    classes: C.AssetClassReturns,
    equity: C.EquityMonths,
    dq: pa.Table,
) -> CmaTables:
    """Every dataset's rows at ``origins`` (month-ends) from the classes' history and
    equity's blocks over it. ``dq`` holds the (origin, security_id) pairs flagged
    ``input_dq``."""
    wf = _source_config(config)
    calendar = classes.calendar
    assert calendar is not None
    sessions = calendar.sessions
    served = walk_proxies(source, classes, origins, config)
    funds = C.fund_inputs(source, origins, config)
    out = _Tables()
    years_all = config.cma.cma_horizons
    ny = len(years_all)
    order = [c.code for c in config.asset_classes.classes]
    monthly = {c: classes.series(c) for c in order}
    cov_input = {c: (r.month_end, r.r) for c, r in monthly.items()}
    blocks = {b.month_end: b for b in C.equity_blocks(equity.months, config.cma)}
    flagged = {(d, int(s)) for d, s in zip(dq["origin"].to_pylist(),
                                           dq["security_id"].to_pylist(), strict=True)}  # fmt: skip
    by_code = {c.code: c for c in config.asset_classes.classes}
    weights = dict(config.reverse_optimization.ro_reference_weights)
    counts: list[int] = []

    for t in origins:
        absent = classes.absent(t)
        gone = {c for c, _ in absent}
        present = [c for c in order if c not in gone]
        counts.append(len(present))
        for _, reason in absent:
            out.refuse(reason)

        # The covariance (§8.7) and the cross-check (§8.8).
        cov = CV.origin_covariance(t, cov_input, present, config.covariance, config.asset_classes)
        for x in cov.excluded:
            out.refuse(x.reason.value)
        if cov.refused is not None:
            out.refuse(cov.refused.value)
        out.rows["asset_class_covariance"] += CV.covariance_rows(cov, "")
        ro = C.reverse_optimization(cov, config)
        if isinstance(ro, C.ReverseOptimizationRefused):
            out.refuse(ro.reason.value)
        else:
            for code in order:
                if code not in weights:
                    continue
                held = code in ro.classes
                out.rows["cma_implied"].append(
                    {
                        "series_code": RO_IMPLIED,
                        "asset_class_code": code,
                        "origin_date": t,
                        "reference_weight": weights[code],
                        "in_matrix": held,
                        "weight": ro.weights[ro.classes.index(code)] if held else None,
                        "implied_excess": ro.of(code),
                        "delta": ro.delta,
                    }
                )

        # The long horizons (§8.5): the aggregates, then each present class.
        for name in agg_names(wf.aggregates):
            got = _garch_long(name, t, served, classes.daily[name], sessions, config, out, ny)
            if got is not None:
                _long_rows(out, AGG_VOL_LONG_GJR, "aggregate", aggregate_code(name), got, False,
                           config)  # fmt: skip
        s2: dict[tuple[str, int], C.LongVolatility] = {}
        for code in present:
            c = by_code[code]
            if C.LONG_VOL_METHOD[c.proxy] == "monthly":
                got_m = C.monthly_long_volatility(monthly[code], t, config)
                if isinstance(got_m, C.LongVolatilityRefused):
                    out.refuse(got_m.reason.value, ny)
                    continue
                _long_rows(out, VOL_LONG_SAMPLE, "asset_class", code, got_m, False, config)
                vols = got_m
            else:
                key = "market" if c.proxy == "market_aggregate" else code
                got = _garch_long(key, t, served, classes.daily[key], sessions, config, out, ny)
                if got is None:
                    continue
                got = tuple(replace(v, code=code) for v in got)
                dq_flag = c.security_id is not None and (t, c.security_id) in flagged
                _long_rows(out, VOL_LONG_GJR, "asset_class", code, got, dq_flag, config)
                vols = got
            for v in vols:
                s2[(code, v.years)] = v

        # The CMAs (§8.2-§8.4, §8.11) and their forms and bands (§8.6).
        figures: list[tuple[C.CmaFigure, C.AssumptionBand | None]] = []
        for code in present:
            c = by_code[code]
            if c.proxy == "treasury_curve":
                assert c.maturity_years is not None
                curve = classes.curves.get(t)
                got_t = None if curve is None else C.treasury_cma(code, c.maturity_years,
                                                                  curve, config.cma)  # fmt: skip
                if got_t is None:
                    raise OutputInvariantError(f"{code} is present on {t} without its curve")
                figures += [(f, None) for f in got_t]
            elif c.proxy == "dtb3":
                rate = classes.rates.get(t)
                if rate is None:
                    raise OutputInvariantError(f"cash is present on {t} without a rate")
                figures += [(f, None) for f in C.cash_cma(rate, classes.curves.get(t),
                                                           config.cma, code)]  # fmt: skip
            elif c.proxy == "market_aggregate":
                at = blocks.get(t)
                if at is None:
                    raise OutputInvariantError(f"equity's blocks have no month-end {t}")
                if at.blocks is None:
                    assert at.refused is not None
                    out.refuse(at.refused.value, 2 * ny)
                    continue
                eq = C.equity_cma(at.blocks, config.cma, code)
                bands = {y: C.assumption_band(at.blocks, y, config.cma) for y in years_all}
                figures += [(f, bands[f.years]) for f in eq.ex_valuation]
                figures += [(f, bands[f.years]) for f in eq.full]
                if eq.refused is not None:
                    out.refuse(eq.refused.value, ny)
        cash = {f.years: f for f, _ in figures if f.method == "cash"}
        figures += _fund_figures(t, present, funds, classes.curves.get(t), cash, s2, config, out)
        for f, band in figures:
            vol = s2.get((f.class_code, f.years))
            series = _CMA_SERIES[(f.method, f.variant)]
            notes = _figure_assumptions(f, vol, absent, config, band)
            _statistics(out, series, f.class_code, t, f.years, f.mu,
                        None if vol is None else vol.variance, notes, config, band)  # fmt: skip

        # The benchmark (§8.9): every present class's trailing history.
        for code in present:
            for y in years_all:
                tr = C.trailing(monthly[code], t, y)
                if isinstance(tr, C.TrailingRefused):
                    out.refuse(tr.reason.value)
                    continue
                notes = {
                    "mu_log": tr.mu,
                    "method": "trailing",
                    "n_months": tr.n_months,
                    "first_month": tr.first_month.isoformat(),
                    "label": tr.label,
                    "outcome_band_probs": list(config.cma.cma_band_probs),
                    "absent": [{"class": c, "reason": r} for c, r in absent],
                }
                _statistics(out, TRAILING, code, t, y, tr.mu, tr.variance, notes, config)

    tables: dict[str, pa.Table] = {}
    for name, rows in out.rows.items():
        if not rows:
            continue
        schema = D.fixed_schema(name)
        for r in rows:
            r["run_id"] = ""
        tables[name] = pa.Table.from_pylist(rows, schema=schema)
    lineage = [*classes.lineage, *equity.lineage, *served.lineage, *funds.lineage]
    return CmaTables(tables, out.refused, (min(counts), max(counts)), lineage)


# ---------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------


def month_end_origins(calendar: W.Calendar, start: date, end: date) -> list[date]:
    """The month-end sessions from ``start`` to ``end``: a CMA run's origins."""
    return [
        d
        for d, m in zip(calendar.sessions, calendar.month_end.tolist(), strict=True)
        if m == 1 and start <= d <= end
    ]


@dataclass
class Computed:
    """A run's origins and tables, and the lineage of every read, before its run id."""

    origins: list[date]
    made: CmaTables
    lineage: list[dict[str, Any]]


def compute_tables(
    source: Source, config: UsCmaConfig, start: date, end: date, *, live: bool
) -> Computed:
    """Everything a run of ``config`` from ``start`` to ``end`` computes, read from
    ``source``: what :func:`compute` writes, and the leakage test compares."""
    from norn import run as R

    wf = _source_config(config)
    if start < config.forecast_origin_start:
        raise UsageError(
            f"the first origin is the first month-end on or after "
            f"{config.forecast_origin_start}: a run starts there or after"
        )
    classes = C.asset_class_returns(
        source,
        config.history_start,
        end,
        config.asset_classes,
        aggregates_config=wf.aggregates,
        realized=wf.realized,
        universe=wf.universe,
    )
    calendar = classes.calendar
    assert calendar is not None
    origins = month_end_origins(calendar, start, end)
    if not origins:
        raise InputError(f"no month-end session from {start} to {end}: a CMA run's origins")
    R.release()
    equity = C.equity_months(
        source,
        config.history_start,
        end,
        config.cma,
        aggregates_config=wf.aggregates,
        realized=wf.realized,
        universe=wf.universe,
    )
    R.release()

    window = wf.garch.fit_window_max
    sessions = list(calendar.sessions)
    first = sessions.index(origins[0])
    flags = source.dq_flags(sessions[max(0, first - window + 1)], end)
    etf_ids = {c.security_id for c in config.asset_classes.classes if c.security_id is not None}
    mine = flags.table.filter(
        pc.is_in(flags.table["security_id"], value_set=pa.array(sorted(etf_ids), pa.int64()))
    )
    dq = R.input_dq(mine, sessions, origins, window, live)
    dq_block = dict(flags.lineage)
    dq_block["flag_ids"] = {str(s): v for s, v in dq.flag_ids.items()}
    del flags

    made = cma_tables(source, config, origins, classes, equity, dq.pairs)
    del classes, equity
    R.release()
    return Computed(origins, made, [*made.lineage, dq_block])


def compute(
    model: ModelVersion,
    start: date,
    end: date,
    factory: SourceFactory,
    out: Path,
    run_type: RunType,
    git_sha: str,
    started: datetime,
) -> RunResult:
    """One run of the CMA model version ``model`` over the month-ends from ``start`` to
    ``end``; see the module."""
    from norn import run as R

    config = model.config
    if not isinstance(config, UsCmaConfig):
        raise UsageError(f"{model.spec} is not a CMA model version")
    ref = ModelRef(model.name, model.version, model.model_family, model.checked())
    if start < config.forecast_origin_start:
        raise UsageError(
            f"{model.spec}'s first origin is the first month-end on or after "
            f"{config.forecast_origin_start}: a run of it starts there or after",
            model=model.spec,
        )
    live = provenance(run_type) == "live"
    got = compute_tables(factory(), config, start, end, live=live)
    origins, made = got.origins, got.made
    inputs = R.unique_lineage(got.lineage)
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
    tables = {name: R.with_run_id(t, run_id) for name, t in made.tables.items()}
    counts = WR.derive_counts(tables, origins)
    summary = Counts(
        universe=made.present,
        refused=dict(sorted(made.refused.items())),
        fallback=counts["fallback"],
        pending=counts["pending"],
        nonconverged=counts["nonconverged"],
        input_dq_rows=counts["input_dq_rows"],
        fits=counts["fits"],
    )
    limitations = R._limitations(
        [R.LIMIT_DIAGNOSTICS, LIMIT_ASSUMPTIONS, LIMIT_FUND_CMAS, LIMIT_AGGREGATE_DQ],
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
            flag_bits=A.FLAG_BITS,
            limitations=limitations,
        ),
        tables,
        summary,
    )
    return R.RunResult(run_id, artifact.path, artifact.manifest, origins=tuple(origins))
