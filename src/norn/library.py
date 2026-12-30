"""The model and series lifecycle: series definitions and model files (ADR 0008).

**Series** (ADR 0008 decisions 2-3). A series is a definition, a row of fafnir's
registry: target, level, method, unit, horizons, cadence, its benchmark. Its code is
never reused. :data:`SERIES` holds every series norn defines: those of ``us_vol_v1``,
``us_ret_v1`` and ``us_cma_v1``, and the realized estimates, which belong to no model and
carry their own ``definition_version`` (:func:`realized_code` names them).

**Model files** (ADR 0008, ADR 0009 decision 2). A version ``norn model new`` makes is a
JSON file: the registry's model row (name, version, family, start date, status, the
configuration, the series and ``config_hash``) under ``model_file_version`` 1. Reading
one refuses (exit 3) a file whose configuration no longer hashes to the value it
records: it was edited, and is not the version it names.

**The registry file** (:func:`registry_document`) is what ``norn registry export``
writes and ``fafnir forecast registry sync`` loads: the model's series, every realized
definition and the model row, checked against fafnir's schema and the rules the schema
cannot state.

**The lifecycle** (A6-7, norn#30; ADR 0008's amendment of 2026-12-12): ``norn series
add`` (:func:`add_series`) defines a research series of one of the walk-forward's
methods; ``norn model new`` (:func:`new_model`) makes a draft, holding a research
series' definition in its configuration and the statuses its source reached;
``norn model publish`` (:func:`publish_model`) marks a draft published, the owner's
decision, a CMA version on the owner's review (:func:`default_cma_series`);
``norn series retire`` (:func:`retire_series`) writes a series' row at a
later status. Each writes files fafnir's registry sync applies; none purges.

Built at A6-6 (norn#29) and A6-7 (norn#30).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, get_args

from norn import __version__
from norn import realized as R
from norn._planned import planned
from norn.aggregates import MARKET, aggregate_code, bucket_name
from norn.aggregates import names as aggregate_names
from norn.artifacts.registry import registry_rule_errors, validate_registry
from norn.errors import InputError, OutputInvariantError, UsageError
from norn.model import (
    MODELS,
    REALIZED_FLOOR,
    REALIZED_V1,
    RESEARCH_SERIES,
    RETURNS_V1,
    STATUSES,
    UNIVERSE_V1,
    WALK_FORWARD_V1,
    AggregatesConfig,
    AssetClass,
    AssetClassesConfig,
    Evaluation,
    Level,
    ModelFamily,
    ModelVersion,
    OwnerReview,
    Predecessor,
    RealizedConfig,
    SeriesDefinition,
    SeriesRef,
    Status,
    Target,
    Unit,
    UsCmaConfig,
    UsRetConfig,
    WalkForwardConfig,
    cma_config_from_dict,
    config_from_dict,
    config_to_dict,
    definition_from_dict,
    resolve_model,
    ret_config_from_dict,
)
from norn.universe import COMMON_STOCK

#: The horizons ``duk forecast`` serves a security volatility series (fafnir ADR 0044),
#: with 10 for VaR and ES (methodology §6.11); every one derived on read from the state
#: and parameters (fafnir ADR 0038 §3) but HAR's 63, 126 and 252, stored at month-ends.
_VOL_HORIZONS = (1, 5, 10, 21, 63, 126, 252)
#: What a series reads, by ``duk``'s names for those reads (``norn.data.READS``); a test
#: holds every series to them.
_PRICES = ("panel_prices", "panel_universe", "panel_rates", "panel_calendar")
_BARS = ("panel_bars", "panel_universe", "panel_calendar")


def _vol(
    code: str, name: str, description: str, method: str, ref: str, history: int, bench: str | None
) -> SeriesDefinition:
    har = method == "har_rv"
    horizons = tuple(sorted({*(1, 5, 21), *WALK_FORWARD_V1.har.horizons})) if har else _VOL_HORIZONS
    return SeriesDefinition(
        code=code,
        name=name,
        description=description,
        target="variance",
        level="security",
        method=method,
        unit="variance_per_session",
        horizons=horizons,
        stored_horizons=WALK_FORWARD_V1.har.har_horizons_month_end if har else (),
        cadence="daily",
        definition_ref=ref,
        definition_version="1",
        reads=(*_PRICES, *(("panel_bars",) if har else ())),
        min_history_sessions=history,
        benchmark=bench,
    )


_GARCH = WALK_FORWARD_V1.garch.history_min_garch
_EWMA_HAR = WALK_FORWARD_V1.har.history_min_ewma_har
VOLATILITY_SERIES: tuple[SeriesDefinition, ...] = (
    _vol(
        "sec_vol_ewma",
        "Security volatility, EWMA",
        "RiskMetrics EWMA variance of daily log total returns: the benchmark every "
        "security volatility challenger must beat (methodology §6.2).",
        "ewma",
        "norn.volatility.ewma",
        _EWMA_HAR,
        None,
    ),
    _vol(
        "sec_vol_garch_t",
        "Security volatility, GARCH(1,1)-t",
        "GARCH(1,1) with Student-t innovations, refit each month-end on up to 2,520 "
        "sessions; capped and blended above 63 sessions (methodology §6.3-§6.6).",
        "garch_t",
        "norn.volatility.garch",
        _GARCH,
        "sec_vol_ewma",
    ),
    _vol(
        "sec_vol_gjr_skewt",
        "Security volatility, GJR-GARCH(1,1) skew-t",
        "GJR-GARCH(1,1) with Hansen's skewed t, refit each month-end on up to 2,520 "
        "sessions; capped and blended above 63 sessions (methodology §6.3-§6.6).",
        "gjr_skewt",
        "norn.volatility.garch",
        _GARCH,
        "sec_vol_ewma",
    ),
    _vol(
        "sec_vol_har_rv",
        "Security volatility, HAR-RV",
        "Corsi's HAR on daily, weekly and monthly realized variance; its horizons above "
        "21 sessions are stored at month-ends, blended toward V̄ (methodology §6.8).",
        "har_rv",
        "norn.volatility.har",
        _EWMA_HAR,
        "sec_vol_ewma",
    ),
)

#: The realized estimate's name (:func:`norn.realized.estimates`) to its series code:
#: (pattern, code template, method, unit, what it is).
_REALIZED: tuple[tuple[str, str, str, Unit, str], ...] = (
    (
        r"trailing_total_(\d+)m",
        "sec_ret_total_{}m",
        "trailing_total",
        "log_return",
        "Trailing total log return over {} months, gap returns included (methodology §5.1).",
    ),
    (
        r"trailing_excess_(\d+)m",
        "sec_ret_excess_{}m",
        "trailing_excess",
        "log_return",
        "Trailing log return over {} months in excess of the risk-free rate (§5.1).",
    ),
    (
        r"cc_(\d+)",
        "sec_rv_cc_{}",
        "close_to_close",
        "variance_per_session",
        "Close-to-close variance over the trailing {} sessions, zero mean (§5.2).",
    ),
    (
        r"(ewma)",
        "sec_rv_{}",
        "ewma",
        "variance_per_session",
        "The EWMA variance state, lambda 0.94, as a realized estimate (§5.3).",
    ),
    (
        r"parkinson_(\d+)",
        "sec_rv_pk_{}",
        "parkinson",
        "variance_per_session",
        "Parkinson high-low variance over the trailing {} sessions (§5.4).",
    ),
    (
        r"yang_zhang_(\d+)",
        "sec_rv_yz_{}",
        "yang_zhang",
        "variance_per_session",
        "Yang-Zhang range-based variance over the trailing {} sessions (§5.4).",
    ),
    (
        r"semidev_(\d+)",
        "sec_rv_semidev_{}",
        "semideviation",
        "variance_per_session",
        "Downside semivariance against zero excess return over the trailing {} sessions (§5.5).",
    ),
)


def _realized_match(estimate: str) -> tuple[str, str, Unit, str, str]:
    for pattern, template, method, unit, what in _REALIZED:
        m = re.fullmatch(pattern, estimate)
        if m:
            arg = m.group(1)
            return template.format(arg), method, unit, what.format(arg), arg
    raise ValueError(f"no series code for the realized estimate {estimate!r}")


def realized_code(estimate: str) -> str:
    """The series code of a realized estimate: ``yang_zhang_21`` is ``sec_rv_yz_21``."""
    return _realized_match(estimate)[0]


def realized_series(config: RealizedConfig = REALIZED_V1) -> tuple[SeriesDefinition, ...]:
    """Every realized estimate as a model-independent definition (ADR 0008 decision 3)."""
    out = []
    for estimate in R.estimates(config):
        code, method, unit, what, arg = _realized_match(estimate)
        windowed = arg.isdigit() and not estimate.startswith("trailing_")
        ranged = method in ("parkinson", "yang_zhang")
        history = int(arg) if windowed else (config.ewma.ewma_seed_n if method == "ewma" else None)
        out.append(
            SeriesDefinition(
                code=code,
                name=f"Realized, {estimate.replace('_', ' ')}",
                description=what,
                target="realized",
                level="security",
                method=method,
                unit=unit,
                horizons=(),
                stored_horizons=(),
                cadence="daily",
                definition_ref="norn.realized",
                definition_version="1",
                reads=_BARS if ranged else _PRICES,
                min_history_sessions=history,
                benchmark=None,
            )
        )
    return tuple(out)


#: The horizons of ``us_cma_v1``'s series (methodology §8): 3, 5 and 10 years.
_CMA_HORIZONS = tuple(252 * y for y in (3, 5, 10))
#: What a class's monthly returns read (§8.1): prices for equity and the ETFs, the
#: rates for cash, the curve for the buckets.
_CLASSES = (*_PRICES, "panel_attribute_snapshots", "panel_treasury_rates")
#: The real and corporate yields of §8.11, read by vintage from fafnir's indicators.
_YIELDS = "panel_indicator_vintages"


def _cma(
    code: str,
    name: str,
    description: str,
    target: Target,
    level: Level,
    method: str,
    unit: Unit,
    horizons: tuple[int, ...],
    reads: tuple[str, ...],
    bench: str | None,
) -> SeriesDefinition:
    return SeriesDefinition(
        code=code,
        name=name,
        description=description,
        target=target,
        level=level,
        method=method,
        unit=unit,
        horizons=horizons,
        stored_horizons=horizons,
        cadence="month_end",
        definition_ref="norn.cma",
        definition_version="1",
        reads=reads,
        min_history_sessions=None,
        benchmark=bench,
    )


_TRAILING = "ac_cma_trailing"
#: ``us_cma_v1``'s series (ADR 0003's long-horizon row; methodology §8): the CMAs and
#: their benchmark, the classes' and aggregates' long-horizon volatility, the covariance
#: and the reverse-optimization cross-check. Every one month-end, stored.
CMA_SERIES: tuple[SeriesDefinition, ...] = (
    _cma(
        _TRAILING,
        "Asset class, trailing history",
        "Each class's annualized geometric return and volatility over its last 3, 5 or 10 "
        "years of monthly log total returns: the benchmark of the CMAs and the long "
        "horizons, a track record (ADR 0003; methodology §8.9).",
        "cma",
        "asset_class",
        "trailing",
        "annual_rate",
        _CMA_HORIZONS,
        _CLASSES,
        None,
    ),  # fmt: skip
    _cma(
        "ac_cma_building_block",
        "US equity CMA, building blocks",
        "Grinold-Kroner: dividend and net buyback yields, real earnings growth, inflation "
        "and the valuation term, the full total (methodology §8.2).",
        "cma",
        "asset_class",
        "building_block",
        "annual_rate",
        _CMA_HORIZONS,
        (*_CLASSES, "panel_statements"),
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_building_block_exval",
        "US equity CMA, building blocks without valuation",
        "The building blocks' total without the valuation term, which exists from about "
        "2014: the definition the ERP uses over the whole backfill (methodology §8.2).",
        "cma",
        "asset_class",
        "building_block_exval",
        "annual_rate",
        _CMA_HORIZONS,
        (*_CLASSES, "panel_statements"),
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_yield_rolldown",
        "Treasury CMA, yield and roll-down",
        "A constant-maturity bucket's yield plus its roll-down along the curve as known at "
        "the origin, an approximation (methodology §8.3).",
        "cma",
        "asset_class",
        "yield_rolldown",
        "annual_rate",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_cash",
        "Cash CMA, path to a long-run level",
        "The 3-month bill rate reverting exponentially to a stated long-run level "
        "(methodology §8.4).",
        "cma",
        "asset_class",
        "cash_path",
        "annual_rate",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_vol_long_gjr_skewt",
        "Asset class long-horizon volatility, GJR-skew-t",
        "US equity's and the ETF classes' variance at 3, 5 and 10 years from us_vol_v1@1's "
        "GJR-skew-t state, capped and blended toward an expanding V-bar (methodology §8.5).",
        "variance",
        "asset_class",
        "gjr_skewt",
        "variance_per_session",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_vol_long_sample",
        "Asset class long-horizon volatility, monthly sample",
        "A Treasury bucket's and cash's variance at 3, 5 and 10 years: 12 times the sample "
        "variance of the monthly log returns, expanding (methodology §8.5).",
        "variance",
        "asset_class",
        "sample_monthly",
        "variance_per_session",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "agg_vol_long_gjr_skewt",
        "Aggregate long-horizon volatility, GJR-skew-t",
        "The market's and the size buckets' variance at 3, 5 and 10 years from us_vol_v1@1's "
        "GJR-skew-t state, capped and blended toward an expanding V-bar (methodology §8.5).",
        "variance",
        "aggregate",
        "gjr_skewt",
        "variance_per_session",
        _CMA_HORIZONS,
        (*_PRICES, "panel_attribute_snapshots"),
        None,
    ),  # fmt: skip
    _cma(
        "ac_cov_lw",
        "Asset-class covariance, Ledoit-Wolf",
        "Ledoit and Wolf's constant-correlation shrinkage of the monthly sample covariance, "
        "positive semi-definite or refused: the covariance benchmark (methodology §8.7).",
        "covariance",
        "asset_class",
        "lw",
        "monthly_covariance",
        (),
        _CLASSES,
        None,
    ),  # fmt: skip
    _cma(
        "ac_cov_ewma",
        "Asset-class covariance, EWMA",
        "The finite-window normalized EWMA of monthly log returns, lambda 0.97 (methodology §8.7).",
        "covariance",
        "asset_class",
        "ewma",
        "monthly_covariance",
        (),
        _CLASSES,
        "ac_cov_lw",
    ),  # fmt: skip
    _cma(
        "ac_ro_implied",
        "Reverse-optimization implied returns",
        "Pi = delta Sigma w: the annual arithmetic excess returns that make the stated "
        "reference weights mean-variance optimal, beside the CMAs and never in their place "
        "(methodology §8.8).",
        "cma",
        "asset_class",
        "reverse_optimization",
        "annual_rate",
        (),
        _CLASSES,
        None,
    ),  # fmt: skip
    _cma(
        "ac_cma_payout_growth",
        "Foreign equity CMA, payout yield and growth",
        "The class's fund's payout yield over three years, a stated real growth per share and "
        "inflation, with no valuation term (methodology §8.11).",
        "cma",
        "asset_class",
        "payout_growth",
        "annual_rate",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_real_yield",
        "TIPS CMA, real yield and roll-down",
        "The real par yield at seven years and its roll-down as known at the origin, plus "
        "inflation, an approximation (methodology §8.11).",
        "cma",
        "asset_class",
        "real_yield",
        "annual_rate",
        _CMA_HORIZONS,
        (*_CLASSES, _YIELDS),
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_credit_spread",
        "US core bond CMA, Treasury yield and credit spread",
        "The Treasury par curve raised by a stated share of the high-quality corporate "
        "spread, with the roll-down and no default loss, an approximation (methodology §8.11).",
        "cma",
        "asset_class",
        "credit_spread",
        "annual_rate",
        _CMA_HORIZONS,
        (*_CLASSES, _YIELDS),
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_yield_ratio",
        "Municipal bond CMA, ratio to Treasuries",
        "A stated ratio of the Treasury par curve and its roll-down, before any tax: federally "
        "tax-exempt income, not grossed up (methodology §8.11).",
        "cma",
        "asset_class",
        "yield_ratio",
        "annual_rate",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
    _cma(
        "ac_cma_cash_excess",
        "Commodities CMA, cash plus an excess",
        "Cash's arithmetic return and a stated expected excess (methodology §8.11).",
        "cma",
        "asset_class",
        "cash_excess",
        "annual_rate",
        _CMA_HORIZONS,
        _CLASSES,
        _TRAILING,
    ),  # fmt: skip
)


def _ret(code: str, name: str, description: str, method: str) -> SeriesDefinition:
    return SeriesDefinition(
        code=code,
        name=name,
        description=description,
        target="return",
        level="security",
        method=method,
        unit="log_return",
        horizons=RETURNS_V1.return_horizons,
        stored_horizons=RETURNS_V1.return_horizons,
        cadence="month_end",
        definition_ref="norn.returns",
        definition_version="1",
        reads=(*_PRICES, "panel_attribute_snapshots"),
        min_history_sessions=UNIVERSE_V1.history_min_returns,
        benchmark=None,
    )


#: ``us_ret_v1``'s series (ADR 0003; methodology §7): both benchmarks, both month-end
#: and stored. Each reads, beside the reads named, the runs of the two model versions
#: its configuration names (the predictive variance, the equity premium).
RETURN_SERIES: tuple[SeriesDefinition, ...] = (
    _ret(
        "sec_ret_shrunk_mean",
        "Security return, shrunk mean",
        "The risk-free return held flat plus the James-Stein shrunk 60-month mean excess "
        "log return, toward the size bucket's mean: an expected cumulative log total "
        "return (methodology §7.2).",
        "shrunk_mean",
    ),
    _ret(
        "sec_ret_capm",
        "Security return, CAPM-implied",
        "ln(exp(F) + beta ERP) - V/2: the risk-free return held flat, a Vasicek beta on the "
        "input market aggregate and us_cma_v1's ex-valuation equity premium, as an "
        "expected cumulative log total return (methodology §7.3).",
        "capm",
    ),
)

#: Every series norn defines, by code.
SERIES: dict[str, SeriesDefinition] = {
    s.code: s for s in (*VOLATILITY_SERIES, *CMA_SERIES, *RETURN_SERIES, *realized_series())
}


def definition_of(model: ModelVersion, code: str) -> SeriesDefinition:
    """The definition of a series ``model`` names: its research definition, or the
    library's."""
    for d in model.research:
        if d.code == code:
            return d
    return SERIES[code]


def _rank(status: Status) -> int:
    return STATUSES.index(status)


def _floored(model: ModelVersion, key: str, status: Status) -> Status:
    floor = dict(model.status_floor).get(key)
    return status if floor is None or _rank(floor) <= _rank(status) else floor


def series_status(model: ModelVersion, ref: SeriesRef) -> Status:
    """A model series' status as a registry export states it (ADR 0008 decisions 6-7):
    in a draft, ``candidate``; in a published version the benchmark is ``active`` and a
    challenger ``candidate`` until a later version, published on the evidence that it beat
    the benchmark, makes it active. A CMA is not tested (ADR 0003 decision 7): the
    challengers the owner's review names are active in the version published on it. So are
    those a volatility or return version's recorded evaluation names (the amendment of
    2026-12-30). Never
    below the status the versions before reached (the version's status floor, A6-7):
    fafnir's sync refuses a status that moves back."""
    status: Status = "candidate"
    if model.status == "published":
        reviewed = model.review is not None and ref.code in model.review.serves
        beat = model.evaluation is not None and ref.code in model.evaluation.serves
        if ref.role == "benchmark" or reviewed or beat:
            status = "active"
    return _floored(model, ref.code, status)


def cma_series_by_class(config: UsCmaConfig) -> dict[str, tuple[str, ...]]:
    """Each asset class's expected-return series, in the configuration's order of classes:
    the series a run writes its figures under (``norn.cma_run``), the trailing history
    and the reverse-optimization cross-check aside. Empty for a class without a CMA."""
    fund = config.fund_cma
    of_fund = {p.class_code: "ac_cma_payout_growth" for p in fund.payout_growth}
    for section, code in (
        (fund.real_yield, "ac_cma_real_yield"),
        (fund.credit_spread, "ac_cma_credit_spread"),
        (fund.yield_ratio, "ac_cma_yield_ratio"),
        (fund.cash_excess, "ac_cma_cash_excess"),
    ):
        if section is not None:
            of_fund[section.class_code] = code
    of_proxy = {
        "market_aggregate": ("ac_cma_building_block", "ac_cma_building_block_exval"),
        "treasury_curve": ("ac_cma_yield_rolldown",),
        "dtb3": ("ac_cma_cash",),
    }
    return {
        c.code: of_proxy[c.proxy]
        if c.proxy != "etf"
        else ((of_fund[c.code],) if c.code in of_fund else ())
        for c in config.asset_classes.classes
    }


def default_cma_series(model: ModelVersion) -> dict[str, str | None]:
    """The series ``duk forecast cma`` serves each class of a CMA version when no method
    is named: its one active challenger, or none for a class that has no CMA, whose past
    average is read by name (fafnir ADR 0044, class by class).

    Refused (exit 3) for a published version that would serve a past average for a class
    that has a CMA, or two CMAs for one class: one without the owner's review, or whose
    review leaves a class out, names two series of one class or names a series that is no
    class's CMA; and one whose status floor holds a second series of a class active."""
    if not isinstance(model.config, UsCmaConfig):
        raise UsageError(f"{model.spec} is a {model.model_family} model: it has no CMAs")
    by_class = cma_series_by_class(model.config)
    refs = {s.code: s for s in model.series}
    problems: list[str] = []
    if model.status == "published" and model.review is None:
        problems.append("it has no owner's review, and no test makes a CMA active")
    if model.review is not None:
        known = {code for codes in by_class.values() for code in codes}
        stray = [c for c in model.review.serves if c not in known]
        if stray:
            problems.append(f"the review names {', '.join(stray)}, no class's CMA")
    out: dict[str, str | None] = {}
    for cls, codes in by_class.items():
        held = [c for c in codes if c in refs]
        active = [c for c in held if series_status(model, refs[c]) == "active"]
        if len(active) > 1:
            problems.append(f"{cls} has several active: {', '.join(active)}")
        elif held and not active and model.status == "published":
            problems.append(f"{cls} has none active, of {', '.join(held)}")
        out[cls] = active[0] if active else None
    if problems:
        raise InputError(
            f"{model.spec}: a CMA version is published on the owner's review, which names "
            "the one series each class serves by default (ADR 0008's amendment of "
            "2026-12-29): " + "; ".join(problems),
            model=model.spec,
            problems=problems,
        )
    return out


def check_evaluation(model: ModelVersion) -> None:
    """Refuse (exit 3) a published volatility or return version with two active challengers
    of one target and level that share a horizon, by its evaluation or its status floor:
    ``duk forecast`` serves the one active challenger and refuses to choose between two."""
    if model.status != "published" or model.model_family == "cma":
        return
    active = [
        definition_of(model, s.code)
        for s in model.series
        if s.role == "challenger" and series_status(model, s) == "active"
    ]
    problems = [
        f"{a.code} and {b.code}"
        for i, a in enumerate(active)
        for b in active[i + 1 :]
        if (a.target, a.level) == (b.target, b.level) and set(a.horizons) & set(b.horizons)
    ]
    if problems:
        raise InputError(
            f"{model.spec}: {'; '.join(problems)} would both be active for the same reads, and "
            "duk forecast refuses to choose: an evaluation makes one of them the default "
            "(ADR 0008's amendment of 2026-12-30)",
            model=model.spec,
            problems=problems,
        )


def realized_status(model: ModelVersion) -> Status:
    """The realized definitions' status beside ``model``: ``research`` beside a draft and
    ``active`` beside a published version, never below the floor."""
    status: Status = "active" if model.status == "published" else "research"
    return _floored(model, REALIZED_FLOOR, status)


# ---------------------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------------------

MODEL_FILE_VERSION = 1


def model_row(model: ModelVersion) -> dict[str, Any]:
    """The registry's model row: the document, the version, the status and the hash."""
    doc = model.document()
    return {
        "name": doc["name"],
        "version": model.version,
        "model_family": doc["model_family"],
        "start_date": doc["start_date"],
        "status": model.status,
        "config": doc["config"],
        "config_hash": model.checked(),
        "series": doc["series"],
    }


def model_file_text(model: ModelVersion) -> str:
    """A model file's text: the model row under ``model_file_version``, and, for a
    version ``norn model new`` made, its predecessor and status floor (A6-7), and for a
    published CMA version the owner's review, and for another the evaluation that made its
    challengers active."""
    body: dict[str, Any] = {"model_file_version": MODEL_FILE_VERSION, **model_row(model)}
    if model.predecessor is not None:
        body["predecessor"] = model.predecessor.as_dict()
    if model.status_floor:
        body["status_floor"] = dict(model.status_floor)
    if model.review is not None:
        body["owner_review"] = {
            "record": model.review.record,
            "serves": list(model.review.serves),
        }
    if model.evaluation is not None:
        body["evaluation"] = {
            "report": model.evaluation.report,
            "serves": list(model.evaluation.serves),
        }
    return _json(body)


_MODEL_KEYS = {
    "model_file_version",
    "name",
    "version",
    "model_family",
    "start_date",
    "status",
    "config",
    "config_hash",
    "series",
}
#: Keys a version ``norn model new`` made adds (A6-7), and the review a published CMA
#: version rests on, or the evaluation another's default does. None is in the hash: they
#: say where the version came from, what its registry file must not move back, and which
#: series it serves by default.
_OPTIONAL_KEYS = {"predecessor", "status_floor", "owner_review", "evaluation"}


def load_model_file(path: str | Path) -> ModelVersion:
    """A model version from its file, refused (exit 3) if it is not one, names a series
    norn does not define, or no longer hashes to the ``config_hash`` it records."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read the model file {p}: {exc}", path=str(p)) from exc
    if not isinstance(data, dict) or data.get("model_file_version") != MODEL_FILE_VERSION:
        raise InputError(f"{p}: not a model file (model_file_version {MODEL_FILE_VERSION})")
    if not _MODEL_KEYS <= set(data) <= _MODEL_KEYS | _OPTIONAL_KEYS:
        extra = sorted(set(data) - _MODEL_KEYS - _OPTIONAL_KEYS)
        missing = sorted(_MODEL_KEYS - set(data))
        raise InputError(f"{p}: unknown keys {extra} or missing {missing}", path=str(p))
    if data["status"] not in ("draft", "published"):
        raise InputError(f"{p}: status must be draft or published", path=str(p))
    family = data["model_family"]
    if family not in get_args(ModelFamily):
        raise InputError(f"{p}: {family!r} is not one of {list(get_args(ModelFamily))}")
    if not isinstance(data["config"], dict):
        raise InputError(f"{p}: config must be an object", path=str(p))
    engine = dict(data["config"])
    config: WalkForwardConfig | UsCmaConfig | UsRetConfig
    research: tuple[SeriesDefinition, ...] = ()
    if family == "cma":
        config = cma_config_from_dict(engine)
    elif family == "return":
        config = ret_config_from_dict(engine)
    else:
        research = _research(engine.pop(RESEARCH_SERIES, None), p)
        config = config_from_dict(engine)
    if data["start_date"] != config.forecast_origin_start.isoformat():
        raise InputError(
            f"{p}: start_date {data['start_date']} is not the configuration's "
            f"forecast_origin_start {config.forecast_origin_start}: one date, stated once"
        )
    series = data["series"]
    if not isinstance(series, list) or not all(isinstance(s, dict) for s in series):
        raise InputError(f"{p}: series must be a list of objects", path=str(p))
    refs = []
    defined = {**SERIES, **{d.code: d for d in research}}
    for s in series:
        if set(s) != {"code", "role", "position", "definition_version"}:
            raise InputError(f"{p}: a series names code, role, position and definition_version")
        if s["code"] not in defined:
            raise InputError(
                f"{p}: norn defines no series {s['code']!r}, and the file has no research "
                "definition of it",
                series=s["code"],
            )
        if s["role"] not in ("benchmark", "challenger"):
            raise InputError(f"{p}: {s['code']}: role must be benchmark or challenger")
        if s["definition_version"] != defined[s["code"]].definition_version:
            raise InputError(
                f"{p}: {s['code']} definition_version {s['definition_version']!r} is not its "
                f"definition's {defined[s['code']].definition_version!r}"
            )
        refs.append(SeriesRef(s["code"], s["role"], s["position"], s["definition_version"]))
    recorded = data["config_hash"]
    model = ModelVersion(
        name=data["name"],
        version=data["version"],
        model_family=family,
        status=data["status"],
        config=config,
        series=tuple(refs),
        published_hash=recorded if data["status"] == "published" else None,
        research=research,
        predecessor=_predecessor(data.get("predecessor"), p),
        status_floor=_status_floor(data.get("status_floor"), p),
        review=_owner_review(data.get("owner_review"), p),
        evaluation=_evaluation(data.get("evaluation"), p),
    )
    found = model.computed_hash()
    if found != recorded:
        raise InputError(
            f"{p}: {model.spec} hashes to {found[:12]}, not the {str(recorded)[:12]} the file "
            "records: it was edited, and is not the version it names. A change is a new "
            "version (norn model new)",
            path=str(p),
            config_hash=found,
            recorded=recorded,
        )
    if model.status == "published" and family == "cma":
        default_cma_series(model)
    check_evaluation(model)
    return model


# ---------------------------------------------------------------------------------------
# The registry file
# ---------------------------------------------------------------------------------------


#: The constant-maturity tenors of fafnir's Treasury curve (``duk yc``; fafnir migration
#: 0050), by maturity in months: the FRED codes a curve read returns.
DGS_TENORS: tuple[tuple[int, str], ...] = (
    (1, "DGS1MO"),
    (3, "DGS3MO"),
    (6, "DGS6MO"),
    (12, "DGS1"),
    (24, "DGS2"),
    (36, "DGS3"),
    (60, "DGS5"),
    (84, "DGS7"),
    (120, "DGS10"),
    (240, "DGS20"),
    (360, "DGS30"),
)
#: The risk-free rate cash is proxied by (methodology §7.1, §8.4).
RISK_FREE_SERIES = "DTB3"
#: The registry's duration buckets, shortest first: the Treasury classes in order of
#: key maturity (``AssetClassesConfig`` holds them distinct and ascending).
_DURATION_BUCKETS = ("short", "intermediate", "long")
_DEFINITION_VERSION = "1"


def aggregate_rows(config: AggregatesConfig) -> list[dict[str, Any]]:
    """The registry's rows for the aggregates a run built on ``config`` makes: the market
    and the size buckets (methodology §4.2-§4.3), each with its membership rule. Sectors
    are gated (§4.4) and never built, so they have no row."""
    members = {
        "members": "covered common stock, at the close of s - 1",
        "share_class_role": config.member_share_class_role,
        "currency": config.member_currency,
        "market_cap": "point in time, above zero",
        "halt_carry_max_days": config.halt_carry_max_days,
        "screened_close": "not a member on the next session",
    }
    rows = []
    for name in aggregate_names(config):
        if name == MARKET:
            row_name, kind = "US market", "market"
            definition = {**members, "review": "daily"}
        else:
            bucket = int(name.rpartition("_")[2])
            assert name == bucket_name(bucket)
            row_name, kind = f"US size bucket {bucket} of {config.size_buckets}", "size_bucket"
            definition = {
                **members,
                "bucket": bucket,
                "buckets": config.size_buckets,
                "breakpoints": (
                    "count quantiles of members' market cap at each month-end, bucket 1 "
                    "smallest, ties by security_id"
                ),
                "review": "month_end, effective from the next session",
            }
        rows.append(
            {
                "code": aggregate_code(name),
                "name": row_name,
                "kind": kind,
                "universe": COMMON_STOCK,
                "weighting": "cap_prior_close",
                "definition": definition,
                "definition_version": _DEFINITION_VERSION,
                "first_date": None,
                "status": "active",
                "gate": None,
            }
        )
    return rows


def _bracketing_tenors(maturity_years: int) -> list[str]:
    """The DGS tenors that bracket [M - 1, M] years, the maturities a Treasury bucket's
    yield and roll-down read (methodology §8.3), when every tenor is present."""
    lo, hi = 12 * (maturity_years - 1), 12 * maturity_years
    grid = [m for m, _ in DGS_TENORS]
    if lo < grid[0] or hi > grid[-1]:
        raise OutputInvariantError(
            f"a key maturity of {maturity_years} years is outside the Treasury curve"
        )
    below = max(m for m in grid if m <= lo)
    above = min(m for m in grid if m >= hi)
    return [code for m, code in DGS_TENORS if below <= m <= above]


def asset_class_rows(config: AssetClassesConfig) -> list[dict[str, Any]]:
    """The registry's rows for the asset classes (methodology §8.1; ADR 0004 decisions
    8-10): each class's construction and its proxy."""
    treasuries = [c for c in config.classes if c.proxy == "treasury_curve"]
    if len(treasuries) != len(_DURATION_BUCKETS):
        raise OutputInvariantError(
            f"the registry has {len(_DURATION_BUCKETS)} duration buckets and the "
            f"configuration {len(treasuries)} Treasury classes: each needs its own"
        )
    bucket_of = {c.code: b for c, b in zip(treasuries, _DURATION_BUCKETS, strict=True)}
    interpolated = (
        "Yields are linear in maturity between the DGS tenors present in the curve as "
        "known at t; these tenors bracket the key maturity and the one a year shorter "
        "when every tenor is present. A curve older than "
        f"{config.curve_max_age_days} calendar days is no curve (curve_missing)."
    )

    def row(c: AssetClass) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": c.code,
            "name": c.name,
            "proxy_aggregate": None,
            "proxy_security_id": None,
            "curve_series": None,
            "duration_bucket": None,
            "inception_date": None,
            "first_origin": None,
            "gap_note": None,
            "status": "active",
        }
        if c.proxy == "market_aggregate":
            out.update(construction="aggregate", proxy_aggregate=aggregate_code(MARKET))
        elif c.proxy == "treasury_curve":
            assert c.maturity_years is not None
            out.update(
                construction="treasury_curve",
                curve_series=_bracketing_tenors(c.maturity_years),
                duration_bucket=bucket_of[c.code],
                gap_note=interpolated,
            )
        elif c.proxy == "dtb3":
            out.update(construction="risk_free", curve_series=[RISK_FREE_SERIES])
        else:
            assert c.proxy == "etf" and c.security_id is not None
            out.update(
                construction="proxy_security",
                proxy_security_id=c.security_id,
                gap_note=(
                    f"Present from {config.class_warmup_sessions} sessions after "
                    f"{c.ticker}'s first bar (class_warmup_sessions)."
                ),
            )
        return out

    return [row(c) for c in config.classes]


def resolve_input(
    spec: str,
    models: Mapping[str, ModelVersion] | None = None,
    *,
    flag: str = "--input-model-file",
) -> ModelVersion:
    """The model version ``spec`` names in another's configuration: one of ``models``
    (versions read from their files, given with ``flag``), or a built-in one."""
    given = (models or {}).get(spec)
    if given is not None:
        given.checked()
        return given
    try:
        return resolve_model(spec)
    except InputError as exc:
        raise InputError(
            f"{exc.message}: a version norn model new made is given with {flag}",
            **exc.context,
        ) from exc


def _aggregates_of(
    model: ModelVersion, models: Mapping[str, ModelVersion] | None = None
) -> AggregatesConfig:
    """The aggregates a model's run builds: a volatility model's own; a CMA model's are
    its long-volatility source's, whose configuration its run walks (§8.5); a return
    model's are its variance model's, whose market and size buckets it reads (§7.6)."""
    config = model.config
    if isinstance(config, WalkForwardConfig):
        return config.aggregates
    named = (
        config.variance_model
        if isinstance(config, UsRetConfig)
        else config.long_volatility.source_model
    )
    source = resolve_input(named, models).config
    if not isinstance(source, WalkForwardConfig):
        raise OutputInvariantError(
            f"{model.spec}: the source of its aggregates, {named}, is not a volatility model"
        )
    return source.aggregates


def registry_document(
    model: ModelVersion, git_sha: str, models: Mapping[str, ModelVersion] | None = None
) -> dict[str, Any]:
    """The registry file for ``model``: its series, every realized definition, the
    aggregates its run builds, its asset classes, and its model row; refused (exit 4)
    if fafnir's schema or its stated rules reject it, and (exit 3) a published version by
    :func:`default_cma_series` or :func:`check_evaluation`. ``models`` holds the versions
    ``model`` names that are read from files (:func:`resolve_input`)."""
    if isinstance(model.config, UsCmaConfig):
        default_cma_series(model)
    check_evaluation(model)
    series = [definition_of(model, s.code).row(series_status(model, s)) for s in model.series]
    realized = realized_status(model)
    if isinstance(model.config, WalkForwardConfig):
        # The realized definitions travel with the volatility model, whose run makes
        # them: a CMA model's file has none to state.
        series += [d.row(realized) for d in realized_series(model.config.realized)]
    doc: dict[str, Any] = {
        "registry_version": 1,
        "generated_by": {"tool": "norn", "version": __version__, "git_sha": git_sha},
        "series": series,
        # The entities the model's rows name: fafnir's sync stores them before a run
        # that names one can load (forecast.aggregate_def, forecast.asset_class_def).
        "aggregates": aggregate_rows(_aggregates_of(model, models)),
        "models": [model_row(model)],
    }
    if isinstance(model.config, UsCmaConfig):
        doc["asset_classes"] = asset_class_rows(model.config.asset_classes)
    validate_registry(doc)
    problems = registry_rule_errors(doc)
    if problems:
        raise OutputInvariantError(
            "the registry file breaks rules fafnir's registry sync enforces: "
            + "; ".join(problems[:5]),
            errors=problems,
        )
    return doc


def write_registry(
    model: ModelVersion,
    out: Path,
    git_sha: str,
    models: Mapping[str, ModelVersion] | None = None,
) -> dict[str, Any]:
    """Write the registry file, whole or not at all (a temporary file renamed)."""
    doc = registry_document(model, git_sha, models)
    write_text(out, _json(doc))
    return doc


def _json(body: Any) -> str:
    return json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write_text(out: Path, text: str) -> None:
    """Write a file whole or not at all: a temporary file beside it, renamed."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".partial")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _research(value: Any, p: Path) -> tuple[SeriesDefinition, ...]:
    """The research definitions a model file's configuration holds, each checked as
    ``norn series add`` checks one; none when the key is absent."""
    if value is None:
        return ()
    if not isinstance(value, list) or not value:
        raise InputError(f"{p}: {RESEARCH_SERIES} is a non-empty list when present")
    found = tuple(definition_from_dict(v, f"{p}: {RESEARCH_SERIES}") for v in value)
    for d in found:
        check_series(d, str(p))
    return found


def _predecessor(value: Any, p: Path) -> Predecessor | None:
    if value is None:
        return None
    keys = {"name", "version", "config_hash"}
    if (
        not isinstance(value, dict)
        or set(value) != keys
        or not all(isinstance(v, str) for v in value.values())
    ):
        raise InputError(
            f"{p}: predecessor names the name, version and config_hash it was made from"
        )
    return Predecessor(value["name"], value["version"], value["config_hash"])


def _owner_review(value: Any, p: Path) -> OwnerReview | None:
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"record", "serves"}
        or not isinstance(value["record"], str)
        or not isinstance(value["serves"], list)
        or not all(isinstance(c, str) for c in value["serves"])
    ):
        raise InputError(f"{p}: owner_review holds its record and the series it serves")
    return OwnerReview(value["record"], tuple(value["serves"]))


def _evaluation(value: Any, p: Path) -> Evaluation | None:
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or set(value) != {"report", "serves"}
        or not isinstance(value["report"], str)
        or not isinstance(value["serves"], list)
        or not all(isinstance(c, str) for c in value["serves"])
    ):
        raise InputError(f"{p}: evaluation must hold report and serves, a list of codes")
    return Evaluation(value["report"], tuple(value["serves"]))


def _status_floor(value: Any, p: Path) -> tuple[tuple[str, Status], ...]:
    if value is None:
        return ()
    if not isinstance(value, dict) or not value:
        raise InputError(f"{p}: status_floor is a non-empty object of code to status")
    out: list[tuple[str, Status]] = []
    for code, status in sorted(value.items()):
        if status not in STATUSES:
            raise InputError(f"{p}: status_floor {code}: {status!r} is not a status")
        out.append((code, status))
    return tuple(out)


# ---------------------------------------------------------------------------------------
# norn series add (A6-7)
# ---------------------------------------------------------------------------------------

#: A series code: lower case, digits and underscores, as fafnir's registry takes them.
CODE = re.compile(r"[a-z][a-z0-9_]{0,62}")
#: The methods the walk-forward computes, each by the library series that defines how:
#: what a series ``norn series add`` defines can name (A6-7). A new method is code in
#: ``norn.volatility`` and the walk-forward, in a release, first.
METHODS: dict[str, SeriesDefinition] = {d.method: d for d in VOLATILITY_SERIES}
SERIES_FILE = "series.json"
SERIES_FILE_VERSION = 1


def check_series(d: SeriesDefinition, where: str) -> None:
    """Refuse (exit 3) a definition the engine cannot compute as it says.

    Only what a run computes is definable: a security-level variance series of one of
    the walk-forward's methods, with what that method reads and stores. Its horizons are
    the ones it serves, ascending: any up to the longest derived horizon for EWMA and
    the GARCH families (derived on read, fafnir ADR 0044), and among HAR's stored ones,
    its month-end horizons included, for HAR. Its benchmark is a benchmark of the
    library's, of the same target and level, or none if it is one.
    """

    def bad(why: str) -> InputError:
        return InputError(f"{where}: {d.code}: {why}", series=d.code)

    if not CODE.fullmatch(d.code):
        raise bad("a series code is lower case, digits and _, 63 characters at most")
    if d.target == "return":
        raise bad(
            "a return series is norn.returns' code and the library's (us_ret_v1), not one "
            "norn series add defines"
        )
    if d.target != "variance":
        raise bad(
            "a realized definition is norn.realized's code and the library's, not a series "
            "norn series add defines (ADR 0008 decision 3)"
        )
    if d.level == "asset_class":
        planned("VM-A5", "An asset-class series (us_cma_v1)", 21)
    if d.level != "security":
        raise bad(
            "a run walks security-level series only: aggregate series join when it walks "
            "the aggregates (ADR 0008's amendment of 2026-12-10, point 3)"
        )
    template = METHODS.get(d.method)
    if template is None:
        raise bad(f"method {d.method!r} is not one the walk-forward computes: {sorted(METHODS)}")
    engine = (
        "unit",
        "cadence",
        "definition_ref",
        "reads",
        "min_history_sessions",
        "stored_horizons",
    )
    for key in engine:
        if getattr(d, key) != getattr(template, key):
            raise bad(f"{key} {getattr(d, key)!r} is not what method {d.method} computes")
    horizons = list(d.horizons)
    if not horizons or horizons != sorted(set(horizons)):
        raise bad("horizons are ascending and distinct, one at least")
    if d.method == "har_rv":
        if not set(d.horizons) <= set(template.horizons) or not set(
            template.stored_horizons
        ) <= set(d.horizons):
            raise bad(
                f"HAR serves horizons among {list(template.horizons)}, its stored month-end "
                f"ones {list(template.stored_horizons)} included"
            )
    elif horizons[-1] > WALK_FORWARD_V1.garch.max_derived_horizon:
        raise bad(f"horizons are derived up to {WALK_FORWARD_V1.garch.max_derived_horizon}")
    if d.benchmark is not None:
        bench = SERIES.get(d.benchmark)
        if (
            bench is None
            or bench.benchmark is not None
            or (bench.target, bench.level) != (d.target, d.level)
        ):
            raise bad(
                f"benchmark {d.benchmark!r} is not a benchmark of the library's of the same "
                "target and level"
            )


def series_registry(
    rows: list[dict[str, Any]], git_sha: str, stored: frozenset[str] | set[str] = frozenset()
) -> dict[str, Any]:
    """A registry file that names series and no model: syncing it adds or moves only the
    series it names (fafnir's ``forecast registry sync``). A benchmark may be one of
    ``stored``, a series fafnir already holds. Refused (exit 4) if fafnir's schema or
    its stated rules reject it."""
    doc = {
        "registry_version": 1,
        "generated_by": {"tool": "norn", "version": __version__, "git_sha": git_sha},
        "series": rows,
        "models": [],
    }
    validate_registry(doc)
    problems = registry_rule_errors(doc, stored)
    if problems:
        raise OutputInvariantError(
            "the registry file breaks rules fafnir's registry sync enforces: "
            + "; ".join(problems[:5]),
            errors=problems,
        )
    return doc


def add_series(
    code: str,
    *,
    method: str,
    horizons: tuple[int, ...],
    name: str,
    description: str,
    benchmark: str | None,
    out_dir: Path,
    git_sha: str,
    target: Target = "variance",
    level: Level = "security",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Define a research series (ADR 0008 decision 8): ``series.json``, its definition,
    and ``registry.json``, a series-only registry file at ``research``. No model
    version changes: the series joins one only through ``norn model new --add``."""
    if code in SERIES:
        raise InputError(f"{code} is a series the library defines: a code is never reused")
    template = METHODS.get(method)
    unit: Unit = "variance_per_session"
    definition = SeriesDefinition(
        code=code,
        name=name,
        description=description,
        target=target,
        level=level,
        method=method,
        unit=unit if template is None else template.unit,
        horizons=tuple(horizons),
        stored_horizons=() if template is None else template.stored_horizons,
        cadence="daily",
        definition_ref="" if template is None else template.definition_ref,
        definition_version="1",
        reads=() if template is None else template.reads,
        min_history_sessions=None if template is None else template.min_history_sessions,
        benchmark=benchmark,
    )
    check_series(definition, "norn series add")
    doc = series_registry([definition.row("research")], git_sha, set(SERIES))
    held = out_dir / SERIES_FILE
    if held.is_file():
        other = load_series_file(held)
        if other.code != code:
            raise InputError(f"{out_dir} holds the definition of {other.code}: give another --out")
    if not dry_run:
        body = {"series_file_version": SERIES_FILE_VERSION, **definition.definition()}
        write_text(held, _json(body))
        write_text(out_dir / "registry.json", _json(doc))
    return {
        "series": code,
        "series_status": "research",
        "definition": definition.definition(),
        "out_dir": str(out_dir),
        "files": [] if dry_run else [SERIES_FILE, "registry.json"],
        "dry_run": dry_run,
    }


def load_series_file(path: Path) -> SeriesDefinition:
    """A definition ``norn series add`` wrote (``path`` or ``path/series.json``), checked
    as it was when written (exit 3 otherwise)."""
    p = path / SERIES_FILE if path.is_dir() else path
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read the series file {p}: {exc}", path=str(p)) from exc
    if not isinstance(data, dict) or data.pop("series_file_version", None) != SERIES_FILE_VERSION:
        raise InputError(f"{p}: not a series file (series_file_version {SERIES_FILE_VERSION})")
    definition = definition_from_dict(data, str(p))
    if definition.code in SERIES:
        if definition != SERIES[definition.code]:
            raise InputError(f"{p}: {definition.code} is the library's, defined otherwise there")
    else:
        check_series(definition, str(p))
    return definition


# ---------------------------------------------------------------------------------------
# norn model new / norn model publish (A6-7)
# ---------------------------------------------------------------------------------------


def _parse_set(raw: str, current: Any, key: str) -> Any:
    """``raw`` as a value of ``current``'s type: a boolean, an integer, a number, a text
    (a date included), or a list of them, comma-separated."""
    try:
        if isinstance(current, bool):
            return {"true": True, "false": False}[raw.lower()]
        if isinstance(current, int):
            return int(raw)
        if isinstance(current, float):
            return float(raw)
        if isinstance(current, str):
            return raw
        if isinstance(current, list):
            if not current:
                raise UsageError(f"--set {key}: an empty list's element type is not known")
            parts = [x.strip() for x in raw.split(",")] if raw.strip() else []
            return [_parse_set(x, current[0], key) for x in parts]
        if current is None:
            return json.loads(raw)
    except (KeyError, ValueError) as exc:
        raise UsageError(f"--set {key}={raw}: not a {type(current).__name__}") from exc
    raise UsageError(f"--set {key}: not a setting a value can be given for")


def apply_sets(model: ModelVersion, sets: Sequence[str]) -> tuple[Any, dict[str, Any]]:
    """The configuration with ``SECTION.PARAM=VALUE`` (or a top-level ``PARAM=VALUE``)
    applied, read back by the configuration's own checks; and what was set."""
    if not isinstance(model.config, WalkForwardConfig):
        raise UsageError(
            f"norn model new makes versions of us_vol_v1; a version of {model.name} is a "
            "new built-in version for now (ADR 0008)",
            model=model.spec,
        )
    doc = config_to_dict(model.config)
    applied: dict[str, Any] = {}
    for item in sets:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise UsageError(f"--set {item!r}: expected PARAM=VALUE")
        *path, leaf = key.split(".")
        target: Any = doc
        for part in path:
            if not isinstance(target, dict) or not isinstance(target.get(part), dict):
                raise UsageError(f"--set {key}: {part!r} is not a section of the configuration")
            target = target[part]
        if leaf not in target or isinstance(target[leaf], dict):
            raise UsageError(f"--set {key}: not a setting of the configuration")
        target[leaf] = _parse_set(raw, target[leaf], key)
        applied[key] = target[leaf]
    try:
        config = config_from_dict(doc)
    except InputError as exc:
        raise UsageError(f"--set: {exc.message}", **exc.context) from exc
    return config, applied


def new_model(
    source: ModelVersion,
    *,
    version: str,
    out: Path,
    name: str | None = None,
    add: Sequence[str] = (),
    remove: Sequence[str] = (),
    sets: Sequence[str] = (),
) -> tuple[ModelVersion, dict[str, Any]]:
    """A new draft version from ``source`` (ADR 0008 decisions 5 and 8), not written.

    ``add`` names series files ``norn series add`` wrote, or library codes; ``remove``
    codes. Refused: the source's name and version (a version is never edited), an
    output file holding a published version or another version, a series named twice
    or not in the source, removing a benchmark a remaining series is scored against,
    an added series whose benchmark is not in the version or whose method another
    series computes (the walk-forward computes each method once), and a configuration
    identical to the source's (the same model document is the same version)."""
    new_name = name or source.name
    if (new_name, version) == (source.name, source.version):
        raise InputError(
            f"{source.spec} is the version this is made from: a model version is never "
            "edited; give a new --version"
        )
    if out.exists():
        held = load_model_file(out)
        if held.status != "draft":
            raise InputError(f"{out} holds a published model version: it is never rewritten")
        if (held.name, held.version) != (new_name, version):
            raise InputError(f"{out} holds {held.spec}, not {new_name}@{version}")
    codes = [s.code for s in source.series]
    for code in remove:
        if code not in codes:
            raise InputError(f"--remove {code}: not a series of {source.spec}")
    if len(set(remove)) != len(remove):
        raise UsageError("--remove names a series twice")
    kept = [s for s in source.series if s.code not in remove]
    definitions = {s.code: definition_of(source, s.code) for s in kept}
    for s in kept:
        bench = definitions[s.code].benchmark
        if bench in remove:
            raise InputError(
                f"--remove {bench}: {s.code} is scored against it (ADR 0003 decision 5); "
                f"remove {s.code} too, or keep its benchmark"
            )
    added: list[SeriesDefinition] = []
    for item in add:
        d = SERIES[item] if item in SERIES else load_series_file(Path(item))
        if d.code in definitions:
            raise InputError(f"--add {item}: {d.code} is already in the version")
        definitions[d.code] = d
        added.append(d)
    methods: dict[str, str] = {}
    for code, d in definitions.items():
        if d.method in methods:
            raise InputError(
                f"{code} and {methods[d.method]} are both method {d.method}: the walk-forward "
                "computes each method once in a version; --remove one"
            )
        methods[d.method] = code
        if d.benchmark is not None and d.benchmark not in definitions:
            raise InputError(f"{code} is scored against {d.benchmark}, which the version lacks")
    config, applied = apply_sets(source, sets)
    roles = [(s.code, s.role, s.definition_version) for s in kept]
    roles += [
        (d.code, "challenger" if d.benchmark else "benchmark", d.definition_version) for d in added
    ]
    refs = [SeriesRef(c, r, i, v) for i, (c, r, v) in enumerate(roles)]
    research = tuple(d for c, d in sorted(definitions.items()) if c not in SERIES)
    floor: dict[str, Status] = {}
    for ref in source.series:
        if ref.code in definitions:
            status = series_status(source, ref)
            if _rank(status) > _rank("candidate"):
                floor[ref.code] = status
    if _rank(realized_status(source)) > _rank("research"):
        floor[REALIZED_FLOOR] = realized_status(source)
    made = ModelVersion(
        name=new_name,
        version=version,
        model_family=source.model_family,
        status="draft",
        config=config,
        series=tuple(refs),
        research=research,
        predecessor=Predecessor(source.name, source.version, source.checked()),
        status_floor=tuple(sorted(floor.items())),
    )
    if made.computed_hash() == source.computed_hash():
        raise InputError(
            f"{made.spec}'s model document is {source.spec}'s with another name or version "
            "only: the same configuration and series are the same model version"
            if new_name == source.name
            else f"{made.spec} changes nothing of {source.spec} but its name"
        )
    return made, {
        "model": made.spec,
        "model_status": "draft",
        "config_hash": made.computed_hash(),
        "predecessor": made.predecessor.as_dict() if made.predecessor else None,
        "added": [d.code for d in added],
        "removed": list(remove),
        "set": applied,
        "series": [r.code for r in made.series],
        "research_series": [d.code for d in made.research],
        "out": str(out),
    }


def write_model(model: ModelVersion, out: Path, registry_out: Path, git_sha: str) -> dict[str, Any]:
    """Write a model file and its registry file; the registry file is built and checked
    first, so neither is written unless both can be."""
    doc = registry_document(model, git_sha)
    write_text(out, model_file_text(model))
    write_text(registry_out, _json(doc))
    return doc


def publish_model(
    path: Path,
    *,
    dry_run: bool,
    record: str | None = None,
    serves: Sequence[str] = (),
    report: str | None = None,
) -> dict[str, Any]:
    """Mark a draft model file ``published`` (ADR 0008 decision 5): the owner's decision.

    Only its status changes, and it carries its hash from then on; a published file is
    never rewritten. Refused: a version already published, and a version with research
    series. A published version runs nightly from the released norn, so every series it
    names is the library's, reviewed and released, first: the definition moves into
    ``norn.library`` and the version is made again from it.

    A CMA version is published on the owner's review: ``record``, where it is filed, and
    ``serves``, the challengers it makes the default (:func:`default_cma_series`). Any
    other version is refused one (exit 2): its challengers become active on evidence, the
    evaluation report ``report`` that ``serves`` rests on (:func:`check_evaluation`).

    A built-in version has no file and is refused (exit 2): a release publishes it (ADR
    0008's amendment of 2026-12-30)."""
    if str(path) in MODELS:
        raise UsageError(
            f"{path} is built in and has no model file: it is published in a norn release "
            "that sets its status, its hash and its evidence in norn.model (ADR 0008's "
            "amendment of 2026-12-30)"
        )
    model = load_model_file(path)
    if model.status == "published":
        raise InputError(f"{path} is published: a published model file is never rewritten")
    if model.research:
        names = ", ".join(d.code for d in model.research)
        raise InputError(
            f"{model.spec} names research series ({names}): move each definition into "
            "norn.library in a release, then make the version again (norn model new) "
            "naming the library's series"
        )
    if model.model_family != "cma" and (record is not None or bool(serves) != bool(report)):
        raise UsageError(
            f"{model.spec} is a {model.model_family} model: --owner-review is a CMA "
            "version's, and any other challenger becomes active by beating its benchmark "
            "(ADR 0003 decision 6): --evaluation, the report's id, with --serves CODE"
        )
    if model.model_family == "cma" and report is not None:
        raise UsageError(
            f"{model.spec} is a CMA model: no evaluation makes a CMA active (ADR 0003 "
            "decision 7); it takes --owner-review"
        )
    if model.model_family == "cma" and not (record or "").strip():
        raise UsageError(
            f"{model.spec} is a CMA model: it is published on the owner's review "
            "(--owner-review, where it is filed), which names the series each class serves "
            "by default (--serves CODE, repeated)"
        )
    if len(set(serves)) != len(serves):
        raise UsageError("--serves names a series twice")
    published = ModelVersion(
        name=model.name,
        version=model.version,
        model_family=model.model_family,
        status="published",
        config=model.config,
        series=model.series,
        published_hash=model.computed_hash(),
        predecessor=model.predecessor,
        status_floor=model.status_floor,
        review=None if record is None else OwnerReview(record.strip(), tuple(sorted(serves))),
        evaluation=None if report is None else Evaluation(report.strip(), tuple(sorted(serves))),
    )
    check_evaluation(published)
    served = default_cma_series(published) if model.model_family == "cma" else None
    if not dry_run:
        write_text(path, model_file_text(published))
    return {
        "model": published.spec,
        "model_status": "published",
        "config_hash": published.computed_hash(),
        **({} if served is None else {"default_series": served}),
        "out": str(path),
        "dry_run": dry_run,
    }


# ---------------------------------------------------------------------------------------
# norn series retire (A6-7)
# ---------------------------------------------------------------------------------------

#: What a purge is, for ``norn series retire --purge`` (ADR 0008 decision 10).
PURGE_REFUSAL = (
    "norn never purges (ADR 0008 decision 10): retirement keeps the row, its history and "
    "its lineage. Removing a model version's security-level files is fafnir's operator "
    "act, fafnir forecast purge --model M --version V: its --dry-run, then --yes, once the "
    "owner has confirmed the version is no longer retained"
)


def retire_series(
    code: str,
    *,
    registry_path: Path,
    status: str,
    production: ModelVersion,
    git_sha: str,
    replacement: ModelVersion | None = None,
) -> dict[str, Any]:
    """The series-only registry file that soft-retires ``code`` (ADR 0008 decision 9):
    its row from ``registry_path`` at ``deprecated`` or ``retired``; lineage kept.

    A series ``production`` names is refused unless ``replacement`` is a version made
    from ``production`` without it, and then only to ``deprecated``: it is retired once
    the replacement is production. A status moves only forward."""
    if status not in ("deprecated", "retired"):
        raise UsageError(f"--status {status!r}: deprecated or retired")
    target: Status = "deprecated" if status == "deprecated" else "retired"
    in_production = code in {s.code for s in production.series}
    if in_production:
        if replacement is None:
            raise InputError(
                f"{code} is in the production version {production.spec}: retiring it needs a "
                "version without it (norn model new --remove), given with --replacement-model"
            )
        if code in {s.code for s in replacement.series}:
            raise InputError(f"the replacement {replacement.spec} still names {code}")
        made_from = replacement.predecessor
        if made_from is None or (made_from.name, made_from.version, made_from.config_hash) != (
            production.name,
            production.version,
            production.checked(),
        ):
            raise InputError(
                f"the replacement {replacement.spec} was not made from the production "
                f"version {production.spec}"
            )
        if target != "deprecated":
            raise InputError(
                f"{code} is in the production version: it is deprecated until the "
                "replacement is production, and retired then"
            )
    try:
        doc = json.loads(registry_path.read_text(encoding="utf-8"))
        rows = list(doc["series"])
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise InputError(f"cannot read the registry file {registry_path}: {exc}") from exc
    found = [r for r in rows if isinstance(r, dict) and r.get("code") == code]
    if not found:
        raise InputError(f"{registry_path} has no row for {code}")
    row = dict(found[0])
    was = row.get("status")
    if was not in STATUSES:
        raise InputError(f"{registry_path}: {code}'s status {was!r} is not a status")
    if _rank(target) <= _rank(was):
        raise InputError(f"{code} is {was}: a status moves only forward, {' → '.join(STATUSES)}")
    row["status"] = target
    stored = set(SERIES) | {r.get("code") for r in rows if isinstance(r, dict)}
    out = series_registry([row], git_sha, {c for c in stored if isinstance(c, str)})
    return {
        "series": code,
        "series_status_was": was,
        "series_status": target,
        "in_production_version": in_production,
        "replacement_model": None if replacement is None else replacement.spec,
        "registry": out,
        "purge": "not norn's: " + PURGE_REFUSAL.split(": ", 1)[1],
    }
