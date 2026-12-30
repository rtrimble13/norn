"""The model configuration: every number that changes an output (ADR 0008).

A change to any of them is a new model version.

Built: the universe, aggregates, GARCH, EWMA, realized, HAR and walk-forward sections
(VM-A4); a model version, its configuration as a document and back
(:func:`config_to_dict`, :func:`config_from_dict`), and ``us_vol_v1@1`` (A6-6, norn#29);
the covariance and CMA sections and ``us_cma_v1``'s configuration as a document
(A5-4, A5-3); ``us_ret_v1``'s, which names the versions of the two models it reads
(A5-1, A6-6).
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from norn.errors import InputError

#: The GARCH fit window and the history a fit needs (methodology §6.9, Appendix A):
#: one number each, read by both the coverage universe and the volatility
#: configuration, so the security counted as covered for GARCH is the one the fit
#: accepts. A model file that sets them must set both sections alike (VM-A6).
FIT_WINDOW_MAX = 2520
HISTORY_MIN_GARCH = 504
#: `history_min_ewma_har` (§4.1): the valid one-session returns EWMA and HAR need, read
#: by the coverage universe and HAR's configuration alike, as the two above.
HISTORY_MIN_EWMA_HAR = 63

#: `sessions_per_year` (methodology §2.6, Appendix A, every scope): volatility is shown
#: as √(252 · variance per session); a return is annualized only over 252 sessions or more.
SESSIONS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# The coverage universe and its history requirements (ADR 0004 decisions 1-2 and
# 4; methodology §3.2, §4.1, Appendix A). Delivered by A4-3, norn#7.
# ---------------------------------------------------------------------------

#: Vendor categories (fafnir's ``vendor_category``) counted as common stock, whatever
#: domicile their prefix names; the type is read point in time from the attribute
#: snapshot and before it from ``vendor_category_current`` (ADR 0004 decision 4). The
#: list is fu's (fu ``EstuRule.common_stock_categories``), so the two repositories
#: agree on what a common stock is. An ADR is a depositary receipt, not common stock;
#: preferred stock, warrants, rights and units are out of scope (fafnir ADR 0012). To
#: be checked against the warehouse's vocabulary on the host, as fu's was.
COMMON_STOCK_CATEGORIES: tuple[str, ...] = (
    "Domestic Common Stock",
    "Domestic Common Stock Primary Class",
    "Domestic Common Stock Secondary Class",
    "Canadian Common Stock",
    "Canadian Common Stock Primary Class",
    "Canadian Common Stock Secondary Class",
    "Foreign Common Stock",
    "Foreign Common Stock Primary Class",
    "Foreign Common Stock Secondary Class",
)


@dataclass(frozen=True)
class UniverseConfig:
    """Who is covered on an origin, and how much history each output needs.

    Every number here changes which securities get a value, so it is part of each
    model's configuration and hash (ADR 0008). Names follow methodology Appendix A.
    """

    #: Vendor categories counted as common stock (see :data:`COMMON_STOCK_CATEGORIES`).
    #: An ETF is a security flagged ``is_etf``; a fund one flagged ``is_fund`` and not
    #: ``is_etf``. Anything else is out of scope and counted.
    common_stock_categories: tuple[str, ...] = COMMON_STOCK_CATEGORIES
    #: A one-session total return above this is a data error: never valid (§3.2).
    return_screen_upper: float = 5.0
    #: The session windows of the realized estimators (close-to-close 21, 63, 252;
    #: range 21, 63; semideviation 63, 252): a window of n returns needs n sessions
    #: since the first bar (ADR 0004 decision 2).
    realized_windows: tuple[int, ...] = (21, 63, 252)
    #: Trailing-return months (§5.1): each needs a bar on or before its anchor.
    trailing_return_months: tuple[int, ...] = (1, 3, 6, 12, 36, 60)
    #: Valid one-session returns an EWMA or HAR forecast needs (``history_min_ewma_har``).
    history_min_ewma_har: int = HISTORY_MIN_EWMA_HAR
    #: Valid one-session returns a GARCH-family fit needs in its window
    #: (``history_min_garch``).
    history_min_garch: int = HISTORY_MIN_GARCH
    #: Sessions since the first bar a security-return benchmark needs
    #: (``history_min_returns``; its 12 monthly returns are counted with the benchmarks
    #: at VM-A5).
    history_min_returns: int = 252
    #: The sessions, ending at the origin, over which valid returns are counted: the
    #: fit window (``fit_window_max``, §6.9). A security whose first bar precedes it is
    #: credited only with the valid returns inside it. It is the GARCH fit window,
    #: :data:`FIT_WINDOW_MAX`, which the volatility configuration reads too.
    history_window: int = FIT_WINDOW_MAX


#: The version-1 universe configuration.
UNIVERSE_V1 = UniverseConfig()


# ---------------------------------------------------------------------------
# The aggregates (ADR 0004 decisions 5-7; methodology §4.2-§4.4, Appendix A). The
# sectors gate is A4-1, norn#5; the market and size buckets are A4-9, norn#13.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AggregatesConfig:
    """What the aggregates are built over (methodology §4.2-§4.4; Appendix A).

    The defaults are version 1's (:data:`AGGREGATES_V1`); a model file that changes one
    is a new model version (an aggregate's breakpoints are invariant 7's example).
    """

    #: SIC sector aggregates. Gated on fafnir ADR 0028's point-in-time history being
    #: loaded and reviewed: ``panel_classification`` is read only when this is set,
    #: and the gate refuses the read otherwise (exit 3). ``norn.aggregates`` refuses to
    #: build them even when it is set, naming the gate (ADR 0004 decision 6). Today's
    #: classification is never used.
    sectors: bool = False
    #: `size_buckets`: count quantiles of members' market cap at each month-end, bucket
    #: 1 smallest, ties by ``security_id`` (§4.3).
    size_buckets: int = 5
    #: `aggregate_share_class_role` (§4.2, named at A4-9): a member is the class that
    #: carries the issuer's whole cap; a secondary class (no cap of its own) is not.
    member_share_class_role: str = "own"
    #: `aggregate_currency` (§4.2, named at A4-9): the trading currency of a member's bar.
    member_currency: str = "USD"
    #: `halt_carry_max_days` (§4.3, named at A4-9): a halted member is carried, its
    #: last price held, for at most this many calendar days after its last bar.
    #: fafnir's ``total_return`` is NULL across a gap of more than 400 days (§3.3), so a
    #: longer halt can never re-enter as a gap return; the member is dropped instead
    #: of being carried at a stale weight for ever. Read back as the aggregates'
    #: lookback: chunk invariance holds for any halt within it.
    halt_carry_max_days: int = 400

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.size_buckets < 1:
            problems.append("size_buckets must be at least 1")
        if not self.member_share_class_role:
            problems.append("member_share_class_role must be named")
        if not self.member_currency:
            problems.append("member_currency must be named")
        if self.halt_carry_max_days < 1:
            problems.append("halt_carry_max_days must be at least 1")
        if problems:
            raise ValueError("AggregatesConfig: " + "; ".join(problems))


#: The version-1 aggregates configuration: the market and five size buckets, no sectors.
AGGREGATES_V1 = AggregatesConfig()


# ---------------------------------------------------------------------------------------
# GARCH-t and GJR-skew-t (VM-A4: A4-6, norn#10; A4-7, norn#11)
#
# Every number the GARCH engine (norn.volatility.garch) uses, named by its key in
# methodology Appendix A. Nothing in the engine has a number of its own: a change here
# changes outputs, so it is a new model version (ADR 0008).
# ---------------------------------------------------------------------------------------

#: The backcast arch 9.0.0 computes and cannot be told to change (``GARCH.backcast``):
#: the first 75 residuals, weights 0.94^j normalized (methodology §6.3, Appendix A
#: ``backcast``). The configuration states them so they are hashed; they must equal
#: arch's, or norn's filter would not be the recursion arch's likelihood was maximized on.
ARCH_BACKCAST_TAU = 75
ARCH_BACKCAST_DECAY = 0.94


@dataclass(frozen=True)
class GarchConfig:
    """The GARCH engine's numbers (methodology §6.3–§6.7, §6.11; Appendix A).

    Every field is required: there are no defaults in the class, so a configuration
    states each number. ``GARCH_V1`` holds the version-1 values.
    """

    fit_window_max: int  # `fit_window_max`: the most recent sessions a fit sees (§6.9)
    history_min_garch: int  # `history_min_garch`: valid one-session returns a fit needs
    fit_scale: float  # `fit_scale`: the optimizer sees y = fit_scale·x (§6.3)
    fit_maxiter: int  # `fit_maxiter`: the optimizer's iteration limit (§6.3)
    fit_ftol: float  # `fit_ftol`: SLSQP's stopping tolerance on −LL₁₀₀ (§6.3, A4-18)
    fit_refine_ftol: float  # `fit_refine_ftol`: the refining fit's (§6.3, A4-18)
    fit_grad_step: float  # `fit_grad_step`: the gradient's finite-difference step (§6.3)
    constraint_tol: float  # `constraint_tol`: arch's constraints as held by SLSQP (§6.7)
    param_cov_type: Literal["robust", "classic"]  # arch's covariance (§6.7)
    backcast_tau: int  # `backcast`: residuals in arch's backcast (§6.3)
    backcast_decay: float  # `backcast`: their weights' decay (§6.3)
    kappa_tol: float  # `kappa_tol`: absolute quadrature tolerance for κ and ES (§6.5, §6.11)
    nu_min_accept: float  # `nu_min_accept`: ν̂ at or below is a boundary solution (§6.7)
    zeta_max_accept: float  # `zeta_max_accept`: |ζ̂| at or above is refused (§6.7)
    alpha_min_accept: float  # `alpha_min_accept`: max(α̂, α̂ + γ̂) below is no ARCH response
    omega_min: float  # `omega_min`: ω̂ at or below, in decimal units, is refused (§6.7)
    phi_cap: float  # `phi_cap`: the persistence cap above blend_start_h (§6.6)
    blend_start_h: int  # `blend_start_h`: the last session the fitted model is untouched
    blend_delta: float  # `blend_delta`: δ of the blend weight w_k = 1 − δ^(k − 63) (§6.6)
    var_levels: tuple[float, ...]  # `var_levels`: tail probabilities a (§6.11)
    var_horizons: tuple[int, ...]  # `var_horizons`: VaR and ES horizons in sessions (§6.11)
    max_derived_horizon: int  # the term structure's daily horizons, 1 … 252 (§2.1)

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not 0 < self.history_min_garch <= self.fit_window_max:
            problems.append("need 0 < history_min_garch <= fit_window_max")
        if not (math.isfinite(self.fit_scale) and self.fit_scale > 0):
            problems.append("fit_scale must be positive and finite")
        if self.fit_maxiter <= 0:
            problems.append("fit_maxiter must be positive")
        if not 0 < self.fit_ftol < 1e-4:
            problems.append("fit_ftol must be in (0, 1e-4)")
        if not 0 < self.fit_refine_ftol <= self.fit_ftol:
            problems.append("fit_refine_ftol must be in (0, fit_ftol]")
        if not 0 < self.fit_grad_step < 1e-3:
            problems.append("fit_grad_step must be in (0, 1e-3)")
        if not 0 < self.constraint_tol <= 1e-5:
            problems.append("constraint_tol must be in (0, 1e-5]")
        if self.param_cov_type not in ("robust", "classic"):
            problems.append("param_cov_type must be 'robust' or 'classic' (arch's names)")
        if (self.backcast_tau, self.backcast_decay) != (ARCH_BACKCAST_TAU, ARCH_BACKCAST_DECAY):
            problems.append(
                f"backcast must be arch's ({ARCH_BACKCAST_TAU}, {ARCH_BACKCAST_DECAY}): "
                "arch fits with it and cannot be told otherwise"
            )
        if not 0 < self.kappa_tol < 1e-6:
            problems.append("kappa_tol must be in (0, 1e-6)")
        if not self.nu_min_accept > 2:
            problems.append("nu_min_accept must exceed 2 (a finite variance)")
        if not 0 < self.zeta_max_accept < 1:
            problems.append("zeta_max_accept must be in (0, 1)")
        if not 0 < self.alpha_min_accept < 0.01:
            problems.append("alpha_min_accept must be in (0, 0.01)")
        if not self.omega_min >= 0:
            problems.append("omega_min must be non-negative")
        if not 0 < self.phi_cap < 1:
            problems.append("phi_cap must be in (0, 1)")
        if self.blend_start_h < 1:
            problems.append("blend_start_h must be at least 1")
        if not 0 < self.blend_delta < 1:
            problems.append("blend_delta must be in (0, 1)")
        if not self.var_levels or not all(0 < a < 0.5 for a in self.var_levels):
            problems.append("var_levels must be tail probabilities in (0, 0.5)")
        if not self.var_horizons or not all(h >= 1 for h in self.var_horizons):
            problems.append("var_horizons must be positive session counts")
        if self.max_derived_horizon < max(self.var_horizons, default=1):
            problems.append("max_derived_horizon must cover every VaR horizon")
        if problems:
            raise ValueError("GarchConfig: " + "; ".join(problems))


#: Version 1 (methodology Appendix A). ``us_vol_v1@1`` adopts these at VM-A6.
GARCH_V1 = GarchConfig(
    fit_window_max=FIT_WINDOW_MAX,
    history_min_garch=HISTORY_MIN_GARCH,
    fit_scale=100.0,
    fit_maxiter=1000,
    fit_ftol=1e-6,
    fit_refine_ftol=1e-9,  # A4-18 (methodology §6.3): SciPy's default is 1e-6
    fit_grad_step=1e-6,  # A4-18 (§6.3): SciPy's default, √eps ≈ 1.5e-8, differences noise
    constraint_tol=1e-6,  # A4-18 (§6.7): SLSQP holds arch's constraints to about 1e-7
    param_cov_type="robust",  # arch's default, the covariance §6.7 and §10 read
    backcast_tau=ARCH_BACKCAST_TAU,
    backcast_decay=ARCH_BACKCAST_DECAY,
    kappa_tol=1e-10,
    nu_min_accept=2.10,
    zeta_max_accept=0.99,
    alpha_min_accept=1e-4,  # A4-18 (methodology §6.7)
    omega_min=1e-12,
    phi_cap=0.995,
    blend_start_h=63,
    blend_delta=0.998,
    var_levels=(0.05, 0.01),
    var_horizons=(1, 10),
    max_derived_horizon=252,
)


# ---------------------------------------------------------------------------------------
# The EWMA state and the realized estimates (VM-A4: A4-4, norn#8; A4-5, norn#9)
#
# Every number norn.volatility.ewma and norn.realized use, named by its key in
# methodology Appendix A. The realized estimates are definition-versioned (scope `def`):
# a change here is a new ``definition_version`` (ADR 0008).
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EwmaConfig:
    """The EWMA recursion (methodology §5.3, §6.2; Appendix A, scopes ``def`` and ``vol``).

    One configuration for the realized EWMA estimate and the EWMA forecast's state:
    they are the same number (§5.3).
    """

    ewma_lambda: float  # `ewma_lambda`: the decay λ of σ²_{t+1} = λσ²_t + (1 − λ)x_t²
    ewma_seed_n: int  # `ewma_seed_n`: valid returns whose mean x² seeds the state

    def __post_init__(self) -> None:
        if not 0.0 < self.ewma_lambda < 1.0:
            raise ValueError("EwmaConfig: ewma_lambda must be in (0, 1)")
        if self.ewma_seed_n < 1:
            raise ValueError("EwmaConfig: ewma_seed_n must be at least 1")


#: Version 1 (methodology Appendix A): RiskMetrics' daily λ, seeded from 63 returns.
EWMA_V1 = EwmaConfig(ewma_lambda=0.94, ewma_seed_n=63)


@dataclass(frozen=True)
class RealizedConfig:
    """The realized estimates' numbers (methodology §3.2–§3.6, §5; Appendix A).

    Every field is required, as in :class:`GarchConfig`. Two numbers are not in
    Appendix A by name and are stated here from the text that fixes them:
    ``bar_match_tol`` is §3.6's 10⁻⁹, and ``range_degenerate_max_share`` is the limit
    ADR 0004 decision 3 puts "in the model configuration" without a value (see its
    comment). Both are added to Appendix A with this release.
    """

    realized_start: date  # `realized_start`: no estimate reads a session before it (§5)
    return_screen_upper: float  # `return_screen_upper`: R above it is a data error (§3.2)
    min_valid_fraction: float  # `min_valid_fraction`: a window's valid share (§4.1, §5)
    stale_run_max: int  # `stale_run_max`: zero returns in a row before a flag (§3.4)
    trailing_return_months: tuple[int, ...]  # `trailing_return_months` (§5.1)
    cc_vol_windows: tuple[int, ...]  # `cc_vol_windows` (§5.2)
    range_vol_windows: tuple[int, ...]  # `range_vol_windows` (§5.4)
    semidev_windows: tuple[int, ...]  # `semidev_windows` (§5.5)
    yz_alpha: float  # `yz_alpha`: Yang–Zhang's α in k = (α − 1)/(α + (n+1)/(n−1)) (§5.4)
    #: ADR 0004 decision 3: a range window in which ``ohlc_degenerate`` bars are more
    #: than this share of its sessions is refused (``no_range``); within it, a stock's
    #: one-trade bar is used as printed. 0.10 = 1 − ``min_valid_fraction``, the share
    #: §5.4's rule already allowed, and ``har_degenerate_switch``'s value, since the ADR
    #: applies "the same rule" to HAR's measure.
    range_degenerate_max_share: float
    bar_match_tol: float  # §3.6: |ln(C_s / close_adj_s)| above it is `bar_mismatch`
    ewma: EwmaConfig  # `ewma_lambda`, `ewma_seed_n`: the realized EWMA is the state (§5.3)

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not self.return_screen_upper > 0:
            problems.append("return_screen_upper must be positive")
        if not 0.0 < self.min_valid_fraction <= 1.0:
            problems.append("min_valid_fraction must be in (0, 1]")
        if self.stale_run_max < 1:
            problems.append("stale_run_max must be at least 1")
        for name in ("trailing_return_months", "cc_vol_windows", "semidev_windows"):
            values = getattr(self, name)
            if not values or not all(v >= 1 for v in values) or len(set(values)) != len(values):
                problems.append(f"{name} must be distinct positive integers")
        if (
            not self.range_vol_windows
            or not all(n >= 3 for n in self.range_vol_windows)
            or len(set(self.range_vol_windows)) != len(self.range_vol_windows)
        ):
            problems.append("range_vol_windows must be distinct and at least 3 (Yang–Zhang)")
        if not self.yz_alpha > 1.0:
            problems.append("yz_alpha must exceed 1")
        if not 0.0 <= self.range_degenerate_max_share < 1.0:
            problems.append("range_degenerate_max_share must be in [0, 1)")
        if not 0.0 < self.bar_match_tol < 1e-6:
            problems.append("bar_match_tol must be in (0, 1e-6)")
        if problems:
            raise ValueError("RealizedConfig: " + "; ".join(problems))

    @property
    def windows(self) -> tuple[int, ...]:
        """Every session window an estimate uses, ascending."""
        return tuple(sorted({*self.cc_vol_windows, *self.range_vol_windows, *self.semidev_windows}))


#: Version 1 (methodology Appendix A): ``definition_version`` 1 of the realized family.
REALIZED_V1 = RealizedConfig(
    realized_start=date(1999, 1, 4),
    return_screen_upper=5.0,
    min_valid_fraction=0.90,
    stale_run_max=10,
    trailing_return_months=(1, 3, 6, 12, 36, 60),
    cc_vol_windows=(21, 63, 252),
    range_vol_windows=(21, 63),
    semidev_windows=(63, 252),
    yz_alpha=1.34,
    range_degenerate_max_share=0.10,
    bar_match_tol=1e-9,
    ewma=EWMA_V1,
)


@dataclass(frozen=True)
class TargetConfig:
    """The realized targets' numbers (methodology §9.1; Appendix A, scope ``def``).

    Its own configuration, beside :class:`RealizedConfig`, so that adding the targets
    moves no estimate's configuration: a change here is a new ``definition_version``
    of the targets (ADR 0008).
    """

    #: `target_min_coverage`: a variance target whose covered sessions are below this
    #: share of h is refused (``gap_in_window``), counted (§9.1).
    target_min_coverage: float

    def __post_init__(self) -> None:
        if not 0.0 < self.target_min_coverage <= 1.0:
            raise ValueError("target_min_coverage must be in (0, 1]")


#: Version 1 (methodology Appendix A).
TARGETS_V1 = TargetConfig(target_min_coverage=0.90)


# ---------------------------------------------------------------------------------------
# HAR-RV (VM-A4: A4-8, norn#12)
#
# Every number norn.volatility.har uses, named by its key in methodology Appendix A.
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HarConfig:
    """HAR-RV's numbers (methodology §4.1, §6.8; Appendix A, scope ``vol``).

    Every field is required, as in :class:`GarchConfig`. Two are not in Appendix A
    under their own names and are stated from the text that fixes them, both added to
    Appendix A with this release: ``har_lags_missing_max`` is §6.8's "a row missing
    more than one monthly lag is unusable", and the regression's target, a mean of the
    realized measure over h sessions, needs ``min_valid_fraction`` of them (§4.1, §5:
    the rule every realized window over n sessions follows).
    """

    fit_window_max: int  # `fit_window_max`: the GARCH refits' rolling window (§6.9)
    history_min_ewma_har: int  # `history_min_ewma_har`: valid returns HAR needs (§4.1)
    har_lags: tuple[int, int, int]  # `har_lags`: daily, weekly, monthly components (§6.8)
    har_horizons_daily: tuple[int, ...]  # `har_horizons`: stored daily (§6.8; ADR 0005 1)
    har_horizons_month_end: tuple[int, ...]  # `har_horizons`: stored at month-end
    har_min_obs: int  # `har_min_obs`: usable rows a regression needs (§6.8)
    har_cond_max: float  # `har_cond_max`: the scaled design's X'X condition limit (§6.8)
    har_degenerate_switch: float  # `har_degenerate_switch`: the window's no-range share
    har_lags_missing_max: int  # §6.8: monthly lags a usable row may miss
    min_valid_fraction: float  # `min_valid_fraction`: a target's valid sessions (§4.1)

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not 0 < self.history_min_ewma_har <= self.fit_window_max:
            problems.append("need 0 < history_min_ewma_har <= fit_window_max")
        d, w, m = self.har_lags
        if not 1 == d < w < m:
            problems.append("har_lags must be (1, w, m) with 1 < w < m")
        horizons = (*self.har_horizons_daily, *self.har_horizons_month_end)
        if not horizons or not all(h >= 1 for h in horizons) or len(set(horizons)) != len(horizons):
            problems.append("har horizons must be distinct positive session counts")
        if self.har_min_obs < 5:
            problems.append("har_min_obs must exceed the four coefficients")
        if not (math.isfinite(self.har_cond_max) and self.har_cond_max > 1.0):
            problems.append("har_cond_max must be finite and above 1")
        if not 0.0 <= self.har_degenerate_switch < 1.0:
            problems.append("har_degenerate_switch must be in [0, 1)")
        if not 0 <= self.har_lags_missing_max < m:
            problems.append("har_lags_missing_max must be in [0, monthly lag)")
        if not 0.0 < self.min_valid_fraction <= 1.0:
            problems.append("min_valid_fraction must be in (0, 1]")
        if problems:
            raise ValueError("HarConfig: " + "; ".join(problems))

    @property
    def horizons(self) -> tuple[int, ...]:
        """Every horizon refitted at month-end: the daily ones, then the month-end ones."""
        return (*self.har_horizons_daily, *self.har_horizons_month_end)


#: Version 1 (methodology Appendix A). ``us_vol_v1@1`` adopts these at VM-A6.
HAR_V1 = HarConfig(
    fit_window_max=FIT_WINDOW_MAX,
    history_min_ewma_har=HISTORY_MIN_EWMA_HAR,
    har_lags=(1, 5, 22),
    har_horizons_daily=(1, 5, 21),
    har_horizons_month_end=(63, 126, 252),
    har_min_obs=40,
    har_cond_max=1e12,
    har_degenerate_switch=0.10,
    har_lags_missing_max=1,
    min_valid_fraction=0.90,
)


# ---------------------------------------------------------------------------------------
# The walk-forward driver and the fallback rule (VM-A4: A4-10, norn#14)
#
# ADR 0005 decisions 1-6; methodology §6.7, §6.9, Appendix A. The sections the driver
# runs, held together so that they cannot disagree on a shared number.
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LongRunConfig:
    """The long-run anchor V̄ and its peer shrinkage (methodology §6.10; A4-15, norn#55).

    Every field is required. ``history_min_lr`` is one number with the coverage
    universe's ``history_min_ewma_har`` (checked by :class:`WalkForwardConfig`).
    """

    #: `shrink_lr_min`: the floor of the shrinkage intensity s_i (§6.10).
    shrink_lr_min: float
    #: `kurtosis_clamp`: k̂_i is clamped to [kurtosis_min, kurtosis_max] (§6.10).
    kurtosis_min: float
    kurtosis_max: float
    #: `history_min_lr`: valid one-session returns a V^LR needs, for a security's own
    #: anchor and to count as a peer (set at A4-15; confirmed by the owner, 2026-12-09).
    history_min_lr: int
    #: `peer_min`: peers with a V^LR at the month-end, the security included, a size
    #: bucket needs; below it every member is `no_peer` (set at A4-15; confirmed by the
    #: owner, 2026-12-09).
    peer_min: int

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not 0.0 <= self.shrink_lr_min <= 1.0:
            problems.append("shrink_lr_min must be in [0, 1]")
        if not 1.0 < self.kurtosis_min <= self.kurtosis_max:
            problems.append("need 1 < kurtosis_min <= kurtosis_max")
        if self.history_min_lr < 2:
            problems.append("history_min_lr must be at least 2")
        if self.peer_min < 2:
            problems.append("peer_min must be at least 2: τ² needs a variance")
        if problems:
            raise ValueError("LongRunConfig: " + "; ".join(problems))


#: Version 1 (methodology Appendix A).
LONG_RUN_V1 = LongRunConfig(
    shrink_lr_min=0.20,
    kurtosis_min=3.0,
    kurtosis_max=30.0,
    history_min_lr=HISTORY_MIN_EWMA_HAR,
    peer_min=5,
)


# ---------------------------------------------------------------------------------------
# The security-return benchmarks (methodology §7; ADR 0003). Delivered by A5-1, norn#19.
# ``us_ret_v1``'s configuration (:class:`UsRetConfig`) holds this section beside the
# versions of ``us_vol_v1`` and ``us_cma_v1`` it reads.
# ---------------------------------------------------------------------------------------

#: The shortest horizon a return forecast is stored at (§7.4): below it the stated
#: forecast of expected excess log return is zero, determined by the risk-free rate.
RETURN_MIN_HORIZON = 21


@dataclass(frozen=True)
class ReturnsConfig:
    """The security-return benchmarks' numbers (methodology §7; Appendix A).

    Every field is required, as in :class:`GarchConfig`. ``peer_min`` was not in the
    text for §7; it is the volatility anchor's value (§6.10), confirmed by the owner on
    2026-12-13: a mean
    and a variance of fewer than five peers are noise.
    """

    #: `return_horizons` (§7): sessions, each at least :data:`RETURN_MIN_HORIZON`.
    return_horizons: tuple[int, ...]
    #: `js_window_months` (§7.2): the monthly excess log returns the own mean is over.
    js_window_months: int
    #: `beta_window_months` (§7.3): the months the OLS β is over.
    beta_window_months: int
    #: `history_min_returns`'s months (§4.1, §7.2, §7.3): valid months a mean or a β needs.
    history_min_months: int
    #: `js_intensity_min`, `js_intensity_max` (§7.2): the clamp on B_i.
    js_intensity_min: float
    js_intensity_max: float
    #: The peers a size bucket needs for the shrunk mean, and the securities a
    #: cross-section needs for the Vasicek prior (§7.2, §7.3; set at A5-1, confirmed by the
    #: owner, 2026-12-13).
    peer_min: int
    #: `erp_cma_horizon` (§7.3): the CMA horizon, in years, the ERP is read at.
    erp_cma_horizon_years: int
    #: fafnir's bill rule (§7.1): the DTB3 discount rate is quoted on a 360-day basis
    #: for a bill of 91 days.
    bill_days: int
    bill_basis_days: int
    #: `return_sd_source` (§7.5): the series whose served variance is the predictive one.
    return_sd_source: str

    def __post_init__(self) -> None:
        problems: list[str] = []
        h = self.return_horizons
        if not h or list(h) != sorted(set(h)):
            problems.append("return_horizons must be strictly increasing and not empty")
        elif h[0] < RETURN_MIN_HORIZON:
            problems.append(
                f"no return forecast is stored below {RETURN_MIN_HORIZON} sessions (§7.4)"
            )
        if self.history_min_months < 3:
            problems.append(
                "history_min_months must be at least 3: a regression's residual needs three"
            )
        if self.js_window_months < self.history_min_months:
            problems.append("js_window_months must hold history_min_months")
        if self.beta_window_months < self.history_min_months:
            problems.append("beta_window_months must hold history_min_months")
        if not 0.0 <= self.js_intensity_min <= self.js_intensity_max <= 1.0:
            problems.append("need 0 <= js_intensity_min <= js_intensity_max <= 1")
        if self.peer_min < 2:
            problems.append("peer_min must be at least 2: a cross-sectional variance needs two")
        if self.erp_cma_horizon_years < 1:
            problems.append("erp_cma_horizon_years must be at least 1")
        if self.bill_days < 1 or self.bill_basis_days < 1:
            problems.append("bill_days and bill_basis_days must be positive")
        if not self.return_sd_source:
            problems.append("return_sd_source must name a series")
        if problems:
            raise ValueError("ReturnsConfig: " + "; ".join(problems))


#: Version 1 (methodology Appendix A).
RETURNS_V1 = ReturnsConfig(
    return_horizons=(21, 63, 126, 252),
    js_window_months=60,
    beta_window_months=60,
    history_min_months=12,
    js_intensity_min=0.50,
    js_intensity_max=1.00,
    peer_min=5,
    erp_cma_horizon_years=3,
    bill_days=91,
    bill_basis_days=360,
    return_sd_source="sec_vol_garch_t",
)


# ---------------------------------------------------------------------------------------
# The asset classes and their proxies (ADR 0004 decisions 8-9; methodology §8.1). Delivered
# by A5-2, norn#20; ``us_cma_v1``'s configuration holds this section (A5-3).
# ---------------------------------------------------------------------------------------

#: How a class's return series is made (§8.1): the input market aggregate, a constant-
#: maturity bucket of the Treasury curve, DTB3, or one ETF.
AssetClassProxy = Literal["market_aggregate", "treasury_curve", "dtb3", "etf"]
_CLASS_CODE = re.compile(r"[a-z][a-z0-9_]{0,62}")


@dataclass(frozen=True)
class AssetClass:
    """One asset class and its proxy. A Treasury bucket names its key maturity; an ETF
    class names its proxy by ``security_id`` (ADR 0004 decision 8), with the ticker as
    a label for tables only."""

    code: str
    name: str
    proxy: AssetClassProxy
    maturity_years: int | None = None
    security_id: int | None = None
    ticker: str | None = None

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not _CLASS_CODE.fullmatch(self.code):
            problems.append(f"code {self.code!r} is not a code")
        if not self.name:
            problems.append("a class is named")
        if self.proxy not in get_args(AssetClassProxy):
            problems.append(f"proxy {self.proxy!r} is not one of {get_args(AssetClassProxy)}")
        treasury = self.proxy == "treasury_curve"
        etf = self.proxy == "etf"
        if treasury != (self.maturity_years is not None):
            problems.append("a Treasury bucket, and only it, names a key maturity")
        if treasury and self.maturity_years is not None and self.maturity_years < 2:
            problems.append("a key maturity is at least 2 years: its roll-down reads M − 1")
        if etf != (self.security_id is not None and self.ticker is not None):
            problems.append("an ETF class, and only it, names its security_id and ticker")
        if problems:
            raise ValueError(f"AssetClass {self.code}: " + "; ".join(problems))


@dataclass(frozen=True)
class AssetClassesConfig:
    """The classes of the CMAs and the covariance, with the rules for when each is
    present (ADR 0004 decisions 8-10; methodology §8.1, Appendix A)."""

    classes: tuple[AssetClass, ...]
    #: `class_warmup_sessions`: an ETF class is present from this many sessions after
    #: its proxy's first bar: the model's two years of warm-up (ADR 0004 decision 10),
    #: the GARCH history the class's volatility needs (`history_min_garch`, §8.5). Set
    #: at A5-2; confirmed by the owner, 2026-12-13.
    class_warmup_sessions: int
    #: `curve_max_age_days`: the Treasury curve as known at t is the latest observation
    #: date on or before t; one older than this many calendar days is no curve (§8.3).
    #: Set at A5-2; confirmed by the owner, 2026-12-13.
    curve_max_age_days: int

    def __post_init__(self) -> None:
        problems: list[str] = []
        codes = [c.code for c in self.classes]
        if len(set(codes)) != len(codes):
            problems.append("a class is named twice")
        for proxy in ("market_aggregate", "dtb3"):
            if sum(c.proxy == proxy for c in self.classes) != 1:
                problems.append(f"exactly one class is proxied by {proxy}")
        m = [c.maturity_years for c in self.classes if c.maturity_years is not None]
        if m != sorted(set(m)):
            problems.append("the Treasury buckets' maturities are distinct and in order")
        ids = [c.security_id for c in self.classes if c.security_id is not None]
        if len(set(ids)) != len(ids):
            problems.append("an ETF proxies one class")
        if self.class_warmup_sessions < 1:
            problems.append("class_warmup_sessions must be at least 1")
        if self.curve_max_age_days < 0:
            problems.append("curve_max_age_days must be non-negative")
        if problems:
            raise ValueError("AssetClassesConfig: " + "; ".join(problems))

    @property
    def treasury_key_maturities(self) -> tuple[int, ...]:
        """`treasury_key_maturities` (§8.3): the buckets' key maturities, in years."""
        return tuple(c.maturity_years for c in self.classes if c.maturity_years is not None)

    def etf_ids(self) -> tuple[int, ...]:
        """The ETF proxies' ``security_id``s, in class order."""
        return tuple(c.security_id for c in self.classes if c.security_id is not None)


#: Version 1 (ADR 0004 decision 8; methodology §8.1, Appendix A). The ETFs are §8.1's
#: candidates, their ``security_id``s and first bars confirmed through ``duk`` on
#: 2026-12-13 (first bars: EFA 2001-08-17, IYR 2000-06-19, LQD 2002-07-30, EEM
#: 2003-04-14, TIP 2003-12-05, DBC 2006-02-03, HYG 2007-04-11). US core bonds and
#: municipal bonds joined the draft on 2026-12-25, when the owner agreed the firm's class
#: list (AGG 2003-09-29, MUB 2007-09-10, confirmed the same day).
ASSET_CLASSES_V1 = AssetClassesConfig(
    classes=(
        AssetClass("us_equity", "US equity", "market_aggregate"),
        AssetClass("ust_short", "US Treasuries, short (2-year)", "treasury_curve", 2),
        AssetClass("ust_intermediate", "US Treasuries, intermediate (5-year)", "treasury_curve", 5),
        AssetClass("ust_long", "US Treasuries, long (20-year)", "treasury_curve", 20),
        AssetClass("cash", "Cash (3-month bills)", "dtb3"),
        AssetClass("intl_developed", "International developed equity", "etf", None, 15973, "EFA"),
        AssetClass("emerging", "Emerging-market equity", "etf", None, 16016, "EEM"),
        AssetClass("ig_credit", "US investment-grade credit", "etf", None, 16013, "LQD"),
        AssetClass("high_yield", "US high yield", "etf", None, 16052, "HYG"),
        AssetClass("tips", "US TIPS", "etf", None, 16068, "TIP"),
        AssetClass("reits", "US REITs", "etf", None, 16231, "IYR"),
        AssetClass("commodities", "Commodities", "etf", None, 16418, "DBC"),
        AssetClass("us_core_bonds", "US core bonds", "etf", None, 15941, "AGG"),
        AssetClass("municipal", "US municipal bonds", "etf", None, 15994, "MUB"),
    ),
    class_warmup_sessions=HISTORY_MIN_GARCH,
    curve_max_age_days=7,
)


@dataclass(frozen=True)
class CovarianceConfig:
    """The asset-class covariance (methodology §8.7, Appendix A): who is in it, the
    EWMA challenger's decay and the PSD tolerance. Part of ``us_cma_v1``'s hash."""

    #: `cov_min_months` (§8.7): a present class with fewer monthly returns, up to the
    #: origin, is excluded from the matrix and listed.
    cov_min_months: int
    #: `cov_ewma_lambda` (§8.7): the monthly decay of the EWMA challenger.
    cov_ewma_lambda: float
    #: `psd_tol` (§8.7): the matrix is refused when its smallest eigenvalue is below
    #: −psd_tol × its largest. float64 noise, never a repair.
    psd_tol: float

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.cov_min_months < 2:
            problems.append("cov_min_months must be at least 2")
        if not 0.0 < self.cov_ewma_lambda < 1.0:
            problems.append("cov_ewma_lambda must be in (0, 1)")
        if not 0.0 <= self.psd_tol < 1e-6:
            problems.append("psd_tol must be in [0, 1e-6): a tolerance for noise, not a repair")
        if problems:
            raise ValueError("CovarianceConfig: " + "; ".join(problems))


#: Version 1 (methodology §8.7, Appendix A): the brief's 60 months, RiskMetrics'
#: monthly 0.97 and float64 noise.
COVARIANCE_V1 = CovarianceConfig(cov_min_months=60, cov_ewma_lambda=0.97, psd_tol=1e-12)


# ---------------------------------------------------------------------------------------
# The capital market assumptions (methodology §8.2-§8.6). Delivered by A5-3, norn#21;
# ``us_cma_v1``'s configuration holds this section, with the asset classes and the
# covariance.
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CmaConfig:
    """The CMAs' numbers (methodology §8; Appendix A).

    Every field is required, as in :class:`GarchConfig`. Inflation, real growth and
    cash's long-run level and time constant are the owner's assumptions, confirmed on
    2026-12-14; after publication any change is a new model version (ADR 0008).
    """

    #: `cma_horizons` (§8): years Y; the horizon in sessions is 252·Y.
    cma_horizons: tuple[int, ...]
    #: `cma_inflation`, π (§8.2): an annual rate, an assumption stated in every table.
    cma_inflation: float
    #: `cma_real_growth`, g (§8.2): real growth of aggregate earnings, an annual rate.
    cma_real_growth: float
    #: `cma_min_cap_coverage` (§8.2): a block whose members with a value hold less of the
    #: members' cap than this is refused.
    cma_min_cap_coverage: float
    #: `ttm_max_age_months` (§8.2): the latest of the four quarters ends at most this many
    #: months before t.
    ttm_max_age_months: int
    #: `ey_window_months` (§8.2): the month-ends the ten-year average earnings are over.
    ey_window_months: int
    #: `ey_lr_min_months` (§8.2): the values of EY10 the long-run level EY* needs.
    ey_lr_min_months: int
    #: `ey_reversion_years`, T_rev (§8.2): EY10 reverts to EY* linearly in logs over it.
    ey_reversion_years: int
    #: `cma_cash_long_run`, r_LR (§8.4): an annual rate, used as ln(1 + r_LR) (§2.7).
    cma_cash_long_run: float
    #: `cma_cash_tau_years`, τ_c (§8.4): the time constant of cash's reversion, in years.
    cma_cash_tau_years: float
    #: `cma_band_probs` (§8.6): the outcome bands' probabilities, increasing in (0, 1).
    cma_band_probs: tuple[float, ...]
    #: `cma_assumption_band` (§8.6): π and g each move by ± this for the assumption band.
    cma_assumption_band: float
    #: `bill_rule` (§7.1, §8.4): the DTB3 discount rate is quoted on a 360-day basis for
    #: a bill of 91 days; one rule with :class:`ReturnsConfig`'s.
    bill_days: int
    bill_basis_days: int

    def __post_init__(self) -> None:
        problems: list[str] = []
        y = self.cma_horizons
        if not y or list(y) != sorted(set(y)) or y[0] < 1:
            problems.append("cma_horizons must be strictly increasing whole years, from 1")
        for name in ("cma_inflation", "cma_real_growth", "cma_cash_long_run"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > -1.0):
                problems.append(f"{name} must be a finite rate above -1")
        if not 0.0 < self.cma_min_cap_coverage <= 1.0:
            problems.append("cma_min_cap_coverage must be in (0, 1]")
        for name in (
            "ttm_max_age_months",
            "ey_window_months",
            "ey_lr_min_months",
            "ey_reversion_years",
        ):
            if getattr(self, name) < 1:
                problems.append(f"{name} must be at least 1")
        if not (math.isfinite(self.cma_cash_tau_years) and self.cma_cash_tau_years > 0.0):
            problems.append("cma_cash_tau_years must be positive")
        p = self.cma_band_probs
        if not p or list(p) != sorted(set(p)) or not p[0] > 0.0 or not p[-1] < 1.0:
            problems.append("cma_band_probs must be strictly increasing in (0, 1)")
        if not 0.0 <= self.cma_assumption_band < 1.0:
            problems.append("cma_assumption_band must be in [0, 1)")
        if self.bill_days < 1 or self.bill_basis_days < 1:
            problems.append("bill_days and bill_basis_days must be positive")
        if problems:
            raise ValueError("CmaConfig: " + "; ".join(problems))


#: Version 1 (methodology Appendix A). ``cma_inflation``, ``cma_real_growth``,
#: ``cma_cash_long_run`` and ``cma_cash_tau_years`` were confirmed by the owner on
#: 2026-12-14; they are assumptions, stated as such in every CMA table.
CMA_V1 = CmaConfig(
    cma_horizons=(3, 5, 10),
    cma_inflation=0.025,
    cma_real_growth=0.020,
    cma_min_cap_coverage=0.90,
    ttm_max_age_months=15,
    ey_window_months=120,
    ey_lr_min_months=60,
    ey_reversion_years=10,
    cma_cash_long_run=0.030,
    cma_cash_tau_years=2.0,
    cma_band_probs=(0.05, 0.25, 0.75, 0.95),
    cma_assumption_band=0.01,
    bill_days=91,
    bill_basis_days=360,
)


@dataclass(frozen=True)
class LongVolatilityConfig:
    """Long-horizon volatility (methodology §8.5; A5-5, norn#23).

    US equity's, the aggregates' and the ETF classes' V_t(h) is made from a served
    series' state, so the cap, the blend and V̄'s minimum are that model version's, in
    its hash; this section names it. A Treasury bucket's and cash's variance needs
    ``cov_min_months`` monthly returns, the covariance's minimum: one number.
    """

    #: `long_vol_source` (§8.5): the model version whose served state is read, fixed
    #: (as `return_sd_source` is), never "the promoted model".
    source_model: str
    #: `long_vol_source` (§8.5): the series of that model version, GJR-skew-t.
    source_series: str

    def __post_init__(self) -> None:
        name, at, version = self.source_model.partition("@")
        if not (name and at and version) or not self.source_series:
            raise ValueError("LongVolatilityConfig: source_model is NAME@VERSION and a series")


#: Version 1 (methodology §8.5, Appendix A): us_vol_v1@1's GJR-skew-t challenger.
LONG_VOLATILITY_V1 = LongVolatilityConfig(
    source_model="us_vol_v1@1", source_series="sec_vol_gjr_skewt"
)

#: The reference weights must sum to one within this: float64 noise in a sum of a
#: dozen stated decimals, not a tolerance on the weights.
RO_WEIGHT_SUM_TOL = 1e-9


@dataclass(frozen=True)
class ReverseOptimizationConfig:
    """The reverse-optimization cross-check (methodology §8.8; A5-5, norn#23):
    Π = δ_RO Σ̂_LW w_ref. fafnir has no asset-class market caps, so the weights are
    stated, one per class but cash, and named in every output."""

    #: `ro_delta` (§8.8): the risk aversion δ_RO.
    ro_delta: float
    #: `ro_reference_weights` (§8.8): (class code, weight), every class but cash once,
    #: each weight non-negative, summing to one.
    ro_reference_weights: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not (math.isfinite(self.ro_delta) and self.ro_delta > 0.0):
            problems.append("ro_delta must be positive and finite")
        codes = [c for c, _ in self.ro_reference_weights]
        weights = [w for _, w in self.ro_reference_weights]
        if not codes or len(set(codes)) != len(codes):
            problems.append("ro_reference_weights must name each class once")
        if not all(math.isfinite(w) and w >= 0.0 for w in weights):
            problems.append("ro_reference_weights must be non-negative and finite")
        elif abs(math.fsum(weights) - 1.0) > RO_WEIGHT_SUM_TOL:
            problems.append(f"ro_reference_weights sum to {math.fsum(weights)!r}, not one")
        if problems:
            raise ValueError("ReverseOptimizationConfig: " + "; ".join(problems))

    def weight(self, code: str) -> float | None:
        """The stated weight of ``code``, or None when the weights do not name it."""
        return dict(self.ro_reference_weights).get(code)


#: Version 1 (methodology §8.8, Appendix A): He and Litterman's δ and the stated
#: weights, confirmed by the owner on 2026-12-15. US core bonds and municipal bonds
#: weigh nothing: the Treasuries and credit already in the weights are what core bonds
#: hold, and municipal bonds stand in for them, so the confirmed weights stand.
REVERSE_OPTIMIZATION_V1 = ReverseOptimizationConfig(
    ro_delta=2.5,
    ro_reference_weights=(
        ("us_equity", 0.40),
        ("ust_short", 0.05),
        ("ust_intermediate", 0.10),
        ("ust_long", 0.05),
        ("intl_developed", 0.15),
        ("emerging", 0.05),
        ("ig_credit", 0.10),
        ("high_yield", 0.03),
        ("tips", 0.03),
        ("reits", 0.02),
        ("commodities", 0.02),
        ("us_core_bonds", 0.0),
        ("municipal", 0.0),
    ),
)


@dataclass(frozen=True)
class PayoutGrowthCma:
    """A foreign equity class's CMA (methodology §8.11): its fund's payout yield, a
    stated real growth per share and `cma_inflation`."""

    class_code: str
    #: `cma_payout_real_growth` (§8.11): real growth of payouts **per share**, an annual
    #: rate: net issuance is in it, unlike `cma_real_growth`, which is aggregate growth.
    real_growth: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.real_growth) and self.real_growth > -1.0):
            raise ValueError(f"PayoutGrowthCma {self.class_code}: real_growth must exceed -1")


def _key_maturity(name: str, years: int) -> None:
    if years < 2:
        raise ValueError(f"{name}: maturity_years is at least 2: the roll-down reads M − 1")


@dataclass(frozen=True)
class RealYieldCma:
    """TIPS' CMA (methodology §8.11): a real par yield and its roll-down, plus
    `cma_inflation`."""

    class_code: str
    maturity_years: int
    #: `real_yield_series` (§8.11): (FRED code, tenor in months) of the real
    #: constant-maturity yields the curve is made from, increasing in tenor.
    series: tuple[tuple[str, int], ...]
    #: `real_yield_max_age_days` (§8.11): a real curve observed longer before t is none.
    max_age_days: int

    def __post_init__(self) -> None:
        _key_maturity("RealYieldCma", self.maturity_years)
        months = [m for _, m in self.series]
        if len(months) < 2 or months != sorted(set(months)):
            raise ValueError("RealYieldCma: series names at least two tenors, increasing")
        lo, hi = 12 * (self.maturity_years - 1), 12 * self.maturity_years
        if months[0] > lo or months[-1] < hi:
            raise ValueError("RealYieldCma: the tenors must span M − 1 to M")
        if len({c for c, _ in self.series}) != len(self.series):
            raise ValueError("RealYieldCma: a series is named twice")
        if self.max_age_days < 0:
            raise ValueError("RealYieldCma: max_age_days must be non-negative")


@dataclass(frozen=True)
class CreditSpreadCma:
    """US core bonds' CMA (methodology §8.11): the Treasury par yield plus a stated share
    of the high-quality corporate spread, and the roll-down."""

    class_code: str
    maturity_years: int
    #: `corporate_yield_series` (§8.11): the FRED code of a monthly average corporate
    #: yield at ``maturity_years``.
    corporate_series: str
    #: `core_spread_share` (§8.11): the share of the corporate spread the class earns.
    spread_share: float
    #: `corporate_yield_max_age_days` (§8.11): the month's end is at most this many
    #: calendar days before t.
    max_age_days: int

    def __post_init__(self) -> None:
        _key_maturity("CreditSpreadCma", self.maturity_years)
        if not self.corporate_series:
            raise ValueError("CreditSpreadCma: a corporate yield series is named")
        if not 0.0 <= self.spread_share <= 1.0:
            raise ValueError("CreditSpreadCma: spread_share must be in [0, 1]")
        if self.max_age_days < 0:
            raise ValueError("CreditSpreadCma: max_age_days must be non-negative")


@dataclass(frozen=True)
class YieldRatioCma:
    """Municipal bonds' CMA (methodology §8.11): a stated ratio of the Treasury par
    curve, before any tax."""

    class_code: str
    maturity_years: int
    #: `municipal_yield_ratio` (§8.11): the class's yield over the Treasury's.
    yield_ratio: float

    def __post_init__(self) -> None:
        _key_maturity("YieldRatioCma", self.maturity_years)
        if not (math.isfinite(self.yield_ratio) and self.yield_ratio > 0.0):
            raise ValueError("YieldRatioCma: yield_ratio must be positive and finite")


@dataclass(frozen=True)
class CashExcessCma:
    """Commodities' CMA (methodology §8.11): cash's arithmetic return times one plus a
    stated expected excess, a simple annual rate."""

    class_code: str
    #: `commodity_excess_return` (§8.11).
    excess_return: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.excess_return) and self.excess_return > -1.0):
            raise ValueError("CashExcessCma: excess_return must be a finite rate above -1")


@dataclass(frozen=True)
class FundCmaConfig:
    """The CMAs of the classes held through an ETF (methodology §8.11). A class no
    section names has no CMA: its trailing history and implied return only."""

    payout_growth: tuple[PayoutGrowthCma, ...]
    #: `payout_window_months` (§8.11): the months the payout yield averages over, whole
    #: years: a fund's payouts are few and uneven.
    payout_window_months: int
    real_yield: RealYieldCma | None
    credit_spread: CreditSpreadCma | None
    yield_ratio: YieldRatioCma | None
    cash_excess: CashExcessCma | None

    def __post_init__(self) -> None:
        codes = self.class_codes()
        if len(set(codes)) != len(codes):
            raise ValueError("FundCmaConfig: a class takes one CMA method")
        if self.payout_window_months < 12 or self.payout_window_months % 12:
            raise ValueError("FundCmaConfig: payout_window_months must be whole years")

    def class_codes(self) -> tuple[str, ...]:
        """Every class a section names."""
        single = (self.real_yield, self.credit_spread, self.yield_ratio, self.cash_excess)
        return (
            *(p.class_code for p in self.payout_growth),
            *(s.class_code for s in single if s is not None),
        )

    def yield_codes(self) -> tuple[str, ...]:
        """The FRED codes the sections read, in order."""
        real = () if self.real_yield is None else tuple(c for c, _ in self.real_yield.series)
        corporate = () if self.credit_spread is None else (self.credit_spread.corporate_series,)
        return (*real, *corporate)


#: Version 1 (methodology §8.11, Appendix A). The owner agreed the classes on 2026-12-25,
#: and confirmed the four stated numbers the same day: real growth per share, the core
#: spread share, the municipal ratio and the commodity excess.
FUND_CMA_V1 = FundCmaConfig(
    payout_growth=(
        PayoutGrowthCma("intl_developed", 0.015),
        PayoutGrowthCma("emerging", 0.020),
    ),
    payout_window_months=36,
    real_yield=RealYieldCma("tips", 7, (("DFII5", 60), ("DFII7", 84)), 14),
    credit_spread=CreditSpreadCma("us_core_bonds", 7, "HQMCB7YR", 0.50, 120),
    yield_ratio=YieldRatioCma("municipal", 7, 0.75),
    cash_excess=CashExcessCma("commodities", 0.0),
)


@dataclass(frozen=True)
class UsCmaConfig:
    """``us_cma_v1``'s whole configuration: the CMAs, the ETF classes' among them,
    the asset classes, the covariance, long-horizon volatility and the
    reverse-optimization cross-check (ADR 0008 decision 4). Every number that changes one
    of its outputs is here, so in its model document and its hash (:func:`cma_config_to_dict`)."""

    #: `forecast_origin_start` (§6.9): one date with ``us_vol_v1``'s; the first origin
    #: is the first month-end session on or after it.
    forecast_origin_start: date
    #: `cma_history_start` (§8.10; A5-3, norn#21): the first month whose return every figure is
    #: made from. Every run reads from it, whatever its first origin, so an expanding
    #: window (V̄, the sample variances, EY*) begins in the same month at every origin.
    #: The first day of a month, at least two months after the source model's
    #: ``realized_start`` (a complete month before the first).
    history_start: date
    cma: CmaConfig
    fund_cma: FundCmaConfig
    asset_classes: AssetClassesConfig
    covariance: CovarianceConfig
    long_volatility: LongVolatilityConfig
    reverse_optimization: ReverseOptimizationConfig

    def __post_init__(self) -> None:
        if self.history_start.day != 1 or self.history_start >= self.forecast_origin_start:
            raise ValueError(
                "UsCmaConfig: history_start is the first day of a month before "
                "forecast_origin_start"
            )
        risky = [c.code for c in self.asset_classes.classes if c.proxy != "dtb3"]
        stated = [c for c, _ in self.reverse_optimization.ro_reference_weights]
        if sorted(stated) != sorted(risky):
            raise ValueError(
                "UsCmaConfig: ro_reference_weights must name every class but cash, once: "
                f"missing {sorted(set(risky) - set(stated))}, "
                f"unknown {sorted(set(stated) - set(risky))}"
            )
        funds = {c.code for c in self.asset_classes.classes if c.proxy == "etf"}
        stray = sorted(set(self.fund_cma.class_codes()) - funds)
        if stray:
            raise ValueError(f"UsCmaConfig: fund_cma names {stray}, not ETF classes")


#: Version 1 (methodology Appendix A).
US_CMA_CONFIG_V1 = UsCmaConfig(
    forecast_origin_start=date(2001, 1, 2),
    history_start=date(1999, 3, 1),
    cma=CMA_V1,
    fund_cma=FUND_CMA_V1,
    asset_classes=ASSET_CLASSES_V1,
    covariance=COVARIANCE_V1,
    long_volatility=LONG_VOLATILITY_V1,
    reverse_optimization=REVERSE_OPTIMIZATION_V1,
)


@dataclass(frozen=True)
class UsRetConfig:
    """``us_ret_v1``'s whole configuration: the benchmarks' numbers and the two model
    versions they read (ADR 0008 decision 4; methodology §7.3, §7.6).

    The variance model gives the predictive variance, and with it the settings the
    benchmarks share with it, each stated once, there: the coverage universe, the return
    screen, the aggregates (the market a β is on, the size buckets a mean is shrunk in)
    and the cap and blend above 63 sessions. The CMA model gives the equity premium.
    Both are named by version, so another version of either is another version of this.
    """

    #: `forecast_origin_start` (§6.9): one date with ``us_vol_v1``'s; the first origin
    #: is the first month-end session on or after it.
    forecast_origin_start: date
    #: `ret_history_start` (§7.6): the first month whose return a window of §7.2 or §7.3
    #: may hold, one date with ``us_cma_v1``'s `cma_history_start`. Before it the
    #: windows are shorter than `js_window_months`, whatever a run's first origin.
    history_start: date
    #: The model version whose ``return_sd_source`` series serves V_i(h) (§7.5).
    variance_model: str
    #: The model version whose ex-valuation equity and cash figures give the ERP (§7.3).
    cma_model: str
    returns: ReturnsConfig

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.history_start.day != 1 or self.history_start >= self.forecast_origin_start:
            problems.append(
                "history_start is the first day of a month before forecast_origin_start"
            )
        for name in ("variance_model", "cma_model"):
            model, at, version = getattr(self, name).partition("@")
            if not (at and model and version):
                problems.append(f"{name} is NAME@VERSION")
        if problems:
            raise ValueError("UsRetConfig: " + "; ".join(problems))


#: Version 1 (methodology Appendix A).
US_RET_CONFIG_V1 = UsRetConfig(
    forecast_origin_start=US_CMA_CONFIG_V1.forecast_origin_start,
    history_start=US_CMA_CONFIG_V1.history_start,
    variance_model="us_vol_v1@1",
    cma_model="us_cma_v1@1",
    returns=RETURNS_V1,
)


@dataclass(frozen=True)
class WalkForwardConfig:
    """The walk-forward schedule and the fallback rule, with the sections they drive.

    Every field is required, as in :class:`GarchConfig`. The sections must agree where
    they share a number (the fit window, the history minimums, the return screen):
    one number each, stated once (methodology Appendix A).
    """

    #: `forecast_origin_start` (§6.9): no forecast origin before it; earlier refits
    #: only supply state.
    forecast_origin_start: date
    #: `fallback_max_age_months` (ADR 0005 decision 6, §6.7): an unaccepted refit carries
    #: the last accepted parameters forward only if they are at most this many calendar
    #: months old, counted from the month of their ``training_end`` to the month of the
    #: refit (made exact at A4-10).
    fallback_max_age_months: int
    garch: GarchConfig
    har: HarConfig
    realized: RealizedConfig  # the return classification and the EWMA state (§3.2, §5.3)
    universe: UniverseConfig  # who is covered on an origin (§4.1)
    long_run: LongRunConfig  # V̄ and its shrinkage (§6.10)
    aggregates: AggregatesConfig  # the size buckets V̄'s peers come from (§4.3, §6.10)

    def __post_init__(self) -> None:
        problems: list[str] = []
        if self.fallback_max_age_months < 0:
            problems.append("fallback_max_age_months must be non-negative")
        if not self.garch.fit_window_max == self.har.fit_window_max == self.universe.history_window:
            problems.append("fit_window_max must be one number in garch, har and universe")
        if self.garch.history_min_garch != self.universe.history_min_garch:
            problems.append("history_min_garch must be one number in garch and universe")
        if self.har.history_min_ewma_har != self.universe.history_min_ewma_har:
            problems.append("history_min_ewma_har must be one number in har and universe")
        if self.realized.return_screen_upper != self.universe.return_screen_upper:
            problems.append("return_screen_upper must be one number in realized and universe")
        if self.forecast_origin_start < self.realized.realized_start:
            problems.append("forecast_origin_start must not precede realized_start")
        if self.long_run.history_min_lr != self.universe.history_min_ewma_har:
            problems.append("history_min_lr must be one number with history_min_ewma_har")
        if problems:
            raise ValueError("WalkForwardConfig: " + "; ".join(problems))

    @property
    def ewma(self) -> EwmaConfig:
        """The EWMA recursion: the realized estimate's and the benchmark's (§5.3, §6.2)."""
        return self.realized.ewma


#: Version 1 (methodology Appendix A). ``us_vol_v1@1`` adopts these at VM-A6.
WALK_FORWARD_V1 = WalkForwardConfig(
    forecast_origin_start=date(2001, 1, 2),
    fallback_max_age_months=3,
    garch=GARCH_V1,
    har=HAR_V1,
    realized=REALIZED_V1,
    universe=UNIVERSE_V1,
    long_run=LONG_RUN_V1,
    aggregates=AGGREGATES_V1,
)


# ---------------------------------------------------------------------------
# Model versions (ADR 0008 decisions 1, 4 and 5). Delivered by A6-6, norn#29.
# ---------------------------------------------------------------------------

#: How a configuration section's number is spelled in a model document.
_Plain = int | float | str | bool | list[Any] | dict[str, Any] | None


def _to_plain(value: Any) -> _Plain:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, tuple):
        return [_to_plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value  # None: a field that does not apply (an asset class's proxy id)
    raise TypeError(f"{type(value).__name__} has no place in a model document")


def config_to_dict(config: WalkForwardConfig) -> dict[str, Any]:
    """The configuration as the model document holds it (ADR 0008 decision 4).

    Every field of every section, by its name: the engine runs from exactly this object,
    so every number that changes an output is in the document and in its hash. Dates
    are ``YYYY-MM-DD``; tuples are lists. :func:`config_from_dict` is its inverse.
    """
    plain = _to_plain(config)
    assert isinstance(plain, dict)
    return plain


def _bad(path: str, why: str) -> InputError:
    return InputError(f"model configuration: {path} {why}", field=path)


def cma_config_to_dict(config: UsCmaConfig) -> dict[str, Any]:
    """``us_cma_v1``'s configuration as its model document holds it (ADR 0008 decision
    4): every field of every section, by its name, as :func:`config_to_dict` writes
    ``us_vol_v1``'s. Changing any number changes the document, so the hash."""
    plain = _to_plain(config)
    assert isinstance(plain, dict)
    return plain


def _from_plain(tp: Any, value: Any, path: str) -> Any:
    origin = get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, Mapping):
            raise _bad(path, "must be an object")
        hints = get_type_hints(tp)
        names = [f.name for f in dataclasses.fields(tp)]
        extra = sorted(set(value) - set(names))
        missing = sorted(set(names) - set(value))
        if extra or missing:
            raise _bad(path, f"has unknown keys {extra} or lacks {missing}")
        kwargs = {n: _from_plain(hints[n], value[n], f"{path}.{n}") for n in names}
        try:
            return tp(**kwargs)  # type: ignore[operator]  # a dataclass type
        except ValueError as exc:
            raise _bad(path, f"is inconsistent: {exc}") from exc
    if origin in (Union, UnionType):
        given = [a for a in get_args(tp) if a is not type(None)]
        if len(given) != 1 or len(get_args(tp)) != 2:
            raise TypeError(f"{path}: {tp} has no reader")  # only X | None is read
        return None if value is None else _from_plain(given[0], value, path)
    if origin is Literal:
        if value not in get_args(tp):
            raise _bad(path, f"must be one of {list(get_args(tp))}")
        return value
    if origin is tuple:
        args = get_args(tp)
        if not isinstance(value, list):
            raise _bad(path, "must be a list")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_from_plain(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise _bad(path, f"must hold exactly {len(args)} values")
        return tuple(
            _from_plain(a, v, f"{path}[{i}]")
            for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if tp is date:
        if not isinstance(value, str) or len(value) != 10:
            raise _bad(path, "must be a YYYY-MM-DD date")
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise _bad(path, "must be a YYYY-MM-DD date") from exc
    if tp is bool:
        if not isinstance(value, bool):
            raise _bad(path, "must be true or false")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _bad(path, "must be an integer")
        return value
    if tp is float:
        # The canonical form writes an integral float as an integer (5.0 as 5).
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _bad(path, "must be a number")
        if not math.isfinite(value):
            raise _bad(path, "must be finite")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise _bad(path, "must be a string")
        return value
    raise TypeError(f"{path}: {tp} has no reader")  # a defect in this module, not input


def config_from_dict(data: Any) -> WalkForwardConfig:
    """The configuration a model document or a model file holds, or refused (exit 3).

    Strict: every key present, no other, every value of its field's type, and the
    sections' own checks applied. A configuration that reads back differently from how
    it was written would be a different model under the same hash.
    """
    config = _from_plain(WalkForwardConfig, data, "config")
    assert isinstance(config, WalkForwardConfig)
    return config


def cma_config_from_dict(data: Any) -> UsCmaConfig:
    """``us_cma_v1``'s configuration as a model document or a model file holds it, or
    refused (exit 3), as strictly as :func:`config_from_dict` reads ``us_vol_v1``'s."""
    config = _from_plain(UsCmaConfig, data, "config")
    assert isinstance(config, UsCmaConfig)
    return config


def ret_config_to_dict(config: UsRetConfig) -> dict[str, Any]:
    """``us_ret_v1``'s configuration as its model document holds it, as
    :func:`config_to_dict` writes ``us_vol_v1``'s."""
    plain = _to_plain(config)
    assert isinstance(plain, dict)
    return plain


def ret_config_from_dict(data: Any) -> UsRetConfig:
    """``us_ret_v1``'s configuration as a model document or a model file holds it, or
    refused (exit 3), as strictly as :func:`config_from_dict` reads ``us_vol_v1``'s."""
    config = _from_plain(UsRetConfig, data, "config")
    assert isinstance(config, UsRetConfig)
    return config


ModelFamily = Literal["volatility", "return", "cma"]
ModelStatus = Literal["draft", "published"]
Role = Literal["benchmark", "challenger"]
Target = Literal["variance", "return", "realized", "cma", "covariance"]
Level = Literal["security", "aggregate", "asset_class"]
Unit = Literal["log_return", "variance_per_session", "annual_rate", "monthly_covariance"]
Status = Literal["research", "candidate", "active", "deprecated", "retired"]
#: A series' statuses in the only order fafnir's registry sync lets them move.
STATUSES: tuple[Status, ...] = ("research", "candidate", "active", "deprecated", "retired")

#: A model version's name, ``NAME@VERSION`` (ADR 0008 decision 1).
_NAME = re.compile(r"[a-z][a-z0-9_]{0,62}")
_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,31}")
#: An evaluation report's ``report_id`` (:mod:`norn.report`).
_REPORT_ID = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class SeriesDefinition:
    """One series as fafnir's registry holds it (its ``series`` row), status aside."""

    code: str
    name: str
    description: str
    target: Target
    level: Level
    method: str
    unit: Unit
    horizons: tuple[int, ...]
    stored_horizons: tuple[int, ...]
    cadence: Literal["daily", "month_end"]
    definition_ref: str
    definition_version: str
    reads: tuple[str, ...]
    min_history_sessions: int | None
    benchmark: str | None

    def definition(self) -> dict[str, Any]:
        """The registry row without its status: what the series is."""
        return {
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "target": self.target,
            "level": self.level,
            "method": self.method,
            "unit": self.unit,
            "horizons": list(self.horizons),
            "stored_horizons": list(self.stored_horizons),
            "cadence": self.cadence,
            "definition_ref": self.definition_ref,
            "definition_version": self.definition_version,
            "inputs": {"reads": list(self.reads)},
            "min_history_sessions": self.min_history_sessions,
            "benchmark": self.benchmark,
            "fu_model_ref": None,
            "first_origin": None,
        }

    def row(self, status: Status) -> dict[str, Any]:
        """The registry row at ``status``."""
        return {**self.definition(), "status": status}


_DEFINITION_KEYS = frozenset(
    (
        "code", "name", "description", "target", "level", "method", "unit", "horizons",
        "stored_horizons", "cadence", "definition_ref", "definition_version", "inputs",
        "min_history_sessions", "benchmark", "fu_model_ref", "first_origin",
    )
)  # fmt: skip


def definition_from_dict(data: Any, where: str) -> SeriesDefinition:
    """A series definition as :meth:`SeriesDefinition.definition` writes it, read
    strictly: every key, no other, each of its type (exit 3 otherwise)."""

    def bad(why: str) -> InputError:
        return InputError(f"{where}: {why}", path=where)

    if not isinstance(data, dict) or set(data) != _DEFINITION_KEYS:
        got = sorted(data) if isinstance(data, dict) else type(data).__name__
        raise bad(f"a series definition has the keys {sorted(_DEFINITION_KEYS)}, not {got}")
    texts = ("code", "name", "description", "method", "definition_ref", "definition_version")
    for key in texts:
        if not isinstance(data[key], str) or not data[key]:
            raise bad(f"{key} must be a non-empty string")
    choices: dict[str, tuple[str, ...]] = {
        "target": get_args(Target),
        "level": get_args(Level),
        "unit": get_args(Unit),
        "cadence": ("daily", "month_end"),
    }
    for key, allowed in choices.items():
        if data[key] not in allowed:
            raise bad(f"{key} {data[key]!r} is not one of {list(allowed)}")
    ints = ("horizons", "stored_horizons")
    for key in ints:
        v = data[key]
        if not isinstance(v, list) or not all(type(h) is int and h > 0 for h in v):
            raise bad(f"{key} must be a list of positive integers")
    reads = data["inputs"]
    if (
        not isinstance(reads, dict)
        or set(reads) != {"reads"}
        or not isinstance(reads["reads"], list)
        or not all(isinstance(r, str) for r in reads["reads"])
    ):
        raise bad('inputs must be {"reads": [names]}')
    history = data["min_history_sessions"]
    if history is not None and (type(history) is not int or history < 0):
        raise bad("min_history_sessions must be null or a non-negative integer")
    if data["benchmark"] is not None and not isinstance(data["benchmark"], str):
        raise bad("benchmark must be null or a series code")
    if data["fu_model_ref"] is not None or data["first_origin"] is not None:
        raise bad("fu_model_ref is Phase B's and first_origin is fafnir's: both null")
    return SeriesDefinition(
        code=data["code"],
        name=data["name"],
        description=data["description"],
        target=data["target"],
        level=data["level"],
        method=data["method"],
        unit=data["unit"],
        horizons=tuple(data["horizons"]),
        stored_horizons=tuple(data["stored_horizons"]),
        cadence=data["cadence"],
        definition_ref=data["definition_ref"],
        definition_version=data["definition_version"],
        reads=tuple(reads["reads"]),
        min_history_sessions=history,
        benchmark=data["benchmark"],
    )


@dataclass(frozen=True)
class Predecessor:
    """The version a version was made from (``norn model new``)."""

    name: str
    version: str
    config_hash: str

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version, "config_hash": self.config_hash}


@dataclass(frozen=True)
class OwnerReview:
    """The owner's recorded review of a CMA version, on which it is published (ADR 0003
    decision 7): no test makes a CMA's challenger ``active``, so the review names those
    the version serves by default (ADR 0008's amendment of 2026-12-29)."""

    #: Where the review is filed: "R.T., 2027-01-04, memo 12".
    record: str
    #: The challengers it makes ``active``, in code order; one for each class that has a
    #: CMA, by the rule :func:`norn.library.default_cma_series` checks.
    serves: tuple[str, ...]


@dataclass(frozen=True)
class Evaluation:
    """The evaluation a published volatility or return version's default rests on (ADR
    0003 decision 6): the report, and the challengers the owner made ``active`` on it
    (ADR 0008's amendment of 2026-12-30)."""

    #: The ``report_id`` of the evaluation report (``norn report``).
    report: str
    #: The challengers that beat their benchmark and are served by default, in code order;
    #: at most one where several would answer one read
    #: (:func:`norn.library.check_evaluation`).
    serves: tuple[str, ...]


#: The key of the model document's configuration that holds the definitions of the
#: version's research series: series the library does not define (A6-7). Written only
#: when there are any, so no other version's document, nor its hash, changes.
RESEARCH_SERIES = "research_series"
#: The status floor's entry for the realized definitions.
REALIZED_FLOOR = "*realized"


@dataclass(frozen=True)
class SeriesRef:
    """A series in a model version: its code, role, column-group position and the
    definition version this model version uses (the registry's model series)."""

    code: str
    role: Role
    position: int
    definition_version: str


@dataclass(frozen=True)
class ModelVersion:
    """One version of a model: what fafnir's registry holds and the manifest names.

    ``start_date`` is the model's first forecast origin, the configuration's
    ``forecast_origin_start``: one date, stated once. A ``published`` version carries the
    hash it was published with, and is refused (exit 3) if its document no longer hashes
    to it (ADR 0008 decision 5); a draft may still change, and has none.
    """

    name: str
    version: str
    model_family: ModelFamily
    status: ModelStatus
    config: WalkForwardConfig | UsCmaConfig | UsRetConfig
    series: tuple[SeriesRef, ...]
    published_hash: str | None = None
    #: The definitions of the series ``norn series add`` defined and the library does
    #: not (A6-7): in the configuration, so in the hash. Never in a published version.
    research: tuple[SeriesDefinition, ...] = ()
    #: The version this one was made from, for a version ``norn model new`` made.
    predecessor: Predecessor | None = None
    #: The statuses its series reached through the versions before it, where they are
    #: past what this version alone gives them: a registry file never moves one back.
    #: ``(code, status)`` in code order; the code ``*realized`` stands for the realized
    #: definitions.
    status_floor: tuple[tuple[str, Status], ...] = ()
    #: The owner's review a published CMA version rests on; no other version has one. Not
    #: in the hash: it changes no figure, only which of them is served by default.
    review: OwnerReview | None = None
    #: The evaluation that made a published volatility or return version's challengers
    #: ``active``; None while none is. Not in the hash, as the review is not, so it may be
    #: recorded in a release after the one that published the version.
    evaluation: Evaluation | None = None

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not _NAME.fullmatch(self.name):
            problems.append(f"name {self.name!r} is not a code")
        if not _VERSION.fullmatch(self.version):
            problems.append(f"version {self.version!r} is not a version label")
        if [s.position for s in self.series] != list(range(len(self.series))):
            problems.append("series positions must be 0 to n-1, in order")
        if len({s.code for s in self.series}) != len(self.series):
            problems.append("a series is named twice")
        if not any(s.role == "benchmark" for s in self.series):
            problems.append("a model version computes its benchmark (ADR 0003 decision 5)")
        if (self.status == "published") != (self.published_hash is not None):
            problems.append("a published version carries its hash, and only it")
        codes = {s.code for s in self.series}
        research = [d.code for d in self.research]
        if len(set(research)) != len(research) or not set(research) <= codes:
            problems.append("a research definition is of a series the version names, once")
        if self.status == "published" and self.research:
            problems.append("a published version names only the library's series")
        floor = [c for c, _ in self.status_floor]
        if floor != sorted(set(floor)) or not set(floor) <= codes | {REALIZED_FLOOR}:
            problems.append("a status floor names the version's series, once each, in order")
        if self.review is not None:
            if self.model_family != "cma":
                problems.append(
                    "an owner's review makes only a CMA version's series active: any other "
                    "challenger becomes active by beating its benchmark (ADR 0003 decision 6)"
                )
            if self.status != "published":
                problems.append("an owner's review is recorded when a version is published")
            if not self.review.record.strip():
                problems.append("an owner's review says where it is filed")
            serves = list(self.review.serves)
            if serves != sorted(set(serves)) or not set(serves) <= codes:
                problems.append("a review names the version's series, once each, in order")
        if self.evaluation is not None:
            if self.model_family == "cma":
                problems.append(
                    "a CMA is not tested: its default comes from the owner's review (ADR 0003 "
                    "decision 7)"
                )
            if self.status != "published":
                problems.append("an evaluation is recorded on a published version")
            if not _REPORT_ID.fullmatch(self.evaluation.report):
                problems.append("an evaluation names its report by its report_id, a sha256")
            challengers = {s.code for s in self.series if s.role == "challenger"}
            made = list(self.evaluation.serves)
            if not made or made != sorted(set(made)) or not set(made) <= challengers:
                problems.append(
                    "an evaluation names the version's challengers it makes active, once "
                    "each, in order"
                )
        if problems:
            raise InputError(f"model {self.name}@{self.version}: " + "; ".join(problems))

    @property
    def spec(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def start_date(self) -> date:
        return self.config.forecast_origin_start

    def document(self) -> dict[str, Any]:
        """The model document fafnir's rule hashes: name, family, start date, the full
        configuration and the series in position order (ADR 0008 decision 4)."""
        return {
            "name": self.name,
            "model_family": self.model_family,
            "start_date": self.start_date.isoformat(),
            "config": self.config_document(),
            "series": [
                {
                    "code": s.code,
                    "role": s.role,
                    "position": s.position,
                    "definition_version": s.definition_version,
                }
                for s in self.series
            ],
        }

    def config_document(self) -> dict[str, Any]:
        """The configuration as the document holds it: the engine's, and the research
        series' definitions when the version has any."""
        if isinstance(self.config, UsCmaConfig):
            return cma_config_to_dict(self.config)
        if isinstance(self.config, UsRetConfig):
            return ret_config_to_dict(self.config)
        config = config_to_dict(self.config)
        if self.research:
            ordered = sorted(self.research, key=lambda d: d.code)
            config[RESEARCH_SERIES] = [d.definition() for d in ordered]
        return config

    def computed_hash(self) -> str:
        """The version's hash, by the one rule (:func:`norn.artifacts.registry.config_hash`)."""
        from norn.artifacts.registry import config_hash

        return config_hash(self.document())

    def checked(self) -> str:
        """The hash, refused (exit 3) for a published version that no longer hashes to
        the value it was published with: its configuration was edited in place."""
        found = self.computed_hash()
        if self.published_hash is not None and found != self.published_hash:
            raise InputError(
                f"{self.spec} is published with hash {self.published_hash[:12]} and its "
                f"configuration now hashes to {found[:12]}: a published version is "
                "immutable, and a change is a new version (norn model new)",
                model=self.spec,
                published_hash=self.published_hash,
                config_hash=found,
            )
        return found


def _vol_series(definition_version: str = "1") -> tuple[SeriesRef, ...]:
    codes: tuple[tuple[str, Role], ...] = (
        ("sec_vol_ewma", "benchmark"),
        ("sec_vol_garch_t", "challenger"),
        ("sec_vol_gjr_skewt", "challenger"),
        ("sec_vol_har_rv", "challenger"),
    )
    return tuple(SeriesRef(c, r, i, definition_version) for i, (c, r) in enumerate(codes))


#: ``us_vol_v1@1`` (ADR 0008 decision 1): EWMA, the benchmark, and GARCH-t, GJR-skew-t
#: and HAR at the security level, on :data:`WALK_FORWARD_V1`. A draft until the owner
#: publishes it (VM-A11's pilot first), in a release (ADR 0008's amendment of
#: 2026-12-30). It has no aggregate-level series: they are a later version's.
US_VOL_V1_1 = ModelVersion(
    name="us_vol_v1",
    version="1",
    model_family="volatility",
    status="draft",
    config=WALK_FORWARD_V1,
    series=_vol_series(),
)


def _cma_series(definition_version: str = "1") -> tuple[SeriesRef, ...]:
    codes: tuple[tuple[str, Role], ...] = (
        ("ac_cma_trailing", "benchmark"),
        ("ac_cma_building_block", "challenger"),
        ("ac_cma_building_block_exval", "challenger"),
        ("ac_cma_yield_rolldown", "challenger"),
        ("ac_cma_cash", "challenger"),
        ("ac_vol_long_gjr_skewt", "challenger"),
        ("ac_vol_long_sample", "challenger"),
        ("agg_vol_long_gjr_skewt", "challenger"),
        ("ac_cov_lw", "benchmark"),
        ("ac_cov_ewma", "challenger"),
        ("ac_ro_implied", "challenger"),
        ("ac_cma_payout_growth", "challenger"),
        ("ac_cma_real_yield", "challenger"),
        ("ac_cma_credit_spread", "challenger"),
        ("ac_cma_yield_ratio", "challenger"),
        ("ac_cma_cash_excess", "challenger"),
    )
    return tuple(SeriesRef(c, r, i, definition_version) for i, (c, r) in enumerate(codes))


#: ``us_cma_v1@1`` (ADR 0003, ADR 0008 decision 1; methodology §8): the CMAs beside
#: their benchmark, the long horizons, the covariance and the cross-check, on
#: :data:`US_CMA_CONFIG_V1`. A draft until the owner publishes it.
US_CMA_V1_1 = ModelVersion(
    name="us_cma_v1",
    version="1",
    model_family="cma",
    status="draft",
    config=US_CMA_CONFIG_V1,
    series=_cma_series(),
)

#: ``us_ret_v1@1`` (ADR 0003, ADR 0008 decision 1; methodology §7): the shrunk mean and
#: the CAPM-implied return, both benchmarks, on :data:`US_RET_CONFIG_V1`. A draft until
#: the owner publishes it, after the two versions it names.
US_RET_V1_1 = ModelVersion(
    name="us_ret_v1",
    version="1",
    model_family="return",
    status="draft",
    config=US_RET_CONFIG_V1,
    series=(
        SeriesRef("sec_ret_shrunk_mean", "benchmark", 0, "1"),
        SeriesRef("sec_ret_capm", "benchmark", 1, "1"),
    ),
)

#: Every built-in model version, by ``NAME@VERSION``.
MODELS: dict[str, ModelVersion] = {m.spec: m for m in (US_VOL_V1_1, US_CMA_V1_1, US_RET_V1_1)}


def resolve_model(spec: str) -> ModelVersion:
    """A built-in model version, ``NAME@VERSION``, its hash checked (exit 3 if a
    published one was edited). A version ``norn model new`` made is read from its file
    (:func:`norn.library.load_model_file`)."""
    name, at, version = spec.partition("@")
    if not at or not name or not version:
        raise InputError(f"{spec!r} is not NAME@VERSION", model=spec)
    found = MODELS.get(spec)
    if found is None:
        known = ", ".join(sorted(MODELS))
        raise InputError(f"no built-in model {spec}; built in: {known}", model=spec)
    found.checked()
    return found
