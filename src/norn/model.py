"""The model configuration: every number that changes an output (ADR 0008).

A change to any of them is a new model version. ``us_vol_v1@1``, ``us_ret_v1@1``
and ``us_cma_v1@1`` are defined at VM-A6.

Not built yet: milestone VM-A4, VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal, NoReturn

from norn._planned import planned

#: The GARCH fit window and the history a fit needs (methodology §6.9, Appendix A):
#: one number each, read by both the coverage universe and the volatility
#: configuration, so the security counted as covered for GARCH is the one the fit
#: accepts. A model file that sets them must set both sections alike (VM-A6).
FIT_WINDOW_MAX = 2520
HISTORY_MIN_GARCH = 504

#: `sessions_per_year` (methodology §2.6, Appendix A, every scope): volatility is shown
#: as √(252 · variance per session); a return is annualized only over 252 sessions or more.
SESSIONS_PER_YEAR = 252


def configuration() -> NoReturn:
    """Planned: the model configuration (VM-A4, norn#14)."""
    planned("VM-A4", "The model configuration", 14)


def resolve_model() -> NoReturn:
    """Planned: resolving NAME@VERSION or a model file to its configuration (VM-A6, norn#29)."""
    planned("VM-A6", "Resolving NAME@VERSION or a model file to its configuration", 29)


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
    history_min_ewma_har: int = 63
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
# The aggregates' gate on sectors (ADR 0004 decision 6; methodology §4.4). The read
# gate is A4-1, norn#5; the market and size buckets join this section with A4-9.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AggregatesConfig:
    """What the aggregates are built over."""

    #: SIC sector aggregates. Gated on fafnir ADR 0028's point-in-time history being
    #: loaded and reviewed: ``panel_classification`` is read only when this is set,
    #: and the gate refuses the read otherwise (exit 3). Today's classification is
    #: never used.
    sectors: bool = False


#: The version-1 aggregates configuration: no sectors.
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
    param_cov_type: Literal["robust", "classic"]  # arch's covariance (§6.7)
    backcast_tau: int  # `backcast`: residuals in arch's backcast (§6.3)
    backcast_decay: float  # `backcast`: their weights' decay (§6.3)
    kappa_tol: float  # `kappa_tol`: absolute quadrature tolerance for κ and ES (§6.5, §6.11)
    nu_min_accept: float  # `nu_min_accept`: ν̂ at or below is a boundary solution (§6.7)
    zeta_max_accept: float  # `zeta_max_accept`: |ζ̂| at or above is refused (§6.7)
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
    param_cov_type="robust",  # arch's default, the covariance §6.7 and §10 read
    backcast_tau=ARCH_BACKCAST_TAU,
    backcast_decay=ARCH_BACKCAST_DECAY,
    kappa_tol=1e-10,
    nu_min_accept=2.10,
    zeta_max_accept=0.99,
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
