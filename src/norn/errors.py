"""Exit codes and the errors that carry them (ADR 0009, decision 3).

The table is an interface: fafnir's ``scripts/forecast_update.sh`` branches on these
numbers. Changing one is a breaking change. The fallback reason codes of ADR 0005
are ``FallbackReason``, at the end of this module.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum


class ExitCode(IntEnum):
    """The process exit status of every ``norn`` command."""

    OK = 0
    ERROR = 1  # unexpected error, or a command not built yet (it names its milestone)
    USAGE = 2  # bad arguments
    INPUT = 3  # input unavailable or invalid: missing state, stale fafnir, a gated read
    OUTPUT_INVALID = 4  # an output invariant did not hold
    THRESHOLD = 5  # a diagnostic threshold was breached
    REPRODUCTION_MISMATCH = 6  # a reproduced run differs from the original


class NornError(Exception):
    """An error with a stable ``code`` string and the exit status it maps to."""

    exit_code: ExitCode = ExitCode.ERROR
    code: str = "error"

    def __init__(self, message: str, **context: object) -> None:
        super().__init__(message)
        self.message = message
        self.context = context


class UsageError(NornError):
    """The command was called wrongly (arguments that parse but do not fit together)."""

    exit_code = ExitCode.USAGE
    code = "usage"


class InputError(NornError):
    """Input data is unavailable or failed validation."""

    exit_code = ExitCode.INPUT
    code = "input_invalid"


class OutputInvariantError(NornError):
    """An output invariant did not hold; nothing should be loaded."""

    exit_code = ExitCode.OUTPUT_INVALID
    code = "output_invalid"


class ThresholdBreach(NornError):
    """A diagnostic threshold was breached."""

    exit_code = ExitCode.THRESHOLD
    code = "threshold_breached"


class ReproductionMismatch(NornError):
    """A reproduced run does not match the original within tolerance."""

    exit_code = ExitCode.REPRODUCTION_MISMATCH
    code = "reproduction_mismatch"


# ---------------------------------------------------------------------------
# Reads that cannot be made (A4-1, norn#5).
# ---------------------------------------------------------------------------


class ReadUnavailable(InputError):
    """A read norn needs that duk does not serve (yet), or serves without lineage.

    Never worked around: a capability duk lacks is added to duk, in fafnir.
    """

    code = "read_unavailable"


class ReadGated(InputError):
    """A read refused by a gate in the configuration (fafnir ADR 0028 for sectors)."""

    code = "read_gated"


# ---------------------------------------------------------------------------------------
# The fallback reason codes (ADR 0005 decision 7, with its VM-A4 amendments) and the
# error for a fit that fails in a way none of them names (VM-A4: A4-6, norn#10).
# ---------------------------------------------------------------------------------------


class FallbackReason(StrEnum):
    """Why a fit was not accepted, or a value not produced: a closed list.

    The codes are an interface (fafnir's checks, the contract's ``fallback_reason`` and
    ``by_reason`` counts). Adding one is a release; mapping an unknown condition to the
    nearest one is never allowed (``UnknownFitFailure``).
    """

    SHORT_HISTORY = "short_history"  # fewer sessions in the window than the minimum
    NOT_CONVERGED = "not_converged"  # the optimizer reported failure
    NONSTATIONARY = "nonstationary"  # persistence (α + β, or α + β + γκ) ≥ 1
    BOUND = "bound"  # a parameter at or outside its configured bound
    NON_FINITE = "non_finite"  # a non-finite likelihood, parameter, κ or state
    NO_RANGE = "no_range"  # a range-based input on a bar without a range
    HESSIAN = "hessian"  # arch's parameter covariance non-finite, not PD or not computable
    STALE_INPUT = "stale_input"  # over stale_run_max zero returns in a row in the window
    SINGULAR_DESIGN = "singular_design"  # HAR: the scaled design's X'X condition too high
    NONPOSITIVE_FORECAST = "nonpositive_forecast"  # HAR: a forecast <= 0 or non-finite


class UnknownFitFailure(NornError):
    """A fit failed in a way no reason code names: an error, never a fallback (exit 1)."""

    exit_code = ExitCode.ERROR
    code = "unknown_fit_failure"


# ---------------------------------------------------------------------------------------
# Why a realized estimate has no value (VM-A4: A4-4, norn#8; methodology §3.2–§3.6, §5).
# ---------------------------------------------------------------------------------------


class RealizedRefusal(StrEnum):
    """Why a realized estimate is null: a closed list, each counted, never a zero.

    The first two share their codes with :class:`FallbackReason`; the last two are
    methodology §3.2 and §3.3's names for a cumulative window that cannot be summed.
    """

    SHORT_HISTORY = "short_history"  # a Coverage shortfall, or under min_valid_fraction valid
    NO_RANGE = "no_range"  # a range estimator on a fund at NAV, or a window without ranges
    SCREENED_RETURN = "screened_return"  # a cumulative window holds a screened return
    RETURN_MISSING = "return_missing"  # a cumulative window holds a NULL return or rf_return


# ---------------------------------------------------------------------------------------
# Why a realized target has no value, or waits (VM-A8: A8-1, norn#31; methodology §9.1,
# §9.2; ADR 0003 decisions 10 and 11; fafnir ADR 0040 §8).
# ---------------------------------------------------------------------------------------


class TargetRefusal(StrEnum):
    """Why a measure of a realized target has no value: a closed list, each counted by
    measure and reason, never a zero and never written as a value.

    The first two are :class:`RealizedRefusal`'s, for the window's cumulative return.
    """

    SCREENED_RETURN = "screened_return"  # the window holds a screened return
    RETURN_MISSING = "return_missing"  # a NULL return in the window, or a NULL rf_return
    NO_BAR_AT_MATURITY = "no_bar_at_maturity"  # no bar on t+h, and no delisting recorded
    GAP_IN_WINDOW = "gap_in_window"  # covered sessions under target_min_coverage of h
    NOT_COVERED_BY_FU = "not_covered_by_fu"  # delisted; not common stock, nor a fund or ETF
    NO_MEMBERS = "no_members"  # an aggregate session in the window with no member


class PendingReason(StrEnum):
    """Why a realized target is pending: neither scored nor dropped (ADR 0003 decision
    10). fafnir's ``forecast.*_target.pending_reason`` takes exactly these."""

    DELISTING_RETURN_NOT_LOADED = "delisting_return_not_loaded"  # fu's return is not loaded
    MEMBER_PENDING = "member_pending"  # an aggregate whose window holds a pending member


# ---------------------------------------------------------------------------------------
# Why a HAR value is absent or falls back (VM-A4: A4-8, norn#12; methodology §6.8).
# ---------------------------------------------------------------------------------------


class HarRefusal(StrEnum):
    """Why a HAR regression or one origin's HAR value has none: a closed list.

    The first four share their codes with :class:`FallbackReason`. ``lags_missing`` is
    HAR's own and is not a fallback code: the origin's regressor row lacks its daily
    lag (the origin has no valid one-session return, §3.2–§3.3) or misses more than
    ``har_lags_missing_max`` monthly lags. The value is absent and counted; whether
    such an origin should fall back to the EWMA state instead is open (A4-10).
    """

    SHORT_HISTORY = "short_history"  # under history_min_ewma_har returns or har_min_obs rows
    NO_RANGE = "no_range"  # the origin's bar has no usable range in a range window
    SINGULAR_DESIGN = "singular_design"  # the regression's design is singular
    STALE_INPUT = "stale_input"  # the window holds a stale price run (§3.4)
    NONPOSITIVE_FORECAST = "nonpositive_forecast"  # the forecast is <= 0 or not finite
    LAGS_MISSING = "lags_missing"  # the origin's regressors cannot be formed


# ---------------------------------------------------------------------------------------
# Why a security-return benchmark has no value (VM-A5: A5-1, norn#19; methodology §7).
# ---------------------------------------------------------------------------------------


class ReturnRefusal(StrEnum):
    """Why a return benchmark is absent at an origin and horizon: a closed list, each
    counted, never a zero. The first three share their codes with :class:`FallbackReason`.
    A month a mean or a β cannot use is counted by :class:`RealizedRefusal`'s codes.
    """

    SHORT_HISTORY = "short_history"  # under 252 sessions, or under 12 valid months
    NO_PEER = "no_peer"  # no size bucket, or a bucket or cross-section short of peer_min
    NON_FINITE = "non_finite"  # a degenerate regression, or ln of a non-positive number
    VARIANCE_MISSING = "variance_missing"  # return_sd_source serves no variance there
    RATE_MISSING = "rate_missing"  # no DTB3 rate in force on the origin
    ERP_MISSING = "erp_missing"  # us_cma_v1 gives no ERP at the month-end


# ---------------------------------------------------------------------------------------
# Why an asset class is absent on an origin (VM-A5: A5-2, norn#20; ADR 0004 decision 9).
# ---------------------------------------------------------------------------------------


class ClassAbsence(StrEnum):
    """Why a class is absent from an origin's CMAs and covariance: a closed list, each
    class listed with its reason in every CMA table. ``curve_missing`` also names a
    Treasury bucket's month whose return cannot be made."""

    NOT_LISTED = "not_listed"  # the proxy ETF has no bar on or before the origin
    WARM_UP = "warm_up"  # fewer than class_warmup_sessions since the proxy's first bar
    DELISTED = "delisted"  # the proxy's delisting is known on or before the origin
    CURVE_MISSING = "curve_missing"  # no curve as of t, or one that cannot give M and M − 1
    RATE_MISSING = "rate_missing"  # no DTB3 rate in force on the origin


# ---------------------------------------------------------------------------------------
# Why a class is left out of the asset-class covariance, or the matrix is not made
# (VM-A5: A5-4, norn#22; methodology §8.7).
# ---------------------------------------------------------------------------------------


class CovarianceRefusal(StrEnum):
    """Why a present class is excluded from an origin's covariance, or why no matrix is
    made at it: a closed list, each listed with the origin, never a zero."""

    SHORT_HISTORY = "short_history"  # a class: under cov_min_months returns up to the origin
    SHORT_WINDOW = "short_window"  # the matrix: under cov_min_months months common to all
    NO_CLASS = "no_class"  # the matrix: no present class but cash has the history


class ReverseOptimizationRefusal(StrEnum):
    """Why no reverse-optimization implied return is made at an origin (methodology
    §8.8): a closed list, listed with the origin, never a zero."""

    NO_COVARIANCE = "no_covariance"  # the origin's covariance was refused (its reason listed)
    NO_REFERENCE_WEIGHT = "no_reference_weight"  # the matrix's classes all have weight zero


class CmaRefusal(StrEnum):
    """Why a CMA figure is not made at an origin: a closed list, each listed in the CMA
    table with the origin, never a zero (methodology §8.2)."""

    VALUATION_HISTORY_SHORT = "valuation_history_short"  # no EY10 or EY* at t: no full total
    EARNINGS_NOT_POSITIVE = "earnings_not_positive"  # EY10 at t not positive: no full total
    CAP_COVERAGE = "cap_coverage"  # a block's members with a value hold too little of the cap
    NO_MEMBERS = "no_members"  # the market has no member at the month-end
    # The ETF classes' CMAs (§8.11):
    PAYOUT_HISTORY_SHORT = "payout_history_short"  # a fund's payout window is not whole
    PAYOUT_NEGATIVE = "payout_negative"  # its total returns fall short of its prices
    REAL_YIELD_MISSING = "real_yield_missing"  # no real curve known at t, or too old
    CORPORATE_YIELD_MISSING = "corporate_yield_missing"  # no corporate yield, or too old
    CURVE_SHORT = "curve_short"  # the Treasury curve lacks the figure's maturities
    NO_VOLATILITY = "no_volatility"  # an arithmetic assumption without its class's s²_Y
    CASH_MISSING = "cash_missing"  # no cash CMA, or no variance of cash's, to add to


class TrailingRefusal(StrEnum):
    """Why a class has no trailing-history benchmark at an origin and horizon (methodology
    §8.9): a closed list, counted, never a zero."""

    SHORT_HISTORY = "short_history"  # fewer than 12·Y months since the class's first return
    MISSING_MONTH = "missing_month"  # a month in the last 12·Y without a return: never filled


class TtmExclusion(StrEnum):
    """Why a member has no trailing-twelve-month value for a block at a month-end, each
    counted (methodology §8.2)."""

    NO_TTM = "no_ttm"  # neither four contiguous quarters nor a fiscal year in force at t
    NON_USD = "non_usd"  # a value it sums is not reported in USD: fafnir has no FX
    STALE = "ttm_stale"  # it ends more than ttm_max_age_months before t
