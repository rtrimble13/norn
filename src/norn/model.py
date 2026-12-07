"""The model configuration: every number that changes an output (ADR 0008).

A change to any of them is a new model version. ``us_vol_v1@1``, ``us_ret_v1@1``
and ``us_cma_v1@1`` are defined at VM-A6.

Not built yet: milestone VM-A4, VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NoReturn

from norn._planned import planned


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
    history_min_garch: int = 504
    #: Sessions since the first bar a security-return benchmark needs
    #: (``history_min_returns``; its 12 monthly returns are counted with the benchmarks
    #: at VM-A5).
    history_min_returns: int = 252
    #: The sessions, ending at the origin, over which valid returns are counted: the
    #: fit window (``fit_window_max``, §6.9). A security whose first bar precedes it is
    #: credited only with the valid returns inside it. It must equal the GARCH fit
    #: window, which is the same number in the volatility configuration.
    history_window: int = 2520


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
