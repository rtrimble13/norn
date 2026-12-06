"""Reads from the fafnir warehouse, through duk only (ADR 0006).

The one module that may import duk. No SQL and no database driver anywhere in norn.
Every read returns its lineage block, which the run manifest records. ``DukSource``
reads over a database connection on the host; ``FixtureSource`` serves the same
tables from Parquet for every test.

Not built yet: milestone VM-A4. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def read_prices() -> NoReturn:
    """Planned: the panel_prices read: total return, closes, volume, market cap (VM-A4, norn#5)."""
    planned("VM-A4", "The panel_prices read: total return, closes, volume, market cap", 5)


def read_bars() -> NoReturn:
    """Planned: the panel_bars read: adjusted OHLC (VM-A4, norn#5)."""
    planned("VM-A4", "The panel_bars read: adjusted OHLC", 5)


def read_universe() -> NoReturn:
    """Planned: the panel_universe read: listings, delistings and their reasons (VM-A4, norn#5)."""
    planned("VM-A4", "The panel_universe read: listings, delistings and their reasons", 5)


def read_attribute_snapshots() -> NoReturn:
    """Planned: the panel_attribute_snapshots read (VM-A4, norn#5)."""
    planned("VM-A4", "The panel_attribute_snapshots read", 5)


def read_rates() -> NoReturn:
    """Planned: the panel_rates read: rf_return per session (VM-A4, norn#5)."""
    planned("VM-A4", "The panel_rates read: rf_return per session", 5)


def read_calendar() -> NoReturn:
    """Planned: the XNYS calendar read (VM-A4, norn#5)."""
    planned("VM-A4", "The XNYS calendar read", 5)


def read_treasury_curve() -> NoReturn:
    """Planned: the treasury_rates read, as of each origin (VM-A4, norn#5)."""
    planned("VM-A4", "The treasury_rates read, as of each origin", 5)


def read_statements() -> NoReturn:
    """Planned: the panel_statements read (VM-A4, norn#5)."""
    planned("VM-A4", "The panel_statements read", 5)


def read_dq_flags() -> NoReturn:
    """Planned: the read of open error-level DQ flags on bars (VM-A4, norn#5)."""
    planned("VM-A4", "The read of open error-level DQ flags on bars", 5)


def read_delisting_returns() -> NoReturn:
    """Planned: the read of fu's imputed delisting returns (VM-A4, norn#5)."""
    planned("VM-A4", "The read of fu's imputed delisting returns", 5)


def read_classification() -> NoReturn:
    """Planned: the gated panel_classification read (VM-A4, norn#5)."""
    planned("VM-A4", "The gated panel_classification read", 5)
