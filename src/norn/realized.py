"""Realized estimators and realized targets (ADR 0003, ADR 0004; methodology §2).

Every return comes from fafnir's one total-return definition; norn never rebuilds
a return from prices and dividends.

Not built yet: milestone VM-A4, VM-A8. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def trailing_returns() -> NoReturn:
    """Planned: trailing total and excess returns (VM-A4, norn#8)."""
    planned("VM-A4", "Trailing total and excess returns", 8)


def close_to_close() -> NoReturn:
    """Planned: close-to-close volatility (VM-A4, norn#8)."""
    planned("VM-A4", "Close-to-close volatility", 8)


def ewma_realized() -> NoReturn:
    """Planned: the realized EWMA volatility (VM-A4, norn#8)."""
    planned("VM-A4", "The realized EWMA volatility", 8)


def yang_zhang() -> NoReturn:
    """Planned: yang-Zhang volatility (VM-A4, norn#8)."""
    planned("VM-A4", "Yang-Zhang volatility", 8)


def parkinson() -> NoReturn:
    """Planned: parkinson volatility (VM-A4, norn#8)."""
    planned("VM-A4", "Parkinson volatility", 8)


def downside_semideviation() -> NoReturn:
    """Planned: downside semideviation (VM-A4, norn#8)."""
    planned("VM-A4", "Downside semideviation", 8)


def realized_targets() -> NoReturn:
    """Planned: realized targets at maturity (VM-A8, norn#31)."""
    planned("VM-A8", "Realized targets at maturity", 31)
