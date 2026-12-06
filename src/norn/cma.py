"""Asset-class proxies, capital market assumptions and their bands, and the
reverse-optimization cross-check (ADR 0003, ADR 0004).

Not built yet: milestone VM-A5. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def asset_class_returns() -> NoReturn:
    """Planned: the asset-class proxy return series (VM-A5, norn#20)."""
    planned("VM-A5", "The asset-class proxy return series", 20)


def capital_market_assumptions() -> NoReturn:
    """Planned: the CMAs (VM-A5, norn#21)."""
    planned("VM-A5", "The CMAs", 21)


def cma_bands() -> NoReturn:
    """Planned: the CMA bands (VM-A5, norn#21)."""
    planned("VM-A5", "The CMA bands", 21)


def reverse_optimization() -> NoReturn:
    """Planned: the reverse-optimization cross-check (VM-A5, norn#23)."""
    planned("VM-A5", "The reverse-optimization cross-check", 23)
