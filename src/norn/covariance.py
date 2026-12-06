"""The asset-class covariance: Ledoit-Wolf and EWMA, positive semi-definite or refused
(ADR 0003, ADR 0004).

Not built yet: milestone VM-A5. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def ledoit_wolf() -> NoReturn:
    """Planned: the Ledoit-Wolf asset-class covariance (VM-A5, norn#22)."""
    planned("VM-A5", "The Ledoit-Wolf asset-class covariance", 22)


def ewma_covariance() -> NoReturn:
    """Planned: the EWMA asset-class covariance (VM-A5, norn#22)."""
    planned("VM-A5", "The EWMA asset-class covariance", 22)
