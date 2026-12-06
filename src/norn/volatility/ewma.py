"""The EWMA volatility state, the benchmark (ADR 0003, ADR 0005).

Not built yet: milestone VM-A4. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def ewma_state() -> NoReturn:
    """Planned: the daily EWMA next-session variance (VM-A4, norn#9)."""
    planned("VM-A4", "The daily EWMA next-session variance", 9)


def ewma_horizon_variance() -> NoReturn:
    """Planned: the EWMA h-session variance (VM-A4, norn#9)."""
    planned("VM-A4", "The EWMA h-session variance", 9)
