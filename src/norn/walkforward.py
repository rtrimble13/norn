"""Origins, the refit schedule, the rolling window and the fallback rule (ADR 0005).

Not built yet: milestone VM-A4. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def origins() -> NoReturn:
    """Planned: the daily and month-end origins (VM-A4, norn#14)."""
    planned("VM-A4", "The daily and month-end origins", 14)


def refit_dates() -> NoReturn:
    """Planned: the month-end refit schedule (VM-A4, norn#14)."""
    planned("VM-A4", "The month-end refit schedule", 14)


def fit_window() -> NoReturn:
    """Planned: the rolling fit window (VM-A4, norn#14)."""
    planned("VM-A4", "The rolling fit window", 14)


def fallback() -> NoReturn:
    """Planned: the recorded fallback rule (VM-A4, norn#14)."""
    planned("VM-A4", "The recorded fallback rule", 14)
