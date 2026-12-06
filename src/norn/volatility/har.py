"""HAR-RV, re-estimated at month-end (ADR 0003, ADR 0005).

Not built yet: milestone VM-A4. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def fit_har() -> NoReturn:
    """Planned: the HAR-RV estimation (VM-A4, norn#12)."""
    planned("VM-A4", "The HAR-RV estimation", 12)


def har_forecasts() -> NoReturn:
    """Planned: the 1-, 5- and 21-session HAR forecasts (VM-A4, norn#12)."""
    planned("VM-A4", "The 1-, 5- and 21-session HAR forecasts", 12)
