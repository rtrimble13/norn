"""The coverage universe, history requirements, delistings and the pending inputs
(ADR 0004).

Not built yet: milestone VM-A4, VM-A8. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def coverage() -> NoReturn:
    """Planned: the coverage universe on each origin (VM-A4, norn#7)."""
    planned("VM-A4", "The coverage universe on each origin", 7)


def history_counts() -> NoReturn:
    """Planned: the history requirements, with counts by reason (VM-A4, norn#7)."""
    planned("VM-A4", "The history requirements, with counts by reason", 7)


def pending_inputs() -> NoReturn:
    """Planned: the delisting inputs a pending target waits on (VM-A8, norn#31)."""
    planned("VM-A8", "The delisting inputs a pending target waits on", 31)
