"""The state a run leaves for the next (ADR 0006).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def load_state() -> NoReturn:
    """Planned: loading a run's starting state (VM-A6, norn#26)."""
    planned("VM-A6", "Loading a run's starting state", 26)


def stage_state() -> NoReturn:
    """Planned: staging the state a run leaves (VM-A6, norn#26)."""
    planned("VM-A6", "Staging the state a run leaves", 26)
