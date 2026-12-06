"""The run artifact writer (ADR 0006).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def write_artifact() -> NoReturn:
    """Planned: the run artifact writer (VM-A6, norn#25)."""
    planned("VM-A6", "The run artifact writer", 25)
