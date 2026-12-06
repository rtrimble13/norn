"""Re-run a manifest and compare (ADR 0006).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def reproduce() -> NoReturn:
    """Planned: reproducing a run from its manifest (VM-A6, norn#28)."""
    planned("VM-A6", "Reproducing a run from its manifest", 28)
