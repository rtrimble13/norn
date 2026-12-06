"""A run: walk-forward, models and the artifact; the backfill in chunks (ADR 0006,
ADR 0009).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def compute() -> NoReturn:
    """Planned: A run of norn compute (VM-A6, norn#26)."""
    planned("VM-A6", "A run of norn compute", 26)


def backfill() -> NoReturn:
    """Planned: the chunked backfill (VM-A6, norn#27)."""
    planned("VM-A6", "The chunked backfill", 27)
