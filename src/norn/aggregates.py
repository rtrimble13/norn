"""The market and size buckets; sectors are gated on fafnir ADR 0028 (ADR 0004).

Not built yet: milestone VM-A4. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def bucket_membership() -> NoReturn:
    """Planned: aggregate membership and weights (VM-A4, norn#13)."""
    planned("VM-A4", "Aggregate membership and weights", 13)


def aggregate_returns() -> NoReturn:
    """Planned: aggregate returns (VM-A4, norn#13)."""
    planned("VM-A4", "Aggregate returns", 13)
