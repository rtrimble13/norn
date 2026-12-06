"""The run manifest, against fafnir's vendored contract (ADR 0006).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def validate_manifest() -> NoReturn:
    """Planned: validating a manifest against the contract (VM-A6, norn#24)."""
    planned("VM-A6", "Validating a manifest against the contract", 24)


def build_manifest() -> NoReturn:
    """Planned: building a run's manifest (VM-A6, norn#25)."""
    planned("VM-A6", "Building a run's manifest", 25)
