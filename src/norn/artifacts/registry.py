"""The registry file and the model hash, computed here and nowhere else (ADR 0008).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def config_hash() -> NoReturn:
    """Planned: the model hash, by fafnir's rule (VM-A6, norn#24)."""
    planned("VM-A6", "The model hash, by fafnir's rule", 24)


def export_registry() -> NoReturn:
    """Planned: the registry export (VM-A6, norn#29)."""
    planned("VM-A6", "The registry export", 29)
