"""The model and series lifecycle: series definitions and model files (ADR 0008).

Not built yet: milestone VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def add_series() -> NoReturn:
    """Planned: norn series add (VM-A6, norn#30)."""
    planned("VM-A6", "norn series add", 30)


def retire_series() -> NoReturn:
    """Planned: norn series retire (VM-A6, norn#30)."""
    planned("VM-A6", "norn series retire", 30)


def new_model() -> NoReturn:
    """Planned: norn model new (VM-A6, norn#30)."""
    planned("VM-A6", "norn model new", 30)


def publish_model() -> NoReturn:
    """Planned: norn model publish (VM-A6, norn#30)."""
    planned("VM-A6", "norn model publish", 30)
