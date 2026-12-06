"""The model evaluation layer: targets, pending, accuracy and fit diagnostics (ADR 0007).

``DiagnosticsConfig`` lives here: a threshold never changes the model hash, but it is
part of the run id.

Not built yet: milestone VM-A8. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def accuracy() -> NoReturn:
    """Planned: accuracy aggregates (VM-A8, norn#33)."""
    planned("VM-A8", "Accuracy aggregates", 33)


def fit_diagnostics() -> NoReturn:
    """Planned: fit diagnostics (VM-A8, norn#33)."""
    planned("VM-A8", "Fit diagnostics", 33)


def diagnose() -> NoReturn:
    """Planned: judging a run's diagnostics against thresholds (VM-A8, norn#34)."""
    planned("VM-A8", "Judging a run's diagnostics against thresholds", 34)


def score() -> NoReturn:
    """Planned: A score run (VM-A8, norn#34)."""
    planned("VM-A8", "A score run", 34)
