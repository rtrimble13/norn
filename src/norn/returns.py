"""Security-return benchmarks: the shrunk mean and the CAPM-implied return (ADR 0003).

Not built yet: milestone VM-A5. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def shrunk_mean() -> NoReturn:
    """Planned: the James-Stein shrunk mean (VM-A5, norn#19)."""
    planned("VM-A5", "The James-Stein shrunk mean", 19)


def capm_implied() -> NoReturn:
    """Planned: the CAPM-implied return (VM-A5, norn#19)."""
    planned("VM-A5", "The CAPM-implied return", 19)
