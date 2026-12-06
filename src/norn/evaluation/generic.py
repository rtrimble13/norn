"""Generic forecast evaluation statistics (ADR 0007, after fu ADR 0008).

This module imports nothing else from norn, so it can be lifted out as its own package
when a second consumer exists. A test holds it to that.

Not built yet: milestone VM-A8 (norn#32). Every function here raises
``NotImplementedError`` naming its milestone.
"""

from __future__ import annotations

from typing import NoReturn


def _planned(what: str) -> NoReturn:
    raise NotImplementedError(
        f"{what} is not built yet: it is delivered in milestone VM-A8 (norn#32; see ROADMAP.md)."
    )


def qlike() -> NoReturn:
    """Planned: QLIKE loss (VM-A8, norn#32)."""
    _planned("QLIKE loss")


def mse() -> NoReturn:
    """Planned: mean squared error (VM-A8, norn#32)."""
    _planned("Mean squared error")


def mincer_zarnowitz() -> NoReturn:
    """Planned: the Mincer-Zarnowitz regression (VM-A8, norn#32)."""
    _planned("The Mincer-Zarnowitz regression")


def diebold_mariano() -> NoReturn:
    """Planned: the Diebold-Mariano test (VM-A8, norn#32)."""
    _planned("The Diebold-Mariano test")


def kupiec() -> NoReturn:
    """Planned: kupiec's proportion-of-failures test (VM-A8, norn#32)."""
    _planned("Kupiec's proportion-of-failures test")


def christoffersen() -> NoReturn:
    """Planned: christoffersen's independence and conditional coverage tests (VM-A8, norn#32)."""
    _planned("Christoffersen's independence and conditional coverage tests")


def es_backtest() -> NoReturn:
    """Planned: the expected-shortfall backtest (VM-A8, norn#32)."""
    _planned("The expected-shortfall backtest")


def oos_r2() -> NoReturn:
    """Planned: out-of-sample R-squared (VM-A8, norn#32)."""
    _planned("Out-of-sample R-squared")


def clark_west() -> NoReturn:
    """Planned: the Clark-West test (VM-A8, norn#32)."""
    _planned("The Clark-West test")


def newey_west() -> NoReturn:
    """Planned: the Newey-West HAC variance (VM-A8, norn#32)."""
    _planned("The Newey-West HAC variance")
