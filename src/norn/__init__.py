"""norn: point-in-time return and volatility estimates and forecasts on the fafnir warehouse.

The version is written once, here (ADR 0001). ``pyproject.toml`` reads it, the CLI
prints it, every run manifest will record it, and ``scripts/release.py`` is the only
thing that rewrites it.
"""

# Before anything imports NumPy, Arrow or OpenBLAS: one set of code paths on every
# machine (norn._numerics; ADR 0002's amendment of 2026-12-11).
from norn import _numerics

_numerics.apply()

__version__ = "0.17.0"

__all__ = ["__version__"]
