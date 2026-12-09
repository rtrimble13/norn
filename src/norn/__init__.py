"""norn: point-in-time return and volatility estimates and forecasts on the fafnir warehouse.

The version is written once, here (ADR 0001). ``pyproject.toml`` reads it, the CLI
prints it, every run manifest will record it, and ``scripts/release.py`` is the only
thing that rewrites it.
"""

__version__ = "0.11.0"

__all__ = ["__version__"]
