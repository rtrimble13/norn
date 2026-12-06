"""GARCH-t and GJR-skew-t through ``arch``, and everything after the fit in norn's own
code: the fixed-parameter filter, kappa, the term structure, the cap and blend, VaR
and ES (ADR 0002, ADR 0005).

Not built yet: milestone VM-A4. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def fit_garch_t() -> NoReturn:
    """Planned: the GARCH(1,1)-t fit (VM-A4, norn#10)."""
    planned("VM-A4", "The GARCH(1,1)-t fit", 10)


def fit_gjr_skew_t() -> NoReturn:
    """Planned: the GJR(1,1)-skew-t fit (VM-A4, norn#10)."""
    planned("VM-A4", "The GJR(1,1)-skew-t fit", 10)


def filter_variance() -> NoReturn:
    """Planned: the fixed-parameter daily filter (VM-A4, norn#11)."""
    planned("VM-A4", "The fixed-parameter daily filter", 11)


def kappa() -> NoReturn:
    """Planned: kappa = E[z^2 1{z<0}] of the fitted distribution (VM-A4, norn#11)."""
    planned("VM-A4", "kappa = E[z^2 1{z<0}] of the fitted distribution", 11)


def term_structure() -> NoReturn:
    """Planned: the 1-252 session term structure (VM-A4, norn#11)."""
    planned("VM-A4", "The 1-252 session term structure", 11)


def cap_and_blend() -> NoReturn:
    """Planned: the cap and blend above 63 sessions (VM-A4, norn#11)."""
    planned("VM-A4", "The cap and blend above 63 sessions", 11)


def var_es() -> NoReturn:
    """Planned: vaR and ES from the fitted distribution (VM-A4, norn#11)."""
    planned("VM-A4", "VaR and ES from the fitted distribution", 11)
