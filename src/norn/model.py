"""The model configuration: every number that changes an output (ADR 0008).

A change to any of them is a new model version. ``us_vol_v1@1``, ``us_ret_v1@1``
and ``us_cma_v1@1`` are defined at VM-A6.

Not built yet: milestone VM-A4, VM-A6. Every function here raises
``NotImplementedError`` naming its milestone and issue.
"""

from __future__ import annotations

from typing import NoReturn

from norn._planned import planned


def configuration() -> NoReturn:
    """Planned: the model configuration (VM-A4, norn#14)."""
    planned("VM-A4", "The model configuration", 14)


def resolve_model() -> NoReturn:
    """Planned: resolving NAME@VERSION or a model file to its configuration (VM-A6, norn#29)."""
    planned("VM-A6", "Resolving NAME@VERSION or a model file to its configuration", 29)
