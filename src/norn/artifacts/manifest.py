"""The run manifest, against fafnir's vendored contract (ADR 0006).

``schema/forecast-manifest.schema.json`` is a byte-for-byte copy of fafnir's
``doc/schemas/forecast-manifest.schema.json`` (contract version 1). Building a run's
manifest is A6-2 (norn#25).
"""

from __future__ import annotations

from typing import Any, NoReturn

from norn._planned import planned
from norn.artifacts.registry import _refuse_if_invalid, manifest_schema


def validate_manifest(manifest: Any) -> None:
    """Refuse (exit 4) a manifest that fafnir's contract rejects, naming each error."""
    _refuse_if_invalid(manifest, manifest_schema(), "run manifest")


def build_manifest() -> NoReturn:
    """Planned: building a run's manifest (VM-A6, norn#25)."""
    planned("VM-A6", "Building a run's manifest", 25)
