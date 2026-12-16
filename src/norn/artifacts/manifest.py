"""The run manifest, against fafnir's vendored contract (ADR 0006 decision 8).

``schema/forecast-manifest.schema.json`` is a byte-for-byte copy of fafnir's
``doc/schemas/forecast-manifest.schema.json`` (contract version 1). The manifest is
built from a :class:`RunInfo` (what the run was), the files the writer wrote, and the
run's :class:`Counts`; it is validated against the contract before it is written, and a
manifest the contract rejects is refused (exit 4).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import re
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any, Literal

import norn
from norn.artifacts.registry import _refuse_if_invalid, canonical_json, manifest_schema
from norn.errors import InputError, OutputInvariantError

CONTRACT_VERSION = 1

RunType = Literal["daily", "backfill", "research"]
RUN_TYPES: tuple[RunType, ...] = ("daily", "backfill", "research")


def validate_manifest(manifest: Any) -> None:
    """Refuse (exit 4) a manifest that fafnir's contract rejects, naming each error."""
    _refuse_if_invalid(manifest, manifest_schema(), "run manifest")


def provenance(run_type: RunType) -> str:
    """``live`` for a daily run, ``backfilled`` otherwise (ADR 0006 decision 10). Whether
    a late daily run still counts as live is fafnir's loader's rule, never norn's clock."""
    if run_type not in RUN_TYPES:
        raise ValueError(f"run type {run_type!r} is not one of {RUN_TYPES}")
    return "live" if run_type == "daily" else "backfilled"


def git_commit(allow_dirty: bool = False) -> str:
    """The full commit of the code that runs (CLAUDE.md, invariant 6).

    Read from ``NORN_GIT_SHA`` where norn is installed without a checkout (a 40-character
    lower-case commit), else from the checkout norn runs from. A checkout with
    uncommitted changes to tracked files is refused (exit 3) unless ``allow_dirty``: its
    commit would not describe the code that ran.
    """
    env = os.environ.get("NORN_GIT_SHA", "").strip()
    if env:
        if not re.fullmatch(r"[0-9a-f]{40}", env):
            raise InputError("NORN_GIT_SHA must be a full 40-character lower-case commit")
        return env
    here = os.path.dirname(os.path.abspath(norn.__file__))
    try:
        sha = subprocess.run(
            ["git", "-C", here, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", here, "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise InputError(
            "cannot tell which commit norn is running: install from a git checkout or set "
            "NORN_GIT_SHA"
        ) from exc
    if dirty and not allow_dirty:
        raise InputError(
            "norn's checkout has uncommitted changes, so its commit does not describe the "
            "code that would run; commit them, or pass --allow-dirty for a research run"
        )
    return sha


def code_block(git_sha: str) -> dict[str, str]:
    """The code a run ran: norn's version and commit, and the versions of ``arch``,
    NumPy and SciPy installed (ADR 0006 decision 8)."""
    if not re.fullmatch(r"[0-9a-f]{7,40}", git_sha):
        raise ValueError(f"{git_sha!r} is not a git commit")
    return {
        "norn_version": norn.__version__,
        "norn_git_sha": git_sha,
        "arch_version": importlib.metadata.version("arch"),
        "numpy_version": importlib.metadata.version("numpy"),
        "scipy_version": importlib.metadata.version("scipy"),
    }


def diagnostics_block(config: Mapping[str, Any]) -> dict[str, Any]:
    """The diagnostics configuration and its hash, by the model hash's rule (ADR 0007)."""
    text = canonical_json(config)
    return {"config": dict(config), "config_hash": hashlib.sha256(text.encode()).hexdigest()}


@dataclass(frozen=True)
class ModelRef:
    """A model version as the manifest names it: never by fafnir's id (invariant 16)."""

    name: str
    version: str
    model_family: str
    config_hash: str

    def block(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version,
            "model_family": self.model_family,
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class FlagBit:
    """The meaning of one bit of a file's ``flags`` columns."""

    bit: int
    name: str
    meaning: str


@dataclass(frozen=True)
class Limitation:
    """A known limitation that applies to the run's numbers."""

    code: str
    text: str


@dataclass(frozen=True)
class Counts:
    """The counts the loader checks (fafnir ADR 0039 §2).

    ``universe``: the fewest and most securities covered on an origin. ``refused``:
    values left null, by reason. ``fallback``: state values served by the fallback
    rule, by reason (one per security, origin and series). ``pending``: targets
    pending, by reason. ``nonconverged``: fits whose optimizer did not converge.
    ``input_dq_rows``: rows flagged ``input_dq``, over every file. ``fits``: fits made,
    accepted or not. The writer checks every count but ``refused`` against the rows it
    writes; a refused value has no row to count.
    """

    universe: tuple[int, int]
    refused: Mapping[str, int] = field(default_factory=dict)
    fallback: Mapping[str, int] = field(default_factory=dict)
    pending: Mapping[str, int] = field(default_factory=dict)
    nonconverged: int = 0
    input_dq_rows: int = 0
    fits: int = 0

    def block(self) -> dict[str, Any]:
        return {
            "universe": {"min": self.universe[0], "max": self.universe[1]},
            "refused": dict(sorted(self.refused.items())),
            "fallback": dict(sorted(self.fallback.items())),
            "pending": dict(sorted(self.pending.items())),
            "nonconverged": self.nonconverged,
            "input_dq_rows": self.input_dq_rows,
            "fits": self.fits,
        }


#: What a score run is for: the forecasts that matured, or targets left pending whose
#: delisting return is now loaded (fafnir ADR 0040 §8).
PURPOSES = ("score", "rescore_pending")


@dataclass(frozen=True)
class RunInfo:
    """Everything a manifest says about a run apart from its files and counts."""

    run_id: str
    run_type: RunType
    model: ModelRef | None
    origins: tuple[date, ...]
    code: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    started_at: datetime
    finished_at: datetime
    host: str
    inputs: Sequence[Mapping[str, Any]]
    flag_bits: Sequence[FlagBit] = ()
    limitations: Sequence[Limitation] = ()
    #: A score run's purpose (``score`` or ``rescore_pending``); None for a compute run
    #: (forecast contract 1, amendment of 2026-12-16).
    purpose: str | None = None

    def __post_init__(self) -> None:
        if self.purpose not in (None, *PURPOSES):
            raise ValueError(f"a run's purpose is one of {PURPOSES} or none: {self.purpose!r}")
        if str(uuid.UUID(self.run_id)) != self.run_id:
            raise ValueError(f"run id {self.run_id!r} is not a UUID in canonical form")
        provenance(self.run_type)
        if not self.origins:
            raise ValueError("a run has at least one origin")
        if list(self.origins) != sorted(set(self.origins)):
            raise ValueError("a run's origins are distinct and ascending")
        for when, name in ((self.started_at, "started_at"), (self.finished_at, "finished_at")):
            if when.tzinfo is None or when.utcoffset() is None:
                raise ValueError(f"{name} must be timezone-aware")
        if self.finished_at < self.started_at:
            raise ValueError("a run finishes after it starts")
        bits = [b.bit for b in self.flag_bits]
        if len(set(bits)) != len(bits) or any(not 0 <= b < 31 for b in bits):
            raise ValueError(f"flag bits {bits} must be distinct, from 0 to 30")

    @property
    def declared_bits(self) -> int:
        return sum(1 << b.bit for b in self.flag_bits)


def _instant(when: datetime) -> str:
    return when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_manifest(
    run: RunInfo, outputs: Sequence[Mapping[str, Any]], counts: Counts
) -> dict[str, Any]:
    """The run's manifest, validated against the contract (exit 4 if it does not hold)."""
    if not outputs:
        raise OutputInvariantError(f"run {run.run_id}: an artifact with no files")
    manifest = {
        "contract_version": CONTRACT_VERSION,
        "run_id": run.run_id,
        "run_type": run.run_type,
        "provenance": provenance(run.run_type),
        "model": None if run.model is None else run.model.block(),
        "origins": {
            "date_from": run.origins[0].isoformat(),
            "date_to": run.origins[-1].isoformat(),
            "dates": [d.isoformat() for d in run.origins],
        },
        "code": dict(run.code),
        "diagnostics": diagnostics_block(run.diagnostics),
        "started_at": _instant(run.started_at),
        "finished_at": _instant(run.finished_at),
        "host": run.host,
        "inputs": [dict(i) for i in run.inputs],
        "outputs": [dict(o) for o in outputs],
        "counts": counts.block(),
        "flag_bits": [
            {"bit": b.bit, "name": b.name, "meaning": b.meaning}
            for b in sorted(run.flag_bits, key=lambda b: b.bit)
        ],
        "limitations": [{"code": x.code, "text": x.text} for x in run.limitations],
    }
    if run.purpose is not None:
        manifest["purpose"] = run.purpose
    validate_manifest(manifest)
    return manifest
