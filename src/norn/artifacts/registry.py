"""The model document and its hash: how a model version is identified to fafnir (ADR 0008
decision 4; fafnir ADR 0039 §7).

``config_hash`` goes into every run manifest and into the registry file norn exports;
fafnir's loader refuses a run whose hash is not the one it stored. Both sides must
compute it the same way, so the rule is fafnir's (``fafnir.forecast.registry``:
``canonical_json``, ``model_document``, ``config_hash``) and this module reproduces it.
A test pins the hash of every model in fafnir's example registry.

This is the only place norn computes the hash of a model (CLAUDE.md, invariant 16).

The registry file's JSON Schema, ``schema/forecast-registry.schema.json``, is a
byte-for-byte copy of fafnir's ``doc/schemas/forecast-registry.schema.json``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Mapping
from functools import cache
from importlib import resources
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from norn.errors import OutputInvariantError


def _canonical_value(value: Any) -> Any:
    """One spelling per number: a float with an integral value becomes an int.

    ``5.0`` and ``5`` are the same number and must hash the same, whatever wrote the
    file (JSONB, a YAML reader, another language's JSON writer). Other floats are left
    for ``json`` to write in their shortest round-trip form. Booleans are not numbers.
    This mirrors ``fafnir.forecast.registry`` exactly.
    """
    if isinstance(value, Mapping):
        return {key: _canonical_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, bool) or not isinstance(value, float):
        return value
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError("NaN and infinities have no canonical JSON form")
    return int(value) if value.is_integer() else value


def canonical_json(value: Any) -> str:
    """``value`` as the one JSON text a hash is taken over.

    Object keys sorted, ``,`` and ``:`` as separators with no whitespace, non-ASCII
    characters written as themselves, a number with an integral value written as an
    integer (``5.0`` as ``5``) and any other number in its shortest round-trip form.
    NaN and the infinities are refused with ``ValueError``.
    """
    return json.dumps(
        _canonical_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def model_document(model: Mapping[str, Any]) -> dict[str, Any]:
    """Everything that identifies a model version's outputs, and nothing else.

    Exactly five keys: ``name``, ``model_family``, ``start_date`` (``YYYY-MM-DD``),
    ``config`` and ``series``. The series are in ``position`` order, each with exactly
    ``code``, ``role``, ``position`` and ``definition_version`` (the empty string when
    absent or null). The version label and the status are left out: neither changes a
    number. A changed series list is a changed document and a changed hash.
    """
    return {
        "name": model["name"],
        "model_family": model["model_family"],
        "start_date": model["start_date"],
        "config": model["config"],
        "series": [
            {
                "code": s["code"],
                "role": s["role"],
                "position": s["position"],
                "definition_version": s.get("definition_version") or "",
            }
            for s in sorted(model["series"], key=lambda s: s["position"])
        ],
    }


def config_hash(model: Mapping[str, Any]) -> str:
    """sha256 of :func:`canonical_json` of :func:`model_document`, UTF-8, lower-case
    hex: the hash fafnir stores for the model version and checks on every load."""
    text = canonical_json(model_document(model))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@cache
def _schema(name: str) -> dict[str, Any]:
    text = resources.files("norn.artifacts").joinpath(f"schema/{name}").read_text("utf-8")
    loaded: dict[str, Any] = json.loads(text)
    Draft202012Validator.check_schema(loaded)
    return loaded


def registry_schema() -> dict[str, Any]:
    """fafnir's registry file schema, the vendored copy."""
    return _schema("forecast-registry.schema.json")


def manifest_schema() -> dict[str, Any]:
    """fafnir's run manifest schema (contract version 1), the vendored copy."""
    return _schema("forecast-manifest.schema.json")


def schema_errors(document: Any, schema: Mapping[str, Any]) -> list[str]:
    """Every way ``document`` breaks ``schema``, as ``path: message``, in a stable
    order; empty when it conforms. Formats (``uuid``, ``date``) are checked too."""
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    found = []
    for error in validator.iter_errors(document):
        path = "/".join(str(p) for p in error.absolute_path) or "(document)"
        found.append(f"{path}: {error.message}")
    return sorted(found)


def validate_registry(document: Any) -> None:
    """Refuse (exit 4) a registry file norn would write that fafnir's schema rejects."""
    _refuse_if_invalid(document, registry_schema(), "registry file")


def _refuse_if_invalid(document: Any, schema: Mapping[str, Any], what: str) -> None:
    errors = schema_errors(document, schema)
    if errors:
        shown = "; ".join(errors[:5])
        more = f" (and {len(errors) - 5} more)" if len(errors) > 5 else ""
        raise OutputInvariantError(
            f"the {what} does not conform to fafnir's contract: {shown}{more}",
            errors=errors,
        )


def registry_rule_errors(document: Mapping[str, Any], stored: Collection[str] = ()) -> list[str]:
    """The rules a registry file must meet that the schema cannot state, as fafnir's
    registry sync enforces them (the schema's description): codes unique; horizons
    ascending, stored horizons among them; a model's series positions exactly 0 to n-1;
    every series a model names in the file; every benchmark a series in the file or one
    of ``stored``, the series a file that names no model may take as already stored
    (A6-7); aggregate and asset-class codes unique, and every proxy aggregate in the
    file; and each model's ``config_hash`` the hash of its document. Empty when it
    meets them."""
    problems: list[str] = []
    series = list(document.get("series") or [])
    codes = [s["code"] for s in series]
    if len(set(codes)) != len(codes):
        problems.append("a series code appears twice")
    known = set(codes)
    referable = known | set(stored)
    for s in series:
        horizons = list(s.get("horizons") or [])
        if horizons != sorted(set(horizons)):
            problems.append(f"{s['code']}: horizons must be ascending and distinct")
        stored = list(s.get("stored_horizons") or [])
        if stored != sorted(set(stored)) or not set(stored) <= set(horizons):
            problems.append(f"{s['code']}: stored_horizons must be ascending, among horizons")
        if s.get("benchmark") is not None and s["benchmark"] not in referable:
            problems.append(f"{s['code']}: its benchmark {s['benchmark']} is not in the file")
    aggregates = [a["code"] for a in document.get("aggregates") or []]
    if len(set(aggregates)) != len(aggregates):
        problems.append("an aggregate code appears twice")
    classes = list(document.get("asset_classes") or [])
    if len({c["code"] for c in classes}) != len(classes):
        problems.append("an asset class code appears twice")
    for c in classes:
        proxy = c.get("proxy_aggregate")
        if proxy is not None and proxy not in aggregates:
            problems.append(f"{c['code']}: its proxy aggregate {proxy} is not in the file")
    for m in document.get("models") or []:
        spec = f"{m['name']}@{m['version']}"
        positions = sorted(s["position"] for s in m["series"])
        if positions != list(range(len(m["series"]))):
            problems.append(f"{spec}: series positions must be exactly 0 to n-1")
        missing = sorted({s["code"] for s in m["series"]} - known)
        if missing:
            problems.append(f"{spec}: names series {missing} the file does not define")
        if config_hash(m) != m["config_hash"]:
            problems.append(f"{spec}: config_hash is not the hash of its document")
    return problems
