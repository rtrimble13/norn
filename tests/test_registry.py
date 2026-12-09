"""The model hash and the vendored contract: norn's copy of what fafnir owns (A6-1, norn#24;
ADR 0006, ADR 0008 decision 4; CLAUDE.md invariants 15 and 16).

The hash fafnir stores for a model version and the one norn writes into each manifest
must be computed the same way, or every load is refused, or worse, two configurations
share a name. fafnir's example registry carries a hash for each model; norn must
reproduce it exactly.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

import norn
from norn.artifacts.manifest import validate_manifest
from norn.artifacts.registry import (
    canonical_json,
    config_hash,
    manifest_schema,
    model_document,
    registry_schema,
    schema_errors,
    validate_registry,
)
from norn.errors import ExitCode, OutputInvariantError

FIXTURES = Path(__file__).parent / "fixtures"

# The schemas under src/norn/artifacts/schema/ and the examples under tests/fixtures/
# are byte-for-byte copies of rtrimble13/fafnir's doc/schemas/ at d825300 (released in
# fafnir v3.28.0), which are authoritative. Never edit the copies. To refresh after
# fafnir changes one (a new contract_version or registry_version):
#   cp <fafnir>/doc/schemas/forecast-*.schema.json src/norn/artifacts/schema/
#   cp <fafnir>/doc/schemas/examples/forecast-*.example.json tests/fixtures/
# then update these checksums, the code that reads the changed fields, and CHANGELOG.md.
VENDORED_SHA256 = {
    "forecast-manifest.schema.json": (
        "da95107e56af3a55743f3d30203e4c0062d10f8301a39ad06d7fb38785fb32a1"
    ),
    "forecast-registry.schema.json": (
        "cece04b9a5f58a945483ac043c3e7d909d4e37a69cf291e8667e02ea2fd71eed"
    ),
}
EXAMPLE_SHA256 = {
    "forecast-manifest.example.json": (
        "7a6c41439564bcc6824bccd04705acc38282dfe5b9963f4cc401f0b21ae033c4"
    ),
    "forecast-registry.example.json": (
        "6d69bec43a770b26eb1c5987707a0c49cad9e831b03245d79349f30d61670057"
    ),
    "forecast-horizons.example.json": (
        "f7afd3b9035d590ba5592e6155ab06189539cd54f0b0c2e19eb0918de419e64f"
    ),
}
#: The hashes fafnir's example registry states for its two models, and which fafnir's
#: own tests pin from its side.
EXAMPLE_HASHES = {
    ("us_vol_v1", "1"): "51edf18948be4ad0aa821539b6920dca95e7f78781581a9697425138a5924c77",
    ("us_cma_v1", "1"): "d31e67422cfa920f2917791f9a10fd467748d352f5a20dd67c874f6def934fc1",
}


def _load(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    return loaded


@pytest.fixture
def registry() -> dict[str, Any]:
    return _load("forecast-registry.example.json")


@pytest.fixture
def vol_model(registry: dict[str, Any]) -> dict[str, Any]:
    (model,) = [m for m in registry["models"] if m["name"] == "us_vol_v1"]
    return model


@pytest.mark.parametrize("name", sorted(VENDORED_SHA256))
def test_vendored_schemas_are_the_recorded_copies(name: str) -> None:
    data = resources.files("norn.artifacts").joinpath(f"schema/{name}").read_bytes()
    assert hashlib.sha256(data).hexdigest() == VENDORED_SHA256[name]


@pytest.mark.parametrize("name", sorted(EXAMPLE_SHA256))
def test_fafnirs_examples_are_the_recorded_copies(name: str) -> None:
    data = (FIXTURES / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == EXAMPLE_SHA256[name]


def test_fafnirs_example_registry_and_manifest_are_valid(registry: dict[str, Any]) -> None:
    assert schema_errors(registry, registry_schema()) == []
    validate_registry(registry)
    manifest = _load("forecast-manifest.example.json")
    assert schema_errors(manifest, manifest_schema()) == []
    validate_manifest(manifest)


def test_model_hash_reproduces_fafnirs_for_every_example_model(
    registry: dict[str, Any],
) -> None:
    got = {(m["name"], m["version"]): config_hash(m) for m in registry["models"]}
    assert got == EXAMPLE_HASHES
    for m in registry["models"]:
        assert config_hash(m) == m["config_hash"]


def test_the_manifest_example_names_its_model_by_that_hash(vol_model: dict[str, Any]) -> None:
    model = _load("forecast-manifest.example.json")["model"]
    assert (model["name"], model["version"]) == ("us_vol_v1", "1")
    assert model["config_hash"] == config_hash(vol_model)


def test_what_changes_the_hash_and_what_does_not(vol_model: dict[str, Any]) -> None:
    expected = EXAMPLE_HASHES[("us_vol_v1", "1")]
    same = copy.deepcopy(vol_model)
    same.update(version="9", status="draft", config_hash="ignored")
    same["series"].reverse()  # the document orders by position, not by file order
    same["config"]["phi_cap"] = 0.995  # one spelling per number
    same["config"]["fit_window_max"] = 2520.0
    assert config_hash(same) == expected
    dropped_version = copy.deepcopy(vol_model)
    for s in dropped_version["series"]:
        s["definition_version"] = s["definition_version"] or None
    assert config_hash(dropped_version) == expected

    changed = []
    renamed = copy.deepcopy(vol_model)
    renamed["name"] = "us_vol_v2"  # unlike fu's, fafnir's forecast document names the model
    changed.append(renamed)
    dropped = copy.deepcopy(vol_model)
    dropped["series"].pop()  # a changed series set is a different model
    changed.append(dropped)
    recast = copy.deepcopy(vol_model)
    recast["series"][1]["role"] = "benchmark"
    changed.append(recast)
    redefined = copy.deepcopy(vol_model)
    redefined["series"][0]["definition_version"] = "2"
    changed.append(redefined)
    reconfigured = copy.deepcopy(vol_model)
    reconfigured["config"]["blend_delta"] = 0.997
    changed.append(reconfigured)
    restarted = copy.deepcopy(vol_model)
    restarted["start_date"] = "2001-01-03"
    changed.append(restarted)
    hashes = {config_hash(m) for m in changed}
    assert expected not in hashes and len(hashes) == len(changed)


def test_the_document_holds_exactly_what_identifies_the_model(
    vol_model: dict[str, Any],
) -> None:
    doc = model_document(vol_model)
    assert sorted(doc) == ["config", "model_family", "name", "series", "start_date"]
    assert [s["position"] for s in doc["series"]] == [0, 1, 2, 3]
    assert all(
        sorted(s) == ["code", "definition_version", "position", "role"] for s in doc["series"]
    )


def test_canonical_json_has_one_spelling_per_document() -> None:
    assert canonical_json({"b": 5.0, "a": [1.5, True, None, "é"]}) == (
        '{"a":[1.5,true,null,"é"],"b":5}'
    )
    assert canonical_json({"x": 0.1}) == '{"x":0.1}'
    assert canonical_json({"x": -0.0}) == '{"x":0}'
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="canonical JSON"):
            canonical_json({"x": bad})


def test_a_manifest_that_breaks_the_contract_is_refused_naming_where() -> None:
    manifest = _load("forecast-manifest.example.json")
    manifest["contract_version"] = 2
    manifest["run_id"] = "not-a-uuid"
    del manifest["limitations"]
    with pytest.raises(OutputInvariantError) as caught:
        validate_manifest(manifest)
    assert caught.value.exit_code == ExitCode.OUTPUT_INVALID
    message = str(caught.value)
    for where in ("contract_version", "run_id", "limitations"):
        assert where in message


def test_a_registry_that_breaks_the_contract_is_refused(registry: dict[str, Any]) -> None:
    registry["models"][0]["config_hash"] = "ABC"
    with pytest.raises(OutputInvariantError, match="models/0/config_hash"):
        validate_registry(registry)


def test_no_other_module_computes_a_model_hash() -> None:
    """Invariant 16: the hash, its document and its canonical text are defined once."""
    root = Path(norn.__file__).parent
    defined: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "config_hash",
                "model_document",
                "canonical_json",
                "_canonical_value",
            ):
                defined.setdefault(node.name, []).append(str(path.relative_to(root)))
    assert defined == {
        name: ["artifacts/registry.py"]
        for name in ("config_hash", "model_document", "canonical_json", "_canonical_value")
    }
