"""Unbuilt functionality raises, naming its milestone. Nothing returns a default.

CLAUDE.md, invariants 4, 11 and 13: a stub that returned a plausible value would
surface later as a wrong number, and the layout's import rules hold from the start.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from pathlib import Path

import pytest

import norn

ROOT = Path(norn.__file__).parent

#: The module layout of CLAUDE.md ("Where things go"), every module planned until built.
STUB_MODULES = [
    "norn.returns",
    "norn.cma",
    "norn.covariance",
    "norn.reproduce",
    "norn.evaluation.generic",
    "norn.evaluation.model",
]


def _public_functions(module_name: str) -> list[tuple[str, object]]:
    module = importlib.import_module(module_name)
    return [
        (name, fn)
        for name, fn in inspect.getmembers(module, inspect.isfunction)
        if fn.__module__ == module_name and not name.startswith("_")
    ]


@pytest.mark.parametrize("module_name", STUB_MODULES)
def test_every_planned_function_raises_naming_its_milestone(module_name: str) -> None:
    functions = _public_functions(module_name)
    assert functions, f"{module_name} declares nothing"
    for name, fn in functions:
        with pytest.raises(NotImplementedError, match=r"milestone VM-[ABC]\d+ \(norn#\d+"):
            fn()  # type: ignore[operator]
        assert re.search(r"VM-[ABC]\d+, norn#\d+", fn.__doc__ or ""), name


def test_the_backfill_is_planned_for_a6_4() -> None:
    from norn.run import backfill

    with pytest.raises(NotImplementedError, match=r"milestone VM-A6 \(norn#27"):
        backfill()


def test_generic_evaluation_layer_imports_nothing_from_norn() -> None:
    """ADR 0007: norn.evaluation.generic can be lifted out as its own package."""
    import norn.evaluation.generic as generic

    tree = ast.parse(Path(generic.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == "norn" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "norn" and node.level == 0


REPO = ROOT.parents[1]
WAREHOUSE = {"duk", "fafnir", "psycopg", "psycopg2", "sqlalchemy"}


def _imports(tree: ast.AST) -> list[tuple[ast.AST, str]]:
    found: list[tuple[ast.AST, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.append((node, node.module or ""))
    return found


def test_only_norn_data_imports_duk() -> None:
    """ADR 0006: the warehouse is read through duk, and only in norn.data.

    The package, the scripts and the tests are all held to it: the golden fixture's
    generator writes files and the tests fake duk in sys.modules, so neither imports it.
    """
    paths = [
        *ROOT.rglob("*.py"),
        *(REPO / "scripts").rglob("*.py"),
        *(REPO / "tests").rglob("*.py"),
    ]
    assert len(paths) > 20
    for path in paths:
        if path == ROOT / "data.py":
            continue
        for _, name in _imports(ast.parse(path.read_text())):
            assert name.split(".")[0] not in WAREHOUSE, (path, name)


def test_norn_data_imports_duk_only_when_reading() -> None:
    """norn.data imports duk inside DukSource, so norn imports on a host without it."""
    tree = ast.parse((ROOT / "data.py").read_text())
    top_level = {id(node) for node in tree.body}
    warehouse = [(n, name) for n, name in _imports(tree) if name.split(".")[0] in WAREHOUSE]
    assert warehouse, "norn.data reads nothing through duk"
    for node, name in warehouse:
        assert id(node) not in top_level, name


def test_unbuilt_universe_inputs_still_raise() -> None:
    """The universe is built (VM-A4); the pending-input exclusion waits on VM-A8."""
    from norn.universe import pending_inputs

    with pytest.raises(NotImplementedError, match=r"milestone VM-A8 \(norn#\d+"):
        pending_inputs()


def test_unbuilt_realized_targets_still_raise() -> None:
    """The realized estimates are built (VM-A4); the targets wait on VM-A8."""
    from norn.realized import realized_targets

    with pytest.raises(NotImplementedError, match=r"milestone VM-A8 \(norn#\d+"):
        realized_targets()


def test_unbuilt_target_aggregate_still_raises() -> None:
    """The input aggregates are built (VM-A4); the target aggregate waits on VM-A8."""
    from norn.aggregates import target_aggregate

    with pytest.raises(NotImplementedError, match=r"milestone VM-A8 \(norn#\d+"):
        target_aggregate()


def test_unbuilt_artifact_functions_still_raise() -> None:
    """The contract, the model hash (A6-1), the writer and the manifest (A6-2) and the
    registry file (A6-6) are built; the covariance's file layout waits on VM-A5."""
    from norn.artifacts.datasets import fixed_schema

    with pytest.raises(NotImplementedError, match=r"milestone VM-A5 \(norn#22"):
        fixed_schema("asset_class_covariance")


def test_unbuilt_lifecycle_commands_still_raise() -> None:
    """The series library and model files are built (A6-6); the lifecycle is A6-7's."""
    from norn import library

    for fn in (library.add_series, library.retire_series, library.new_model, library.publish_model):
        with pytest.raises(NotImplementedError, match=r"milestone VM-A6 \(norn#30"):
            fn()


@pytest.mark.parametrize(("spec", "issue"), [("us_ret_v1@1", 19), ("us_cma_v1@1", 21)])
def test_unbuilt_model_names_still_raise(spec: str, issue: int) -> None:
    """ADR 0008's return and CMA models wait on VM-A5: no stand-in configuration."""
    from norn.model import resolve_model

    with pytest.raises(NotImplementedError, match=rf"milestone VM-A5 \(norn#{issue}"):
        resolve_model(spec)
