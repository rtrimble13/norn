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
    "norn.data",
    "norn.model",
    "norn.universe",
    "norn.realized",
    "norn.volatility.ewma",
    "norn.volatility.garch",
    "norn.volatility.har",
    "norn.returns",
    "norn.cma",
    "norn.covariance",
    "norn.walkforward",
    "norn.aggregates",
    "norn.run",
    "norn.state",
    "norn.reproduce",
    "norn.library",
    "norn.artifacts.writer",
    "norn.artifacts.manifest",
    "norn.artifacts.registry",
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


def test_generic_evaluation_layer_imports_nothing_from_norn() -> None:
    """ADR 0007: norn.evaluation.generic can be lifted out as its own package."""
    import norn.evaluation.generic as generic

    tree = ast.parse(Path(generic.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == "norn" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "norn" and node.level == 0


def test_only_norn_data_imports_duk() -> None:
    """ADR 0006: the warehouse is read through duk, and only in norn.data."""
    for path in ROOT.rglob("*.py"):
        if path == ROOT / "data.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert name.split(".")[0] not in {"duk", "fafnir", "psycopg"}, (path, name)
