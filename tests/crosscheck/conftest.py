"""The arima-garch cross-check (ADR 0002 decision 6; test strategy, test 2; A4-13).

`ag` is the binary named by ``NORN_AG``. It must report the version pinned in
``arima-garch.pin``: any other `ag` is a failure, never a skip, because a cross-check
against the wrong reference would pass without checking anything.

Without ``NORN_AG``, the tests that need `ag` are skipped with the reason shown, and
only in a plain test run (`make test`, CI's test job). `make crosscheck` sets
``NORN_CROSSCHECK=required``, and there a missing `ag` fails. The tests that need no
`ag` (layer 1 against `arch`, the series' regeneration) always run.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from xc import Ag, pin

#: Layer 2's results, one row per series and definition, printed after the run so a
#: shortfall is reported by series even when every test passes (ADR 0002).
LAYER2_ROWS: list[tuple[str, str, float, float, float]] = []


@pytest.fixture(scope="session")
def ag() -> Ag:
    path = os.environ.get("NORN_AG", "")
    if not path:
        message = (
            "NORN_AG is not set: the arima-garch cross-check needs `ag` at "
            f"{pin()['tag']}; run `make crosscheck`, which builds it"
        )
        if os.environ.get("NORN_CROSSCHECK") == "required":
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    if not (Path(path).is_file() and os.access(path, os.X_OK)):
        pytest.fail(f"NORN_AG={path!r} is not an executable file", pytrace=False)
    binary = Ag(path)
    expected = pin()["tag"].removeprefix("v")
    if (found := binary.version()) != expected:
        pytest.fail(
            f"NORN_AG={path!r} is ag {found}; the cross-check is pinned to {expected} "
            "(tests/crosscheck/arima-garch.pin)",
            pytrace=False,
        )
    return binary


@pytest.fixture(scope="session")
def layer2_rows() -> Iterator[list[tuple[str, str, float, float, float]]]:
    yield LAYER2_ROWS


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not LAYER2_ROWS:
        return
    tr = terminalreporter
    tr.section("arima-garch cross-check, layer 2: log-likelihood by series")
    tr.write_line(f"{'series':<22}{'definition':<14}{'own fit':>18}{'other fit':>18}{'margin':>14}")
    for name, definition, own, other, margin in sorted(LAYER2_ROWS):
        tr.write_line(f"{name:<22}{definition:<14}{own:>18.6f}{other:>18.6f}{margin:>+14.3e}")
    tr.write_line("margin: own fit minus other fit, under the definition named; nats")
