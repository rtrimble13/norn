"""The CLI's interface: the version, the JSON envelope and the exit-code table (ADR 0009).

The JSON shape and the exit codes are read by fafnir's ``scripts/forecast_update.sh``
(CLAUDE.md, invariant 14): a change to either is a breaking change.
"""

from __future__ import annotations

import json
import subprocess
import sys
from importlib import metadata

import pytest

import norn
from norn.cli import PLANNED_COMMANDS, build_parser, main
from norn.errors import ExitCode

#: ADR 0009, decision 1: every command norn has.
ADR_0009_COMMANDS = {
    "compute",
    "backfill",
    "score",
    "diagnose",
    "run reproduce",
    "series add",
    "series retire",
    "model new",
    "model publish",
    "registry export",
}


def test_exit_code_table_is_the_documented_one() -> None:
    assert {c.name: int(c) for c in ExitCode} == {
        "OK": 0,
        "ERROR": 1,
        "USAGE": 2,
        "INPUT": 3,
        "OUTPUT_INVALID": 4,
        "THRESHOLD": 5,
        "REPRODUCTION_MISMATCH": 6,
    }


def test_source_metadata_and_installed_command_agree_on_the_version() -> None:
    assert metadata.version("norn") == norn.__version__
    out = subprocess.run(
        [sys.executable, "-m", "norn.cli", "--version"], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == norn.__version__


#: The commands built so far; the rest of ADR 0009's are planned.
BUILT_COMMANDS = {
    "registry export",
    "compute",
    "backfill",
    "run reproduce",
    "series add",
    "series retire",
    "model new",
    "model publish",
}


def _commands(parser: object) -> set[str]:
    import argparse

    found: set[str] = set()
    for action in getattr(parser, "_actions", []):
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                inner = _commands(sub)
                found |= {f"{name} {c}" for c in inner} if inner else {name}
    return found


def test_every_command_of_adr_0009_exists() -> None:
    assert _commands(build_parser()) == ADR_0009_COMMANDS
    planned = {" ".join(path) for path, *_ in PLANNED_COMMANDS}
    assert planned == ADR_0009_COMMANDS - BUILT_COMMANDS


@pytest.mark.parametrize(
    "path,milestone,issue",
    [(p, m, i) for p, m, i, _ in PLANNED_COMMANDS],
    ids=[" ".join(p) for p, *_ in PLANNED_COMMANDS],
)
def test_an_unbuilt_command_prints_the_envelope_names_its_milestone_and_exits_1(
    path: tuple[str, ...], milestone: str, issue: int, capsys: pytest.CaptureFixture[str]
) -> None:
    # Flags a built command will take are accepted, so the answer is "not built".
    assert main(["--format", "json", *path, "--dry-run", "--anything", "x"]) == ExitCode.ERROR
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert len(lines) == 1, "exactly one JSON object on stdout"
    payload = json.loads(lines[0])
    assert set(payload) == {"command", "norn_version", "status", "error"}
    assert payload["command"] == " ".join(path)
    assert payload["norn_version"] == norn.__version__
    assert payload["status"] == "error"
    assert payload["error"]["code"] == "not_implemented"
    assert f"milestone {milestone} (norn#{issue}" in payload["error"]["message"]
    assert captured.err == ""


def test_text_mode_reports_an_unbuilt_command_on_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["score"]) == ExitCode.ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("norn: error: norn score is not built yet")


@pytest.mark.parametrize("argv", [["no-such-command"], [], ["model"], ["--format", "yaml"]])
def test_usage_error_exits_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == ExitCode.USAGE
