"""The version gate and the bump (ADR 0001), as pure functions and on a first release."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load("check_version")
release = _load("release")

CHANGELOG = "# Changelog\n\n## [Unreleased]\n\n## [0.2.0] - 2026-12-02\n\n- A thing.\n"


def test_the_gate_reads_norns_version_file() -> None:
    assert gate.VERSION_FILE == "src/norn/__init__.py"
    assert release.VERSION_FILE.relative_to(SCRIPTS.parent).as_posix() == gate.VERSION_FILE


def test_docs_only_change_needs_no_bump() -> None:
    assert gate.check("0.1.0", "0.1.0", ["docs/x.md", "tests/test_x.py"], "") == []


def test_shipped_change_without_a_bump_fails() -> None:
    failures = gate.check("0.1.0", "0.1.0", ["src/norn/cli.py"], CHANGELOG)
    assert len(failures) == 1 and failures[0].startswith("rule 2")


def test_bump_with_a_dated_changelog_section_passes() -> None:
    assert gate.check("0.1.0", "0.2.0", ["src/norn/cli.py", "pyproject.toml"], CHANGELOG) == []


def test_version_never_goes_down() -> None:
    assert gate.check("0.3.0", "0.2.0", [], CHANGELOG)[0].startswith("rule 1")


@pytest.mark.parametrize(
    "changelog",
    [
        "",
        "## [Unreleased]\n\n- pending\n",
        "## [Unreleased]\n\n## [0.2.0]\n\n- undated\n",
        "## [Unreleased]\n\n## [0.2.0] - 2026-12-02\n\n## [0.1.0] - 2026-11-01\n\n- old\n",
    ],
)
def test_a_raised_version_needs_its_changelog_section(changelog: str) -> None:
    failures = gate.check("0.1.0", "0.2.0", ["src/norn/cli.py"], changelog)
    assert len(failures) == 1 and failures[0].startswith("rule 3")


def test_first_release_passes_with_no_base_version() -> None:
    assert gate.check(None, "0.2.0", ["src/norn/__init__.py"], CHANGELOG) == []


def test_first_release_still_needs_its_changelog_section() -> None:
    failures = gate.check(None, "0.1.0", ["src/norn/__init__.py"], "## [Unreleased]\n\n- x\n")
    assert len(failures) == 1 and failures[0].startswith("rule 3")


def test_the_gate_on_a_base_with_no_version_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """norn's main before 0.1.0 holds no src/norn/__init__.py: the gate treats it as no
    version, passes a dated first release, and fails one whose section is undated."""
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, env=env, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    (tmp_path / "LICENSE").write_text("MIT\n")
    git("add", ".")
    git("commit", "-q", "-m", "Initial commit")
    git("branch", "base")
    (tmp_path / "src" / "norn").mkdir(parents=True)
    (tmp_path / "src" / "norn" / "__init__.py").write_text('__version__ = "0.1.0"\n')
    (tmp_path / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] - 2026-12-06\n\n- The scaffold.\n"
    )
    git("add", ".")
    git("commit", "-q", "-m", "feat: the scaffold")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_EVENT_PATH", raising=False)

    assert gate.main(["--base", "base"]) == 0
    assert "no release -> 0.1.0" in capsys.readouterr().out

    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n\n## [Unreleased]\n\n- The scaffold.\n")
    assert gate.main(["--base", "base"]) == 1
    assert "rule 3" in capsys.readouterr().err


def test_bump_counts_from_main() -> None:
    assert release.bumped("0.1.0", "patch") == "0.1.1"
    assert release.bumped("0.1.4", "minor") == "0.2.0"
    assert release.bumped("0.9.4", "major") == "1.0.0"
    assert release.bumped(None, "0.1.0") == "0.1.0"


def test_the_first_bump_must_name_its_version() -> None:
    with pytest.raises(SystemExit, match="no version to count from"):
        release.bumped(None, "minor")


def test_bump_moves_unreleased_into_a_dated_section_and_is_repeatable() -> None:
    before = "# Changelog\n\n## [Unreleased]\n\n- New.\n\n## [0.1.0] - 2026-11-01\n\n- Old.\n"
    once = release.release_changelog(before, "0.2.0", "2026-12-02")
    assert gate.changelog_problem(once, "0.2.0") is None
    assert "## [0.1.0] - 2026-11-01" in once and release.notes(once, "0.2.0") == "- New."
    again = release.release_changelog(once, "0.2.0", "2026-12-03")
    assert "## [0.2.0] - 2026-12-03" in again and again.count("- New.") == 1
