#!/usr/bin/env python3
"""Fail a pull request that changes what ships and keeps the version.

Every version that reaches main is a release (ADR 0001; copied from fu, after fafnir
ADR 0022 and portable ADR 0049): on each push to main,
``.github/workflows/release.yml`` publishes ``v<__version__>`` when it has no GitHub
release yet. So the pull request is where the number is chosen, and this gate holds it
to three rules, against the branch the pull request merges into:

1. The version is ``X.Y.Z`` and never goes down.
2. A change to what an install runs -- ``src/`` or ``pyproject.toml`` -- raises it.
3. A version that rises has its own section in ``CHANGELOG.md``,
   ``## [X.Y.Z] - YYYY-MM-DD``, first after ``## [Unreleased]``, and not empty: it is
   the text of the GitHub release.

A base with no version file (the repository before its first release) counts as
having no version, so the first one passes rule 1 and must still meet rule 3.

In CI it reads the base commit from the ``pull_request`` event (``GITHUB_EVENT_PATH``).
Locally, pass it:

    python scripts/check_version.py --base origin/main

Stdlib only, so it runs before anything is installed. Exit status is 1 when the gate
fails, with a message that says which rule and what to run (``make bump``).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

VERSION_FILE = "src/norn/__init__.py"
VERSION_LINE = re.compile(r'^__version__ = "([^"]*)"$', re.MULTILINE)
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
CHANGELOG = "CHANGELOG.md"

#: What an install of norn runs: a change here is a release.
SHIPS = ("src/",)
SHIPS_FILES = ("pyproject.toml",)

SECTION = re.compile(r"^## \[(?P<name>[^\]]+)\](?P<rest>.*)$", re.MULTILINE)
DATED = re.compile(r"^ - \d{4}-\d{2}-\d{2}$")

Version = tuple[int, int, int]


def ships(path: str) -> bool:
    """Whether a change to ``path`` changes what an install of norn runs."""
    if "/__pycache__/" in path:
        return False
    return path in SHIPS_FILES or path.startswith(SHIPS)


def parse(version: str) -> Version:
    major, minor, patch = (int(part) for part in version.split("."))
    return major, minor, patch


def read_version(text: str) -> str | None:
    match = VERSION_LINE.search(text)
    return match.group(1) if match else None


def changelog_problem(changelog: str, version: str) -> str | None:
    """Why ``changelog`` does not carry a release section for ``version``, or None."""
    sections = list(SECTION.finditer(changelog))
    names = [s.group("name") for s in sections]
    if not names or names[0] != "Unreleased":
        return f"{CHANGELOG} must open with a '## [Unreleased]' section"
    if len(sections) < 2 or names[1] != version:
        return f"the first section after [Unreleased] in {CHANGELOG} must be '## [{version}]'"
    release = sections[1]
    if not DATED.match(release.group("rest")):
        return f"the section must be dated: '## [{version}] - YYYY-MM-DD'"
    end = sections[2].start() if len(sections) > 2 else len(changelog)
    if not changelog[release.end() : end].strip():
        return f"the [{version}] section of {CHANGELOG} is empty; it is the release's text"
    return None


def check(
    base_version: str | None, head_version: str | None, changed: list[str], changelog: str
) -> list[str]:
    """The gate as a pure function: every rule broken, as messages. Empty means pass."""
    if head_version is None or not SEMVER.match(head_version):
        return [f'rule 1: {VERSION_FILE} must carry __version__ = "X.Y.Z"; found {head_version!r}']
    if base_version is not None and not SEMVER.match(base_version):
        base_version = None
    failures: list[str] = []
    rose = base_version is None or parse(head_version) > parse(base_version)
    if base_version is not None and parse(head_version) < parse(base_version):
        failures.append(f"rule 1: the version went down, {base_version} -> {head_version}")
    shipped = sorted(p for p in changed if ships(p))
    if shipped and not rose:
        shown = ", ".join(shipped[:5]) + (" ..." if len(shipped) > 5 else "")
        failures.append(
            f"rule 2: what ships changed ({shown}) and the version is still {head_version}. "
            "Run: make bump BUMP=patch|minor|major"
        )
    if rose:
        problem = changelog_problem(changelog, head_version)
        if problem:
            failures.append(f"rule 3: {problem}. `make bump` writes it from [Unreleased].")
    return failures


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def base_from_event() -> str | None:
    path = os.environ.get("GITHUB_EVENT_PATH")
    if not path or not Path(path).exists():
        return None
    event = json.loads(Path(path).read_text())
    sha = event.get("pull_request", {}).get("base", {}).get("sha")
    return sha if isinstance(sha, str) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="the ref the pull request merges into (e.g. origin/main)")
    args = parser.parse_args(argv)
    base = args.base or base_from_event()
    if not base:
        print("check_version: no base. Pass --base origin/main.", file=sys.stderr)
        return 1
    merge_base = git("merge-base", base, "HEAD").strip()
    changed = git("diff", "--name-only", merge_base, "HEAD").split()
    changed += git("ls-files", "--others", "--exclude-standard").split()
    changed += git("diff", "--name-only", "HEAD").split()
    try:
        base_version = read_version(git("show", f"{merge_base}:{VERSION_FILE}"))
    except subprocess.CalledProcessError:
        base_version = None
    head_version = (
        read_version(Path(VERSION_FILE).read_text()) if Path(VERSION_FILE).exists() else None
    )
    changelog = Path(CHANGELOG).read_text() if Path(CHANGELOG).exists() else ""
    failures = check(base_version, head_version, changed, changelog)
    if failures:
        print("The version gate fails:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    shipped = [p for p in changed if ships(p)]
    if base_version == head_version:
        print(f"version gate: nothing that ships changed; {head_version} stays.")
    else:
        was = base_version or "no release"
        print(f"version gate: {was} -> {head_version}, {len(shipped)} shipped file(s) changed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
