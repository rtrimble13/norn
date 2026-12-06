#!/usr/bin/env python3
"""Set the version a pull request releases, and write a release's notes.

Every version that reaches main is a release (ADR 0001; copied from fu): merging the
pull request publishes it. Nothing here commits, tags or pushes.

    python scripts/release.py                 this branch's version, main's, last tag
    python scripts/release.py patch           main's X.Y.Z -> X.Y.(Z+1) on this branch
    python scripts/release.py minor|major     likewise
    python scripts/release.py 0.1.0           set it explicitly (the first release must)
    python scripts/release.py notes 0.1.0     that version's CHANGELOG.md section

A bump counts from the version on ``origin/main``, so running it twice on one branch
gives the same number. It rewrites the one line that carries the number
(``src/norn/__init__.py``) and turns CHANGELOG.md's ``[Unreleased]`` section into the
release's dated section. ``--dry-run`` says what would change and changes nothing.
Stdlib only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT / "src" / "norn" / "__init__.py"
CHANGELOG = ROOT / "CHANGELOG.md"
MAIN_REF = "origin/main"
VERSION_LINE = re.compile(r'^__version__ = "([^"]*)"$', re.MULTILINE)
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")
SECTION = re.compile(r"^## \[(?P<name>[^\]]+)\].*$", re.MULTILINE)


def git(*args: str) -> str | None:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def current_version() -> str:
    match = VERSION_LINE.search(VERSION_FILE.read_text())
    if not match:
        sys.exit(f'error: no __version__ = "X.Y.Z" line in {VERSION_FILE}')
    return match.group(1)


def main_version() -> str | None:
    text = git("show", f"{MAIN_REF}:{VERSION_FILE.relative_to(ROOT).as_posix()}")
    match = VERSION_LINE.search(text) if text else None
    return match.group(1) if match else None


def bumped(base: str | None, how: str) -> str:
    """The version ``how`` (patch, minor, major or X.Y.Z) gives, counting from ``base``."""
    if SEMVER.match(how):
        return how
    if base is None:
        sys.exit(
            f"error: {MAIN_REF} has no version to count from (no release yet). "
            "Name the first version explicitly, e.g. 0.1.0."
        )
    major, minor, patch = (int(p) for p in base.split("."))
    if how == "major":
        return f"{major + 1}.0.0"
    if how == "minor":
        return f"{major}.{minor + 1}.0"
    if how == "patch":
        return f"{major}.{minor}.{patch + 1}"
    sys.exit(f"error: {how!r} is not patch, minor, major or X.Y.Z")


def release_changelog(text: str, version: str, today: str) -> str:
    """``text`` with [Unreleased]'s content moved under a dated section for ``version``.

    Run again for the same version, it only refreshes the date and folds in anything
    added under [Unreleased] since.
    """
    sections = list(SECTION.finditer(text))
    if not sections or sections[0].group("name") != "Unreleased":
        sys.exit("error: CHANGELOG.md must open with a '## [Unreleased]' section")
    unreleased = sections[0]
    nxt = sections[1] if len(sections) > 1 else None
    pending = text[unreleased.end() : nxt.start() if nxt else len(text)].strip()
    head = text[: unreleased.end()]
    title = f"## [{version}] - {today}"
    if nxt is not None and nxt.group("name") == version:
        after = sections[2].start() if len(sections) > 2 else len(text)
        existing = text[nxt.end() : after].strip()
        body = "\n\n".join(part for part in (existing, pending) if part)
        return f"{head}\n\n{title}\n\n{body}\n\n{text[after:]}".rstrip() + "\n"
    if not pending:
        sys.exit(
            "error: the [Unreleased] section of CHANGELOG.md is empty. Write what this "
            "release changes there first; it becomes the release's text."
        )
    rest = text[nxt.start() :] if nxt else ""
    return f"{head}\n\n{title}\n\n{pending}\n\n{rest}".rstrip() + "\n"


def notes(text: str, version: str) -> str:
    """The body of ``version``'s section of the changelog."""
    sections = list(SECTION.finditer(text))
    for i, section in enumerate(sections):
        if section.group("name") == version:
            end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
            body = text[section.end() : end].strip()
            if body:
                return body
    sys.exit(f"error: CHANGELOG.md has no section with text for [{version}]")


def status() -> None:
    last = git("describe", "--tags", "--abbrev=0", "--match", "v*")
    print(f"this branch : {current_version()}")
    print(f"{MAIN_REF} : {main_version() or 'no release yet'}")
    print(f"last tag    : {last or 'none'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", nargs="?", help="patch, minor, major, X.Y.Z, or 'notes'")
    parser.add_argument("version", nargs="?", help="with 'notes': the version")
    parser.add_argument("--dry-run", action="store_true", help="change nothing")
    args = parser.parse_args(argv)
    if args.action is None:
        status()
        return 0
    if args.action == "notes":
        print(notes(CHANGELOG.read_text(), args.version or current_version()))
        return 0
    base = main_version()
    new = bumped(base, args.action)
    if base is not None and tuple(map(int, new.split("."))) <= tuple(map(int, base.split("."))):
        sys.exit(f"error: {new} does not rise above {MAIN_REF}'s {base}")
    today = dt.date.today().isoformat()
    changelog = release_changelog(CHANGELOG.read_text(), new, today)
    source = VERSION_LINE.sub(f'__version__ = "{new}"', VERSION_FILE.read_text(), count=1)
    print(f"{base or 'no release'} -> {new}")
    if args.dry_run:
        print("dry run: nothing written")
        return 0
    VERSION_FILE.write_text(source)
    CHANGELOG.write_text(changelog)
    print(f"wrote {VERSION_FILE.relative_to(ROOT)} and CHANGELOG.md. Commit them with the change.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
