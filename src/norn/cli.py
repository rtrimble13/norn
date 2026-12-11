"""The ``norn`` command (ADR 0009).

Every operation is a non-interactive command. With ``--format json`` before the
command, a command prints exactly one JSON object to stdout: the envelope
(``command``, ``norn_version``, ``status``) and the command's own fields, or an
``error`` object. Logs and human text for errors go to stderr. The exit status
follows ``norn.errors.ExitCode``.

Built: ``norn --version`` (VM-A1) and ``norn registry export`` (A6-6). Every other
command of ADR 0009 exists so the interface is fixed for fafnir's
``scripts/forecast_update.sh``, and reports the milestone and issue that deliver it
with exit status 1; none of them pretends to work. A command's flags are defined with
the command, in its milestone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from norn import __version__
from norn._planned import planned
from norn.errors import ExitCode, NornError

if TYPE_CHECKING:
    from norn.model import ModelVersion

Result = dict[str, Any]
Handler = Callable[[argparse.Namespace], Result]

#: The envelope's keys; a command's own fields never use them (ADR 0009, decision 2).
ENVELOPE = ("command", "norn_version", "status", "error")

#: The commands of ADR 0009 not built yet: (path, milestone, issue, what it will do).
PLANNED_COMMANDS: tuple[tuple[tuple[str, ...], str, int, str], ...] = (
    (("compute",), "VM-A6", 26, "Compute origins for a model version and write a run artifact"),
    (("backfill",), "VM-A6", 27, "Compute a long range in month-end-aligned, resumable chunks"),
    (("score",), "VM-A8", 34, "Build matured targets, apply the pending rule, write accuracy"),
    (("diagnose",), "VM-A8", 34, "Report a run's diagnostics (exit 5 on a breach)"),
    (("run", "reproduce"), "VM-A6", 28, "Re-run a manifest and compare (exit 6 on a mismatch)"),
    (("series", "add"), "VM-A6", 30, "Define a research series and its registry file"),
    (("series", "retire"), "VM-A6", 30, "The registry change for retiring a series"),
    (("model", "new"), "VM-A6", 30, "Make a draft model version and its registry file"),
    (("model", "publish"), "VM-A6", 30, "Mark a draft model version published"),
)

GROUP_HELP = {
    "run": "Runs",
    "series": "The series library",
    "model": "Model versions",
    "registry": "The registry file fafnir reads",
}


def _planned_handler(milestone: str, issue: int) -> Handler:
    def handler(args: argparse.Namespace) -> Result:
        planned(milestone, f"norn {args.name}", issue)

    return handler


def _model(args: argparse.Namespace) -> ModelVersion:
    """``--model NAME@VERSION`` (built in) or ``--model-file F`` (a version ``norn model
    new`` made), either one's hash checked (exit 3 if it was edited)."""
    from norn.library import load_model_file
    from norn.model import resolve_model

    if args.model_file is not None:
        return load_model_file(args.model_file)
    return resolve_model(args.model)


def _add_model_args(sub: argparse.ArgumentParser) -> None:
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", metavar="NAME@VERSION", help="a built-in model version")
    which.add_argument("--model-file", type=Path, metavar="F", help="a model file")


def _registry_export(args: argparse.Namespace) -> Result:
    from norn.artifacts.manifest import git_commit
    from norn.library import write_registry

    model = _model(args)
    doc = write_registry(model, args.out, git_commit(allow_dirty=True))
    return {
        "path": str(args.out),
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
        "model": model.spec,
        "model_status": model.status,
        "config_hash": doc["models"][0]["config_hash"],
        "series": len(doc["series"]),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="norn",
        description="Point-in-time return and volatility estimates and forecasts on fafnir data.",
        epilog=(
            "Exit status: 0 ok; 1 unexpected error or command not built; 2 usage; "
            "3 input unavailable or invalid; 4 output invariant failed; "
            "5 diagnostic threshold breached; 6 reproduction mismatch."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="text (default) or json: one JSON object on stdout",
    )
    groups: dict[str, Any] = {}
    top = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def group(name: str) -> Any:
        if name not in groups:
            g = top.add_parser(name, help=GROUP_HELP[name])
            groups[name] = g.add_subparsers(dest="subcommand", metavar="SUBCOMMAND", required=True)
        return groups[name]

    for path, milestone, issue, what in PLANNED_COMMANDS:
        text = f"{what} (not built: milestone {milestone}, norn#{issue})"
        if len(path) == 1:
            sub = top.add_parser(path[0], help=text)
        else:
            sub = group(path[0]).add_parser(path[1], help=text)
        # Arguments are defined with the command, in its milestone; accept anything
        # now so that a caller gets "not built" and not a misleading usage error.
        sub.set_defaults(
            handler=_planned_handler(milestone, issue), name=" ".join(path), planned=True
        )

    export = group("registry").add_parser(
        "export", help="Write the registry file fafnir's registry sync reads"
    )
    _add_model_args(export)
    export.add_argument("--out", type=Path, required=True, metavar="F", help="the file to write")
    export.set_defaults(handler=_registry_export, name="registry export", planned=False)
    return parser


def _emit(fmt: str, payload: Result) -> None:
    if fmt == "json":
        sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
        return
    if payload["status"] == "ok":
        for key, value in payload.items():
            if key not in ENVELOPE:
                sys.stdout.write(f"{key}: {value}\n")
        return
    error = payload["error"]
    sys.stderr.write(f"norn: error: {error['message']}\n")
    for problem in error.get("problems", []):
        sys.stderr.write(f"  - {problem}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``norn``; return the exit status."""
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)  # exits 2 on a usage error
    if extra and not getattr(args, "planned", False):
        parser.error("unrecognized arguments: " + " ".join(extra))
    base: Result = {"command": args.name, "norn_version": __version__}
    try:
        result = args.handler(args)
    except NornError as exc:
        error: Result = {"code": exc.code, "message": exc.message, **exc.context}
        _emit(args.format, {**base, "status": "error", "error": error})
        return int(exc.exit_code)
    except NotImplementedError as exc:
        error = {"code": "not_implemented", "message": str(exc)}
        _emit(args.format, {**base, "status": "error", "error": error})
        return int(ExitCode.ERROR)
    clash = sorted(set(result) & set(ENVELOPE))
    if clash:  # a handler's key would overwrite the envelope's: a defect, never emitted
        error = {"code": "output_invariant", "message": f"result keys {clash} are reserved"}
        _emit(args.format, {**base, "status": "error", "error": error})
        return int(ExitCode.OUTPUT_INVALID)
    _emit(args.format, {**base, "status": "ok", **result})
    return int(ExitCode.OK)


if __name__ == "__main__":
    sys.exit(main())
