"""The ``norn`` command (ADR 0009).

Every operation is a non-interactive command. With ``--format json`` before the
command, a command prints exactly one JSON object to stdout: the envelope
(``command``, ``norn_version``, ``status``) and the command's own fields, or an
``error`` object. Logs and human text for errors go to stderr. The exit status
follows ``norn.errors.ExitCode``.

Built: ``norn --version`` (VM-A1), ``norn registry export`` (A6-6), ``norn
compute`` (A6-3), ``norn backfill`` (A6-4) and ``norn run reproduce`` (A6-5). Every other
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
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

from norn import __version__
from norn._planned import planned
from norn.errors import ExitCode, InputError, NornError

if TYPE_CHECKING:
    from norn.model import ModelVersion

Result = dict[str, Any]
Handler = Callable[[argparse.Namespace], Result]

#: The envelope's keys; a command's own fields never use them (ADR 0009, decision 2).
ENVELOPE = ("command", "norn_version", "status", "error")

#: The commands of ADR 0009 not built yet: (path, milestone, issue, what it will do).
PLANNED_COMMANDS: tuple[tuple[tuple[str, ...], str, int, str], ...] = (
    (("score",), "VM-A8", 34, "Build matured targets, apply the pending rule, write accuracy"),
    (("diagnose",), "VM-A8", 34, "Report a run's diagnostics (exit 5 on a breach)"),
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


def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date (YYYY-MM-DD)") from exc


def _compute(args: argparse.Namespace) -> Result:
    from norn import run

    model = None if args.realized else _model(args)
    source = run.SourceSpec(dsn=args.dsn, fixture=args.fixture)
    result = run.compute(
        model,
        args.date_from,
        args.date_to,
        source,
        args.out,
        args.run_type,
        state_dir=args.state_dir,
        allow_dirty=args.allow_dirty,
        workers=args.workers,
        batch_size=args.batch_size,
    )
    return result.summary()


def _backfill(args: argparse.Namespace) -> Result:
    from norn import run

    def progress(c: run.ChunkResult) -> None:
        # Progress goes to stderr (ADR 0009 decision 2); the result is the JSON at the end.
        what = "computed" if c.status == "computed" else "complete before"
        sys.stderr.write(
            f"norn backfill: {c.date_from} to {c.date_to}: {what}, run {c.run_id}, "
            f"{c.origins} origins\n"
        )
        sys.stderr.flush()

    model = None if args.realized else _model(args)
    result = run.backfill(
        model,
        args.date_from,
        args.date_to,
        run.SourceSpec(dsn=args.dsn, fixture=args.fixture),
        args.out,
        chunk=args.chunk,
        state_dir=args.state_dir,
        workers=args.workers,
        batch_size=args.batch_size,
        on_chunk=progress,
    )
    return result.summary()


def _reproduce(args: argparse.Namespace) -> Result:
    import json as _json

    from norn import reproduce, run
    from norn.library import load_model_file
    from norn.model import resolve_model

    try:
        named = _json.loads(args.manifest.read_text(encoding="utf-8")).get("model")
    except (OSError, ValueError, AttributeError) as exc:
        raise InputError(f"{args.manifest}: not a readable manifest ({exc})") from exc
    model = None
    if args.model_file is not None:
        model = load_model_file(args.model_file)
    elif named is not None:
        spec = f"{named['name']}@{named['version']}"
        try:
            model = resolve_model(spec)
        except InputError as exc:
            raise InputError(
                f"{exc.message}: a version norn model new made is given with --model-file",
                **exc.context,
            ) from exc
    result = reproduce.reproduce(
        args.manifest,
        run.SourceSpec(dsn=args.dsn, fixture=args.fixture),
        model=model,
        state_dir=args.state_dir,
        allow_dirty=args.allow_dirty,
        workers=args.workers,
        batch_size=args.batch_size,
        work_dir=args.work_dir,
    )
    return result.summary()


def _add_reproduce(run_group: Any) -> None:
    from norn.data import READ_BATCH_SIZE

    sub = run_group.add_parser(
        "reproduce", help="Re-run a manifest and compare (exit 6 on a mismatch)"
    )
    sub.add_argument("manifest", type=Path, help="the original run's manifest.json")
    sub.add_argument(
        "--model-file",
        type=Path,
        metavar="F",
        help="the model file of a version norn model new made (a built-in version is "
        "found by the manifest's name)",
    )
    reads = sub.add_mutually_exclusive_group(required=True)
    reads.add_argument("--dsn", help="the warehouse, read through duk")
    reads.add_argument("--fixture", type=Path, metavar="DIR", help="a fixture's Parquet reads")
    sub.add_argument(
        "--state-dir",
        type=Path,
        metavar="DIR",
        help="the state the run started from, and the one it left (a model run; required)",
    )
    sub.add_argument(
        "--work-dir",
        type=Path,
        metavar="DIR",
        help="where the reproduction is computed and then removed (default: TMPDIR)",
    )
    sub.add_argument(
        "--allow-dirty",
        action="store_true",
        help="reproduce a research run from a checkout with uncommitted changes",
    )
    sub.add_argument(
        "--workers", type=int, default=0, help="worker processes; 0 walks in this process"
    )
    sub.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE, help="securities per batch")
    sub.set_defaults(handler=_reproduce, name="run reproduce", planned=False)


def _add_backfill(top: Any) -> None:
    from norn.data import READ_BATCH_SIZE

    sub = top.add_parser(
        "backfill",
        help="Compute a long range in month-end-aligned, resumable chunks of backfill runs",
    )
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", metavar="NAME@VERSION", help="a built-in model version")
    which.add_argument("--model-file", type=Path, metavar="F", help="a model file")
    which.add_argument("--realized", action="store_true", help="the model-independent realized set")
    sub.add_argument("--from", dest="date_from", type=_date, required=True, metavar="D")
    sub.add_argument("--to", dest="date_to", type=_date, required=True, metavar="D")
    sub.add_argument(
        "--chunk",
        choices=("year", "quarter", "month"),
        default="year",
        help="the origins of one run: a calendar year (the default, fafnir ADR 0043), "
        "a quarter or a month",
    )
    reads = sub.add_mutually_exclusive_group(required=True)
    reads.add_argument("--dsn", help="the warehouse, read through duk")
    reads.add_argument("--fixture", type=Path, metavar="DIR", help="a fixture's Parquet reads")
    sub.add_argument(
        "--state-dir",
        type=Path,
        metavar="DIR",
        help="the run state: each chunk reads the one before's and leaves its own "
        "(a model run; required)",
    )
    sub.add_argument(
        "--out", type=Path, required=True, metavar="DIR", help="where the artifacts go"
    )
    sub.add_argument(
        "--workers", type=int, default=0, help="worker processes; 0 walks in this process"
    )
    sub.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE, help="securities per batch")
    sub.set_defaults(handler=_backfill, name="backfill", planned=False)


def _add_compute(top: Any) -> None:
    from norn.data import READ_BATCH_SIZE

    sub = top.add_parser(
        "compute",
        help="Compute origins for a model version, or the realized set, and write a run artifact",
    )
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--model", metavar="NAME@VERSION", help="a built-in model version")
    which.add_argument("--model-file", type=Path, metavar="F", help="a model file")
    which.add_argument("--realized", action="store_true", help="the model-independent realized set")
    sub.add_argument("--from", dest="date_from", type=_date, required=True, metavar="D")
    sub.add_argument("--to", dest="date_to", type=_date, required=True, metavar="D")
    reads = sub.add_mutually_exclusive_group(required=True)
    reads.add_argument("--dsn", help="the warehouse, read through duk")
    reads.add_argument("--fixture", type=Path, metavar="DIR", help="a fixture's Parquet reads")
    sub.add_argument(
        "--state-dir",
        type=Path,
        metavar="DIR",
        help="the run state: read as of the session before --from, left as of --to "
        "(a model run; required)",
    )
    sub.add_argument(
        "--out", type=Path, required=True, metavar="DIR", help="where the artifact goes"
    )
    sub.add_argument("--run-type", choices=("daily", "backfill", "research"), required=True)
    sub.add_argument(
        "--allow-dirty",
        action="store_true",
        help="run from a checkout with uncommitted changes (research runs only)",
    )
    sub.add_argument(
        "--workers", type=int, default=0, help="worker processes; 0 walks in this process"
    )
    sub.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE, help="securities per batch")
    sub.set_defaults(handler=_compute, name="compute", planned=False)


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

    _add_compute(top)
    _add_backfill(top)
    _add_reproduce(group("run"))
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
