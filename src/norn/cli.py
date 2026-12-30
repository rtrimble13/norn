"""The ``norn`` command (ADR 0009).

Every operation is a non-interactive command. With ``--format json`` before the
command, a command prints exactly one JSON object to stdout: the envelope
(``command``, ``norn_version``, ``status``) and the command's own fields, or an
``error`` object. Logs and human text for errors go to stderr. The exit status
follows ``norn.errors.ExitCode``.

Built: ``norn --version`` (VM-A1), ``norn registry export`` (A6-6), ``norn
compute`` (A6-3), ``norn backfill`` (A6-4), ``norn run reproduce`` (A6-5), the
lifecycle commands ``norn series add|retire`` and ``norn model new|publish`` (A6-7),
``norn score`` and ``norn diagnose`` (A8-4), ``norn report`` (A8-5) and ``norn
market-history`` (A8-6): every command
of ADR 0009 and its A8-5 amendment. A command not built yet would be listed in
:data:`PLANNED_COMMANDS` and report the milestone and issue that deliver it with exit
status 1; none pretends to work. A command's flags are defined with the command, in its
milestone.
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
    from norn.run import Progress

Result = dict[str, Any]
Handler = Callable[[argparse.Namespace], Result]

#: The envelope's keys; a command's own fields never use them (ADR 0009, decision 2).
ENVELOPE = ("command", "norn_version", "status", "error")

#: The commands of ADR 0009 not built yet: (path, milestone, issue, what it will do).
PLANNED_COMMANDS: tuple[tuple[tuple[str, ...], str, int, str], ...] = ()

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


def _model_ref(text: str) -> ModelVersion:
    """``NAME@VERSION`` (built in) or the path of a model file."""
    from norn.library import load_model_file
    from norn.model import resolve_model

    path = Path(text)
    if path.suffix == ".json" or path.exists():
        return load_model_file(path)
    return resolve_model(text)


def _sha() -> str:
    from norn.artifacts.manifest import git_commit

    return git_commit(allow_dirty=True)


def _horizons(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(h) for h in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a list of sessions, 1,5,21") from exc


def _series_add(args: argparse.Namespace) -> Result:
    from norn.library import add_series

    return add_series(
        args.code,
        method=args.method,
        horizons=args.horizons,
        name=args.series_name,
        description=args.description,
        benchmark=args.benchmark,
        out_dir=args.out,
        git_sha=_sha(),
        target=args.target,
        level=args.level,
        dry_run=args.dry_run,
    )


def _series_retire(args: argparse.Namespace) -> Result:
    from norn.errors import UsageError
    from norn.library import PURGE_REFUSAL, retire_series, write_text

    if args.purge:
        raise UsageError(PURGE_REFUSAL)
    result = retire_series(
        args.code,
        registry_path=args.registry,
        status=args.status,
        production=_model_ref(args.production_model),
        git_sha=_sha(),
        replacement=None if args.replacement_model is None else _model_ref(args.replacement_model),
    )
    doc = result.pop("registry")
    if args.out is not None and not args.dry_run:
        write_text(args.out, json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return {
        **result,
        "out": None if args.out is None else str(args.out),
        "dry_run": args.dry_run,
        **({} if args.out is not None else {"registry": doc}),
    }


def _model_new(args: argparse.Namespace) -> Result:
    from norn.library import new_model, registry_document, write_model

    made, result = new_model(
        _model_ref(args.source),
        version=args.model_version,
        out=args.out,
        name=args.model_name,
        add=args.add,
        remove=args.remove,
        sets=args.set,
    )
    registry_out = args.registry_out or args.out.with_suffix(".registry.json")
    sha = _sha()
    if args.dry_run:
        registry_document(made, sha)  # checked as it would be written
    else:
        write_model(made, args.out, registry_out, sha)
    return {**result, "registry": str(registry_out), "dry_run": args.dry_run}


def _model_publish(args: argparse.Namespace) -> Result:
    from norn.errors import UsageError
    from norn.library import publish_model

    if not args.dry_run and not args.yes:
        raise UsageError(
            "publishing a model version is the owner's decision (ADR 0008): run with "
            "--dry-run, then with --yes once the owner has approved"
        )
    return publish_model(
        args.file,
        dry_run=args.dry_run,
        record=args.owner_review,
        serves=args.serves,
        report=args.evaluation,
    )


def _add_lifecycle(series: Any, models: Any) -> None:
    add = series.add_parser(
        "add", help="Define a research series and its registry file (no model changes)"
    )
    add.add_argument("code", help="the new series' code; a code is never reused")
    add.add_argument("--method", required=True, help="ewma, garch_t, gjr_skewt or har_rv")
    add.add_argument(
        "--horizons", required=True, type=_horizons, help="the sessions it serves: 1,5,21"
    )
    add.add_argument("--name", dest="series_name", required=True, help="its registry name")
    add.add_argument("--description", required=True, help="what it is, for the registry")
    add.add_argument(
        "--benchmark", help="the library benchmark it is scored against (none for a benchmark)"
    )
    add.add_argument("--target", default="variance", help="variance (return: VM-A5)")
    add.add_argument("--level", default="security", help="security (others later)")
    add.add_argument("--out", type=Path, required=True, metavar="DIR", help="where to write")
    add.add_argument("--dry-run", action="store_true", help="check; write nothing")
    add.set_defaults(handler=_series_add, name="series add", planned=False)

    retire = series.add_parser("retire", help="The registry change that soft-retires a series")
    retire.add_argument("code")
    retire.add_argument(
        "--registry", type=Path, required=True, metavar="F", help="a registry file with its row"
    )
    retire.add_argument("--status", required=True, choices=("deprecated", "retired"))
    retire.add_argument(
        "--production-model",
        required=True,
        metavar="M",
        help="the production version: NAME@VERSION or a model file",
    )
    retire.add_argument(
        "--replacement-model",
        metavar="F",
        help="the version made from production without the series (a model file)",
    )
    retire.add_argument(
        "--out", type=Path, metavar="F", help="the registry file to write; else printed"
    )
    retire.add_argument("--purge", action="store_true", help="refused: says how a purge is done")
    retire.add_argument("--dry-run", action="store_true", help="check; write nothing")
    retire.set_defaults(handler=_series_retire, name="series retire", planned=False)

    new = models.add_parser("new", help="Make a draft model version and its registry file")
    new.add_argument("--from", dest="source", required=True, help="NAME@VERSION or a model file")
    new.add_argument("--version", dest="model_version", required=True, help="the new version")
    new.add_argument("--name", dest="model_name", help="the new name (default: the source's)")
    new.add_argument(
        "--add",
        action="append",
        default=[],
        metavar="DIR|CODE",
        help="a series norn series add wrote (its directory or series.json), or a library "
        "code; repeated",
    )
    new.add_argument("--remove", action="append", default=[], metavar="CODE", help="repeated")
    new.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="P=V",
        help="a setting, SECTION.PARAM=VALUE (garch.phi_cap=0.995); repeated",
    )
    new.add_argument("--out", type=Path, required=True, metavar="F", help="the model file")
    new.add_argument(
        "--registry-out", type=Path, metavar="F", help="its registry file (default F.registry.json)"
    )
    new.add_argument("--dry-run", action="store_true", help="check and hash; write nothing")
    new.set_defaults(handler=_model_new, name="model new", planned=False)

    pub = models.add_parser("publish", help="Mark a draft model file published (the owner's)")
    pub.add_argument("file", type=Path, help="the draft model file")
    pub.add_argument("--yes", action="store_true", help="publish it: the owner has approved")
    pub.add_argument(
        "--owner-review",
        metavar="TEXT",
        help="a CMA version: where the owner's review is filed (ADR 0003 decision 7)",
    )
    pub.add_argument(
        "--serves",
        action="append",
        default=[],
        metavar="CODE",
        help="a series the review (a CMA version) or the evaluation makes a default; repeated",
    )
    pub.add_argument(
        "--evaluation",
        metavar="REPORT_ID",
        help="a volatility or return version: the evaluation report --serves rests on",
    )
    pub.add_argument("--dry-run", action="store_true", help="check; write nothing")
    pub.set_defaults(handler=_model_publish, name="model publish", planned=False)


def _registry_export(args: argparse.Namespace) -> Result:
    from norn.artifacts.manifest import git_commit
    from norn.library import write_registry

    model = _model(args)
    named = _model_files(args.input_model_file)
    doc = write_registry(model, args.out, git_commit(allow_dirty=True), named)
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


def _add_input_runs(sub: argparse.ArgumentParser, *, provenance: bool = True) -> None:
    """The runs a return model reads (``us_ret_v1``: runs of the two models its
    configuration names)."""
    sub.add_argument(
        "--artifact",
        type=Path,
        action="append",
        default=[],
        metavar="RUN",
        help="a run the model reads, by its artifact directory (a return model's run: the "
        "volatility and CMA runs that hold its month-ends; repeated)",
    )
    sub.add_argument(
        "--input-model-file",
        type=Path,
        action="append",
        default=[],
        metavar="F",
        help="the model file of a version --artifact's runs were made with that norn does "
        "not build in (repeated)",
    )
    if provenance:
        sub.add_argument(
            "--provenance",
            type=Path,
            metavar="F",
            help="fafnir's decision of each run's provenance: a JSON object of run id to "
            "live or backfilled",
        )


def _progress(p: Progress) -> None:
    """How far a realized set has got, to stderr: a run stopped part way (a memory cap
    leaves no message) shows where it was (norn#110)."""
    sys.stderr.write(
        f"norn realized set: {p.date_from} to {p.date_to}: {p.done:,} of {p.securities:,} "
        f"securities, {p.seconds / 60:.1f} min\n"
    )
    sys.stderr.flush()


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
        artifacts=args.artifact,
        input_models=_model_files(args.input_model_file),
        provenance_of=_provenance(args.provenance),
        on_progress=_progress,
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
        on_progress=_progress,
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
        artifacts=args.artifact,
        input_models=_model_files(args.input_model_file),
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
        help="the state the run started from, and the one it left (a volatility model's "
        "run; required there)",
    )
    _add_input_runs(sub, provenance=False)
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
        "(a volatility model's run; required there; a CMA or a return model keeps none)",
    )
    _add_input_runs(sub)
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


def _model_files(paths: Sequence[Path]) -> dict[str, ModelVersion]:
    from norn.library import load_model_file

    models = [load_model_file(p) for p in paths]
    return {m.spec: m for m in models}


def _provenance(path: Path | None) -> dict[str, str] | None:
    from norn import scoring

    return None if path is None else dict(scoring.load_provenance(path))


def _score(args: argparse.Namespace) -> Result:
    from norn import run, scoring

    months = None
    if args.months_from is not None or args.months_to is not None:
        if args.months_from is None or args.months_to is None:
            from norn.errors import UsageError

            raise UsageError("--from and --to go together")
        months = (args.months_from, args.months_to)
    result = scoring.score(
        args.artifact,
        args.as_of,
        run.SourceSpec(dsn=args.dsn, fixture=args.fixture),
        args.out,
        args.run_type,
        git_sha=_sha() if args.allow_dirty else _clean_sha(),
        models=_model_files(args.model_file),
        provenance_of=None if args.provenance is None else scoring.load_provenance(args.provenance),
        months=months,
        config=_diagnostics(args.diagnostics),
        batch_size=args.batch_size,
        purpose="rescore_pending" if args.rescore_pending else "score",
        market_history=args.market_history,
    )
    return result.summary()


def _report(args: argparse.Namespace) -> Result:
    from norn import report, run, scoring
    from norn.errors import UsageError

    months = None
    if args.months_from is not None or args.months_to is not None:
        if args.months_from is None or args.months_to is None:
            raise UsageError("--from and --to go together")
        months = (args.months_from, args.months_to)
    result = report.report(
        args.artifact,
        args.as_of,
        run.SourceSpec(dsn=args.dsn, fixture=args.fixture),
        args.out,
        git_sha=_sha() if args.allow_dirty else _clean_sha(),
        models=_model_files(args.model_file),
        provenance_of=None if args.provenance is None else scoring.load_provenance(args.provenance),
        months=months,
        alpha=args.alpha,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        market_history=args.market_history,
        fu_model=args.fu_model,
    )
    return result.summary()


def _market_history(args: argparse.Namespace) -> Result:
    from norn import run, slices

    model = _model(args)
    code = slices.code_of(_sha() if args.allow_dirty else _clean_sha())

    def progress(h: slices.MarketHistory) -> None:
        sys.stderr.write(f"norn market-history: {h.sessions[0]} to {h.sessions[-1]} held\n")
        sys.stderr.flush()

    history, added = slices.make_history(
        run.SourceSpec(dsn=args.dsn, fixture=args.fixture)(),
        model,
        args.file,
        args.date_to,
        code=code,
        start=args.date_from,
        batch_size=args.batch_size,
        progress=progress,
    )
    return {
        "file": str(args.file),
        "from": history.sessions[0].isoformat() if history.sessions else None,
        "to": history.sessions[-1].isoformat() if history.sessions else None,
        "sessions": len(history.sessions),
        "sessions_added": added,
        "sha256": history.sha256(),
    }


def _clean_sha() -> str:
    from norn.artifacts.manifest import git_commit

    return git_commit(allow_dirty=False)


def _diagnostics(path: Path | None) -> Any:
    from norn import scoring
    from norn.evaluation.model import DIAGNOSTICS_V1

    return DIAGNOSTICS_V1 if path is None else scoring.load_diagnostics(path)


def _diagnose(args: argparse.Namespace) -> Result:
    from norn import scoring

    diagnosis = scoring.diagnose(
        args.artifact,
        config=None if args.diagnostics is None else scoring.load_diagnostics(args.diagnostics),
        models=_model_files(args.model_file),
    )
    return scoring.check(diagnosis)


def _month(text: str) -> date:
    try:
        return date.fromisoformat(f"{text}-01")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a month (YYYY-MM)") from exc


def _add_score(top: Any) -> None:
    from norn.data import READ_BATCH_SIZE

    sub = top.add_parser(
        "score",
        help="Build matured targets, apply the pending rule, write accuracy and judge it",
    )
    sub.add_argument("--as-of", dest="as_of", type=_date, required=True, metavar="D")
    sub.add_argument(
        "--artifact",
        type=Path,
        action="append",
        required=True,
        metavar="DIR",
        help="a volatility run's artifact directory; repeated (every run of the months scored, "
        "and the runs whose refits their rows use)",
    )
    reads = sub.add_mutually_exclusive_group(required=True)
    reads.add_argument("--dsn", help="the warehouse, read through duk")
    reads.add_argument("--fixture", type=Path, metavar="DIR", help="a fixture's Parquet reads")
    sub.add_argument("--out", type=Path, required=True, metavar="DIR", help="where artifacts go")
    sub.add_argument("--run-type", choices=("daily", "backfill", "research"), required=True)
    sub.add_argument(
        "--from", dest="months_from", type=_month, metavar="YYYY-MM", help="first month of origin"
    )
    sub.add_argument(
        "--to", dest="months_to", type=_month, metavar="YYYY-MM", help="last month of origin"
    )
    sub.add_argument(
        "--provenance",
        type=Path,
        metavar="F",
        help="fafnir's provenance of each run, {run_id: live|backfilled} (default: each "
        "manifest's claim)",
    )
    sub.add_argument(
        "--diagnostics", type=Path, metavar="F", help="a diagnostics configuration (default v1)"
    )
    sub.add_argument(
        "--rescore-pending",
        action="store_true",
        help="the run rescores pending targets whose delisting return is now loaded "
        "(manifest purpose rescore_pending)",
    )
    sub.add_argument(
        "--model-file", type=Path, action="append", default=[], metavar="F",
        help="the model file of a version norn model new made; repeated",
    )  # fmt: skip
    sub.add_argument(
        "--allow-dirty", action="store_true", help="research only: an uncommitted checkout"
    )
    sub.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE, help="securities per batch")
    _add_history_arg(sub)
    sub.set_defaults(handler=_score, name="score", planned=False)

    diag = top.add_parser(
        "diagnose", help="Judge a run's diagnostics against thresholds (exit 5 on a breach)"
    )
    diag.add_argument("artifact", type=Path, help="the run's artifact directory")
    diag.add_argument(
        "--diagnostics",
        type=Path,
        metavar="F",
        help="re-judge under this configuration (the artifact is not changed)",
    )
    diag.add_argument(
        "--model-file", type=Path, action="append", default=[], metavar="F",
        help="the model file of a version norn model new made; repeated",
    )  # fmt: skip
    diag.set_defaults(handler=_diagnose, name="diagnose", planned=False)


def _add_market_history(top: Any) -> None:
    from norn.data import READ_BATCH_SIZE

    sub = top.add_parser(
        "market-history",
        help="Make or extend the file of the market's returns that regime slices rank an "
        "origin against (norn score and norn report --market-history)",
    )
    _add_model_args(sub)
    sub.add_argument(
        "--to", dest="date_to", type=_date, required=True, metavar="D",
        help="every month complete at this date is held",
    )  # fmt: skip
    sub.add_argument(
        "--from", dest="date_from", type=_date, metavar="D",
        help="a new file's first day (default the model's realized_start)",
    )  # fmt: skip
    reads = sub.add_mutually_exclusive_group(required=True)
    reads.add_argument("--dsn", help="the warehouse, read through duk")
    reads.add_argument("--fixture", type=Path, metavar="DIR", help="a fixture's Parquet reads")
    sub.add_argument(
        "--file", type=Path, required=True, metavar="F",
        help="the history; a file that exists is extended, a year at a time",
    )  # fmt: skip
    sub.add_argument(
        "--allow-dirty", action="store_true", help="research only: an uncommitted checkout"
    )
    sub.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE, help="securities per batch")
    sub.set_defaults(handler=_market_history, name="market-history", planned=False)


def _add_history_arg(sub: Any) -> None:
    sub.add_argument(
        "--market-history", type=Path, metavar="F",
        help="the market's history (norn market-history), for the regime slices; without "
        "it there are none",
    )  # fmt: skip


def _add_report(top: Any) -> None:
    from norn.data import READ_BATCH_SIZE
    from norn.report import DEFAULT_ALPHA

    sub = top.add_parser(
        "report",
        help="Write the evaluation report a promotion rests on: each challenger against its "
        "benchmark over a period",
    )
    sub.add_argument("--as-of", dest="as_of", type=_date, required=True, metavar="D")
    sub.add_argument(
        "--artifact", type=Path, action="append", required=True, metavar="DIR",
        help="a run of the model version; repeated (every run of the months reported, and "
        "the runs whose refits their rows use)",
    )  # fmt: skip
    reads = sub.add_mutually_exclusive_group(required=True)
    reads.add_argument("--dsn", help="the warehouse, read through duk")
    reads.add_argument("--fixture", type=Path, metavar="DIR", help="a fixture's Parquet reads")
    sub.add_argument("--out", type=Path, required=True, metavar="DIR", help="where reports go")
    sub.add_argument(
        "--from", dest="months_from", type=_month, metavar="YYYY-MM", help="first month of origin"
    )
    sub.add_argument(
        "--to", dest="months_to", type=_month, metavar="YYYY-MM", help="last month of origin"
    )
    sub.add_argument(
        "--provenance", type=Path, metavar="F",
        help="fafnir's provenance of each run, {run_id: live|backfilled} (default: each "
        "manifest's claim)",
    )  # fmt: skip
    sub.add_argument(
        "--alpha", type=float, default=DEFAULT_ALPHA,
        help=f"the one-sided test's level, promote_alpha (default {DEFAULT_ALPHA})",
    )  # fmt: skip
    sub.add_argument(
        "--model-file", type=Path, action="append", default=[], metavar="F",
        help="the model file of a version norn model new made; repeated",
    )  # fmt: skip
    sub.add_argument(
        "--allow-dirty", action="store_true", help="research only: an uncommitted checkout"
    )
    sub.add_argument("--dry-run", action="store_true", help="compute and print; write nothing")
    sub.add_argument("--batch-size", type=int, default=READ_BATCH_SIZE, help="securities per batch")
    _add_history_arg(sub)
    sub.add_argument(
        "--fu-model", metavar="NAME@VERSION",
        help="the version of fu's model whose one-day risk forecasts are scored beside a "
        "volatility model's (default: the one in production)",
    )  # fmt: skip
    sub.set_defaults(handler=_report, name="report", planned=False)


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
    _add_score(top)
    _add_report(top)
    _add_market_history(top)
    _add_reproduce(group("run"))
    _add_lifecycle(group("series"), group("model"))
    export = group("registry").add_parser(
        "export", help="Write the registry file fafnir's registry sync reads"
    )
    _add_model_args(export)
    export.add_argument("--out", type=Path, required=True, metavar="F", help="the file to write")
    export.add_argument(
        "--input-model-file",
        type=Path,
        action="append",
        default=[],
        metavar="F",
        help="the model file of a version a return model names that norn does not build in "
        "(repeated)",
    )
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
