"""The state a run leaves for the next (ADR 0006 decision 12; its A6-3 amendment).

A run that does not start at its model's first origin starts from the state the run
before it left: each security's EWMA state, each GARCH family's filter state and last
accepted parameters with κ and the distribution's constants, and HAR's coefficients by
horizon (:class:`norn.walkforward.WalkForwardState`). The aggregates' memberships are
not state: they are read again from the warehouse, from the review before a run's first
origin, so a run in chunks gives the one run's (``norn.aggregates``).

**Layout.** One immutable directory per model version and session, under the state
directory: ``<state-dir>/<name>.<version>/<YYYY-MM-DD>/state.json.gz``, the session
being the last origin of the run that wrote it. The file is gzip-compressed JSON
written byte-for-byte deterministically (sorted keys, no timestamp in the gzip header):
the model's name, version and ``config_hash``, the session, the run that wrote it and
every security's state. Floats are written in their shortest round-trip form, so the
state read back is the state written, bit for bit; a non-finite float is written as the
string ``"nan"``, ``"inf"`` or ``"-inf"``.

**Recorded in the next manifest** as a ``norn_state`` input: the session, the file's
sha256 and the run that wrote it (:func:`input_block`).

**Refusals** (exit 3): a state that is missing, that another model version or another
configuration wrote (a draft's configuration may change), that names another session,
or whose bytes do not hash to what they record. A state directory that exists is never
rewritten: a second run that would leave a different state for the same session is
refused (exit 4) before it publishes anything.

**Staging.** A run writes its state to a hidden staging directory and reads it back
(:func:`stage_state`) before its artifact is published, and moves it into place after
(:func:`publish_state`): a run never publishes an artifact and then fails to leave its
state, and never leaves a state for an artifact it did not publish.
"""

from __future__ import annotations

import dataclasses
import functools
import gzip
import hashlib
import json
import math
import shutil
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

from norn.errors import InputError, OutputInvariantError
from norn.model import ModelVersion
from norn.walkforward import SeriesState, WalkForwardState

STATE_VERSION = 1
FILE_NAME = "state.json.gz"


# ---------------------------------------------------------------------------------------
# Plain values, exactly
# ---------------------------------------------------------------------------------------

_NONFINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return float(value)
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in sorted(value.items())}
    raise TypeError(f"{type(value).__name__} has no place in a run state")


@functools.cache
def _fields(tp: Any) -> tuple[tuple[str, Any], ...]:
    hints = get_type_hints(tp)
    return tuple((f.name, hints[f.name]) for f in dataclasses.fields(tp))


def _read(tp: Any, value: Any, path: str) -> Any:
    """``value`` read back as ``tp``; a mismatch is a corrupt state (exit 3)."""
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        if value is None and type(None) in args:
            return None
        rest = [a for a in args if a is not type(None)]
        if len(rest) != 1:
            raise TypeError(f"{path}: {tp} has no reader")
        return _read(rest[0], value, path)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise _corrupt(path, "is not an object")
        cls: Any = tp
        fields = _fields(cls)
        if len(value) != len(fields) or any(n not in value for n, _ in fields):
            raise _corrupt(path, f"has keys {sorted(value)}, not {[n for n, _ in fields]}")
        return cls(**{n: _read(h, value[n], f"{path}.{n}") for n, h in fields})
    if isinstance(tp, type) and issubclass(tp, Enum):
        try:
            return tp(value)
        except ValueError as exc:
            raise _corrupt(path, f"{value!r} is not a {tp.__name__}") from exc
    if origin is tuple:
        args = get_args(tp)
        if not isinstance(value, list):
            raise _corrupt(path, "is not a list")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_read(args[0], v, f"{path}[{i}]") for i, v in enumerate(value))
        if len(args) != len(value):
            raise _corrupt(path, f"holds {len(value)} values, not {len(args)}")
        return tuple(
            _read(a, v, f"{path}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if origin in (Mapping, dict, typing.Mapping) or tp is dict:
        key_t, val_t = get_args(tp)
        if not isinstance(value, dict):
            raise _corrupt(path, "is not an object")
        out: dict[Any, Any] = {}
        for k, v in value.items():
            key = _read(key_t, int(k) if key_t is int else k, f"{path}.key")
            out[key] = _read(val_t, v, f"{path}[{k}]")
        return out
    if tp is date:
        return date.fromisoformat(value)
    if tp is float:
        if isinstance(value, str) and value in _NONFINITE:
            return _NONFINITE[value]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _corrupt(path, "is not a number")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _corrupt(path, "is not an integer")
        return value
    if tp in (str, bool):
        if not isinstance(value, tp):
            raise _corrupt(path, f"is not a {tp.__name__}")
        return value
    raise TypeError(f"{path}: {tp} has no reader")  # a defect here, not in the input


def _corrupt(path: str, why: str) -> InputError:
    return InputError(f"the run state is corrupt: {path} {why}", field=path)


# ---------------------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------------------


def model_dir(state_dir: Path, model: ModelVersion) -> Path:
    """Where a model version's states are: ``<state-dir>/<name>.<version>``."""
    return state_dir / f"{model.name}.{model.version}"


def state_path(state_dir: Path, model: ModelVersion, session: date) -> Path:
    """The directory of the state a run whose last origin is ``session`` leaves."""
    return model_dir(state_dir, model) / session.isoformat()


def encode(state: WalkForwardState, model: ModelVersion, run_id: str) -> bytes:
    """The state file's bytes: deterministic, so the same state is the same file."""
    body = {
        "state_version": STATE_VERSION,
        "model": {
            "name": model.name,
            "version": model.version,
            "config_hash": model.computed_hash(),
        },
        "session": state.as_of.isoformat(),
        "run_id": run_id,
        "series": {str(sid): _plain(s) for sid, s in sorted(state.series.items())},
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)


@dataclass(frozen=True)
class LoadedState:
    """A state read back: the state, the run that wrote it and the file's sha256."""

    state: WalkForwardState
    run_id: str
    sha256: str

    def input_block(self) -> dict[str, Any]:
        """The manifest's ``norn_state`` input (ADR 0006 decisions 8 and 12)."""
        return {
            "read": "norn_state",
            "session": self.state.as_of.isoformat(),
            "sha256": self.sha256,
            "run_id": self.run_id,
        }


def decode(data: bytes, model: ModelVersion, session: date, where: str) -> LoadedState:
    """A state from its bytes, refused (exit 3) unless ``model``'s version and
    configuration wrote it for ``session``."""
    try:
        body = json.loads(gzip.decompress(data).decode("utf-8"))
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"{where}: not a run state ({exc})", path=where) from exc
    if not isinstance(body, dict) or body.get("state_version") != STATE_VERSION:
        raise InputError(f"{where}: not a run state (state_version {STATE_VERSION})")
    want = {"name": model.name, "version": model.version, "config_hash": model.computed_hash()}
    if body.get("model") != want:
        raise InputError(
            f"{where}: the state was left by {body.get('model')}, not by {model.spec} with "
            f"configuration {want['config_hash'][:12]}: a run starts only from its own "
            "model version's state",
            path=where,
        )
    if body.get("session") != session.isoformat():
        raise InputError(f"{where}: the state is as of {body.get('session')}, not {session}")
    series = {
        int(sid): _read(SeriesState, plain, f"series[{sid}]")
        for sid, plain in body["series"].items()
    }
    state = WalkForwardState(session, dict(sorted(series.items())))
    return LoadedState(state, str(body["run_id"]), hashlib.sha256(data).hexdigest())


def load_state(state_dir: Path, model: ModelVersion, session: date) -> LoadedState:
    """The state ``model``'s run with last origin ``session`` left; refused (exit 3)
    when there is none: a run never starts cold where its model has history."""
    path = state_path(state_dir, model, session) / FILE_NAME
    if not path.is_file():
        raise InputError(
            f"no run state for {model.spec} as of {session} in {state_dir}: a run that "
            f"does not start at the model's first origin ({model.start_date}) starts from "
            "the state the previous run left (ADR 0006 decision 12)",
            model=model.spec,
            session=session.isoformat(),
            state_dir=str(state_dir),
        )
    return decode(path.read_bytes(), model, session, str(path))


# ---------------------------------------------------------------------------------------
# Staging and publishing
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class StagedState:
    """A state written and read back, waiting to be moved into place."""

    staging: Path
    final: Path
    sha256: str
    exists: bool  # the identical state is already in place (the same run, again)


def stage_state(
    state_dir: Path, model: ModelVersion, state: WalkForwardState, run_id: str
) -> StagedState:
    """Write the state a run leaves to a staging directory and read it back.

    Refused (exit 4) when a different state for the same session is already in place: a
    state is never rewritten. The identical state already in place (the same run made
    again) is left as it is."""
    return stage_encoded(state_dir, model, state.as_of, encode(state, model, run_id), run_id)


def stage_encoded(
    state_dir: Path, model: ModelVersion, as_of: date, data: bytes, run_id: str
) -> StagedState:
    """:func:`stage_state` for a state already encoded (:func:`encode`, as of ``as_of``
    and naming ``run_id``). A caller that frees the state's objects first never holds
    them beside the copy read back: for 5,300 securities each is 250 MiB (A6-4)."""
    final = state_path(state_dir, model, as_of)
    sha = hashlib.sha256(data).hexdigest()
    if final.exists():
        held = final / FILE_NAME
        if held.is_file() and held.read_bytes() == data:
            return StagedState(final, final, sha, exists=True)
        raise OutputInvariantError(
            f"{final} holds another state for {model.spec} as of {as_of}: a state is "
            "never rewritten (ADR 0006 decision 12). The run that left it is named in it; "
            "move it aside only on purpose",
            path=str(final),
        )
    staging = final.parent / f".{final.name}.{run_id}.partial"
    if staging.exists():
        shutil.rmtree(staging)  # a staging of this run that did not finish
    staging.mkdir(parents=True)
    (staging / FILE_NAME).write_bytes(data)
    back = decode((staging / FILE_NAME).read_bytes(), model, as_of, str(staging))
    # Compared as bytes, not as values: a NaN is never equal to itself.
    if (
        back.run_id != run_id
        or encode(back.state, model, back.run_id) != data
        or back.sha256 != sha
    ):
        shutil.rmtree(staging, ignore_errors=True)
        raise OutputInvariantError(
            f"the state staged in {staging} does not read back as the state written",
            path=str(staging),
        )
    return StagedState(staging, final, sha, exists=False)


def publish_state(staged: StagedState) -> Path:
    """Move a staged state into place; the identical state already there stays."""
    if not staged.exists:
        staged.staging.rename(staged.final)
    return staged.final


def discard_state(staged: StagedState) -> None:
    """Remove a staged state whose run did not publish its artifact."""
    if not staged.exists:
        shutil.rmtree(staged.staging, ignore_errors=True)
