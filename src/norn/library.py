"""The model and series lifecycle: series definitions and model files (ADR 0008).

**Series** (ADR 0008 decisions 2-3). A series is a definition, a row of fafnir's
registry: target, level, method, unit, horizons, cadence, its benchmark. Its code is
never reused. :data:`SERIES` holds every series norn defines: the volatility series of
``us_vol_v1`` and the realized estimates, which belong to no model and carry their own
``definition_version`` (:func:`realized_code` names them).

**Model files** (ADR 0008, ADR 0009 decision 2). A version ``norn model new`` makes is a
JSON file: the registry's model row (name, version, family, start date, status, the
configuration, the series and ``config_hash``) under ``model_file_version`` 1. Reading
one refuses (exit 3) a file whose configuration no longer hashes to the value it
records: it was edited, and is not the version it names.

**The registry file** (:func:`registry_document`) is what ``norn registry export``
writes and ``fafnir forecast registry sync`` loads: the model's series, every realized
definition and the model row, checked against fafnir's schema and the rules the schema
cannot state.

Built at A6-6 (norn#29). Not built yet: ``norn series add``, ``series retire``, ``model
new`` and ``model publish`` (A6-7, norn#30), which raise ``NotImplementedError`` naming
their milestone and issue.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn

from norn import __version__
from norn import realized as R
from norn._planned import planned
from norn.artifacts.registry import registry_rule_errors, validate_registry
from norn.errors import InputError, OutputInvariantError
from norn.model import (
    REALIZED_V1,
    WALK_FORWARD_V1,
    ModelVersion,
    RealizedConfig,
    SeriesRef,
    config_from_dict,
)

Target = Literal["variance", "return", "realized"]
Level = Literal["security", "aggregate", "asset_class"]
Unit = Literal["log_return", "variance_per_session"]
Status = Literal["research", "candidate", "active", "deprecated", "retired"]


@dataclass(frozen=True)
class SeriesDefinition:
    """One series as fafnir's registry holds it (its ``series`` row)."""

    code: str
    name: str
    description: str
    target: Target
    level: Level
    method: str
    unit: Unit
    horizons: tuple[int, ...]
    stored_horizons: tuple[int, ...]
    cadence: Literal["daily", "month_end"]
    definition_ref: str
    definition_version: str
    reads: tuple[str, ...]
    min_history_sessions: int | None
    benchmark: str | None

    def row(self, status: Status) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "description": self.description,
            "target": self.target,
            "level": self.level,
            "method": self.method,
            "unit": self.unit,
            "horizons": list(self.horizons),
            "stored_horizons": list(self.stored_horizons),
            "cadence": self.cadence,
            "definition_ref": self.definition_ref,
            "definition_version": self.definition_version,
            "inputs": {"reads": list(self.reads)},
            "min_history_sessions": self.min_history_sessions,
            "benchmark": self.benchmark,
            "fu_model_ref": None,
            "first_origin": None,
            "status": status,
        }


#: The horizons ``duk forecast`` serves a security volatility series (fafnir ADR 0044),
#: with 10 for VaR and ES (methodology §6.11); every one derived on read from the state
#: and parameters (fafnir ADR 0038 §3) but HAR's 63, 126 and 252, stored at month-ends.
_VOL_HORIZONS = (1, 5, 10, 21, 63, 126, 252)
_PRICES = ("panel_prices", "panel_universe", "panel_rates", "calendar_days")
_BARS = ("panel_bars", "panel_universe", "calendar_days")


def _vol(
    code: str, name: str, description: str, method: str, ref: str, history: int, bench: str | None
) -> SeriesDefinition:
    har = method == "har_rv"
    horizons = tuple(sorted({*(1, 5, 21), *WALK_FORWARD_V1.har.horizons})) if har else _VOL_HORIZONS
    return SeriesDefinition(
        code=code,
        name=name,
        description=description,
        target="variance",
        level="security",
        method=method,
        unit="variance_per_session",
        horizons=horizons,
        stored_horizons=WALK_FORWARD_V1.har.har_horizons_month_end if har else (),
        cadence="daily",
        definition_ref=ref,
        definition_version="1",
        reads=(*_PRICES, *(("panel_bars",) if har else ())),
        min_history_sessions=history,
        benchmark=bench,
    )


_GARCH = WALK_FORWARD_V1.garch.history_min_garch
_EWMA_HAR = WALK_FORWARD_V1.har.history_min_ewma_har
VOLATILITY_SERIES: tuple[SeriesDefinition, ...] = (
    _vol(
        "sec_vol_ewma",
        "Security volatility, EWMA",
        "RiskMetrics EWMA variance of daily log total returns: the benchmark every "
        "security volatility challenger must beat (methodology §6.2).",
        "ewma",
        "norn.volatility.ewma",
        _EWMA_HAR,
        None,
    ),
    _vol(
        "sec_vol_garch_t",
        "Security volatility, GARCH(1,1)-t",
        "GARCH(1,1) with Student-t innovations, refit each month-end on up to 2,520 "
        "sessions; capped and blended above 63 sessions (methodology §6.3-§6.6).",
        "garch_t",
        "norn.volatility.garch",
        _GARCH,
        "sec_vol_ewma",
    ),
    _vol(
        "sec_vol_gjr_skewt",
        "Security volatility, GJR-GARCH(1,1) skew-t",
        "GJR-GARCH(1,1) with Hansen's skewed t, refit each month-end on up to 2,520 "
        "sessions; capped and blended above 63 sessions (methodology §6.3-§6.6).",
        "gjr_skewt",
        "norn.volatility.garch",
        _GARCH,
        "sec_vol_ewma",
    ),
    _vol(
        "sec_vol_har_rv",
        "Security volatility, HAR-RV",
        "Corsi's HAR on daily, weekly and monthly realized variance; its horizons above "
        "21 sessions are stored at month-ends, blended toward V̄ (methodology §6.8).",
        "har_rv",
        "norn.volatility.har",
        _EWMA_HAR,
        "sec_vol_ewma",
    ),
)

#: The realized estimate's name (:func:`norn.realized.estimates`) to its series code:
#: (pattern, code template, method, unit, what it is).
_REALIZED: tuple[tuple[str, str, str, Unit, str], ...] = (
    (
        r"trailing_total_(\d+)m",
        "sec_ret_total_{}m",
        "trailing_total",
        "log_return",
        "Trailing total log return over {} months, gap returns included (methodology §5.1).",
    ),
    (
        r"trailing_excess_(\d+)m",
        "sec_ret_excess_{}m",
        "trailing_excess",
        "log_return",
        "Trailing log return over {} months in excess of the risk-free rate (§5.1).",
    ),
    (
        r"cc_(\d+)",
        "sec_rv_cc_{}",
        "close_to_close",
        "variance_per_session",
        "Close-to-close variance over the trailing {} sessions, zero mean (§5.2).",
    ),
    (
        r"(ewma)",
        "sec_rv_{}",
        "ewma",
        "variance_per_session",
        "The EWMA variance state, lambda 0.94, as a realized estimate (§5.3).",
    ),
    (
        r"parkinson_(\d+)",
        "sec_rv_pk_{}",
        "parkinson",
        "variance_per_session",
        "Parkinson high-low variance over the trailing {} sessions (§5.4).",
    ),
    (
        r"yang_zhang_(\d+)",
        "sec_rv_yz_{}",
        "yang_zhang",
        "variance_per_session",
        "Yang-Zhang range-based variance over the trailing {} sessions (§5.4).",
    ),
    (
        r"semidev_(\d+)",
        "sec_rv_semidev_{}",
        "semideviation",
        "variance_per_session",
        "Downside semivariance against zero excess return over the trailing {} sessions (§5.5).",
    ),
)


def _realized_match(estimate: str) -> tuple[str, str, Unit, str, str]:
    for pattern, template, method, unit, what in _REALIZED:
        m = re.fullmatch(pattern, estimate)
        if m:
            arg = m.group(1)
            return template.format(arg), method, unit, what.format(arg), arg
    raise ValueError(f"no series code for the realized estimate {estimate!r}")


def realized_code(estimate: str) -> str:
    """The series code of a realized estimate: ``yang_zhang_21`` is ``sec_rv_yz_21``."""
    return _realized_match(estimate)[0]


def realized_series(config: RealizedConfig = REALIZED_V1) -> tuple[SeriesDefinition, ...]:
    """Every realized estimate as a model-independent definition (ADR 0008 decision 3)."""
    out = []
    for estimate in R.estimates(config):
        code, method, unit, what, arg = _realized_match(estimate)
        windowed = arg.isdigit() and not estimate.startswith("trailing_")
        ranged = method in ("parkinson", "yang_zhang")
        history = int(arg) if windowed else (config.ewma.ewma_seed_n if method == "ewma" else None)
        out.append(
            SeriesDefinition(
                code=code,
                name=f"Realized, {estimate.replace('_', ' ')}",
                description=what,
                target="realized",
                level="security",
                method=method,
                unit=unit,
                horizons=(),
                stored_horizons=(),
                cadence="daily",
                definition_ref="norn.realized",
                definition_version="1",
                reads=_BARS if ranged else _PRICES,
                min_history_sessions=history,
                benchmark=None,
            )
        )
    return tuple(out)


#: Every series norn defines, by code.
SERIES: dict[str, SeriesDefinition] = {s.code: s for s in (*VOLATILITY_SERIES, *realized_series())}


def series_status(model: ModelVersion, ref: SeriesRef) -> Status:
    """A model series' status as a registry export states it (ADR 0008 decisions 6-7):
    in a draft, ``candidate``; in a published version the benchmark is ``active`` and a
    challenger ``candidate`` until a later version, published on the evidence that it beat
    the benchmark, makes it active."""
    if model.status == "published" and ref.role == "benchmark":
        return "active"
    return "candidate"


# ---------------------------------------------------------------------------------------
# Model files
# ---------------------------------------------------------------------------------------

MODEL_FILE_VERSION = 1


def model_row(model: ModelVersion) -> dict[str, Any]:
    """The registry's model row: the document, the version, the status and the hash."""
    doc = model.document()
    return {
        "name": doc["name"],
        "version": model.version,
        "model_family": doc["model_family"],
        "start_date": doc["start_date"],
        "status": model.status,
        "config": doc["config"],
        "config_hash": model.checked(),
        "series": doc["series"],
    }


def model_file_text(model: ModelVersion) -> str:
    """A model file's text: the model row under ``model_file_version``."""
    body = {"model_file_version": MODEL_FILE_VERSION, **model_row(model)}
    return json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


_MODEL_KEYS = {
    "model_file_version",
    "name",
    "version",
    "model_family",
    "start_date",
    "status",
    "config",
    "config_hash",
    "series",
}


def load_model_file(path: str | Path) -> ModelVersion:
    """A model version from its file, refused (exit 3) if it is not one, names a series
    norn does not define, or no longer hashes to the ``config_hash`` it records."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read the model file {p}: {exc}", path=str(p)) from exc
    if not isinstance(data, dict) or data.get("model_file_version") != MODEL_FILE_VERSION:
        raise InputError(f"{p}: not a model file (model_file_version {MODEL_FILE_VERSION})")
    if set(data) != _MODEL_KEYS:
        extra, missing = sorted(set(data) - _MODEL_KEYS), sorted(_MODEL_KEYS - set(data))
        raise InputError(f"{p}: unknown keys {extra} or missing {missing}", path=str(p))
    if data["status"] not in ("draft", "published"):
        raise InputError(f"{p}: status must be draft or published", path=str(p))
    if data["model_family"] != "volatility":
        raise InputError(f"{p}: only volatility models are built (VM-A5 builds the others)")
    config = config_from_dict(data["config"])
    if data["start_date"] != config.forecast_origin_start.isoformat():
        raise InputError(
            f"{p}: start_date {data['start_date']} is not the configuration's "
            f"forecast_origin_start {config.forecast_origin_start}: one date, stated once"
        )
    series = data["series"]
    if not isinstance(series, list) or not all(isinstance(s, dict) for s in series):
        raise InputError(f"{p}: series must be a list of objects", path=str(p))
    refs = []
    for s in series:
        if set(s) != {"code", "role", "position", "definition_version"}:
            raise InputError(f"{p}: a series names code, role, position and definition_version")
        if s["code"] not in SERIES:
            raise InputError(f"{p}: norn defines no series {s['code']!r}", series=s["code"])
        if s["role"] not in ("benchmark", "challenger"):
            raise InputError(f"{p}: {s['code']}: role must be benchmark or challenger")
        if s["definition_version"] != SERIES[s["code"]].definition_version:
            raise InputError(
                f"{p}: {s['code']} definition_version {s['definition_version']!r} is not the "
                f"library's {SERIES[s['code']].definition_version!r}"
            )
        refs.append(SeriesRef(s["code"], s["role"], s["position"], s["definition_version"]))
    recorded = data["config_hash"]
    model = ModelVersion(
        name=data["name"],
        version=data["version"],
        model_family="volatility",
        status=data["status"],
        config=config,
        series=tuple(refs),
        published_hash=recorded if data["status"] == "published" else None,
    )
    found = model.computed_hash()
    if found != recorded:
        raise InputError(
            f"{p}: {model.spec} hashes to {found[:12]}, not the {str(recorded)[:12]} the file "
            "records: it was edited, and is not the version it names. A change is a new "
            "version (norn model new)",
            path=str(p),
            config_hash=found,
            recorded=recorded,
        )
    return model


# ---------------------------------------------------------------------------------------
# The registry file
# ---------------------------------------------------------------------------------------


def registry_document(model: ModelVersion, git_sha: str) -> dict[str, Any]:
    """The registry file for ``model``: its series, every realized definition, and its
    model row; refused (exit 4) if fafnir's schema or its stated rules reject it."""
    series = [SERIES[s.code].row(series_status(model, s)) for s in model.series]
    realized_status: Status = "active" if model.status == "published" else "research"
    series += [d.row(realized_status) for d in realized_series(model.config.realized)]
    doc = {
        "registry_version": 1,
        "generated_by": {"tool": "norn", "version": __version__, "git_sha": git_sha},
        "series": series,
        "models": [model_row(model)],
    }
    validate_registry(doc)
    problems = registry_rule_errors(doc)
    if problems:
        raise OutputInvariantError(
            "the registry file breaks rules fafnir's registry sync enforces: "
            + "; ".join(problems[:5]),
            errors=problems,
        )
    return doc


def write_registry(model: ModelVersion, out: Path, git_sha: str) -> dict[str, Any]:
    """Write the registry file, whole or not at all (a temporary file renamed)."""
    doc = registry_document(model, git_sha)
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.", suffix=".partial")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return doc


def add_series() -> NoReturn:
    """Planned: norn series add (VM-A6, norn#30)."""
    planned("VM-A6", "norn series add", 30)


def retire_series() -> NoReturn:
    """Planned: norn series retire (VM-A6, norn#30)."""
    planned("VM-A6", "norn series retire", 30)


def new_model() -> NoReturn:
    """Planned: norn model new (VM-A6, norn#30)."""
    planned("VM-A6", "norn model new", 30)


def publish_model() -> NoReturn:
    """Planned: norn model publish (VM-A6, norn#30)."""
    planned("VM-A6", "norn model publish", 30)
