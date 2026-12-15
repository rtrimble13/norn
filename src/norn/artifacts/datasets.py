"""The datasets of a run artifact: their exact columns, keys, dates and paths (ADR 0006
decisions 4-7, and its amendment of 2026-12-10).

fafnir's manifest schema carries each file's columns as data and does not fix them per
dataset; which columns a dataset has is fafnir's loader's check (VM-A7), against the
store's layout in fafnir's forecast-platform roadmap ("The store") and migration 0059's
tables. This module is norn's side of that layout, stated once:

- **Security-level datasets** go to fafnir's store, one file per dataset and calendar
  year of their dates, sorted by ``security_id``, then date (then series and horizon).
  ``security_realized`` and ``security_target`` are model-independent
  (``<dataset>/year=YYYY/``); ``security_state``, ``security_monthend`` and
  ``security_param`` are a model version's (``<dataset>/model=<name>.<version>/year=YYYY/``).
- **Small tables** sit at the artifact's root, one file each, and are loaded into
  ``forecast.<dataset>``: migration 0059's columns, with a series, aggregate or asset
  class named by its **code** where fafnir's table holds its id, and without the
  columns fafnir supplies itself (``model_id``, ``provenance``, ids it generates,
  ``computed_at``).
- A series is named by its code in every file (``series_code``, or the prefix of the
  state's column groups), never by fafnir's ``series_id`` (CLAUDE.md invariant 16; the
  owner's decision of 2026-12-10). The loader resolves it within the model version.

**Precision** (fafnir ADR 0038 §3-§4). Panel values float32; the next-session state
(``<code>__var_h1``) and every parameter float64; small tables float64 (migration
0059's ``double precision``).

``asset_class_covariance`` (A5-4, norn#22) holds each matrix's packed upper triangle as
rows, not an array column: per series and origin, one row per cell, ``position`` its
index in the packing ((0,0), (0,1) … (0,n−1), (1,1) …), ``row_class_code`` and
``col_class_code`` its classes, and the matrix's ``n_classes``, ``n_months``,
``shrinkage`` (Ledoit–Wolf only) and ``psd_min_eig`` on every row. Every column is flat,
as the manifest's column types are; fafnir's loader gathers a matrix's rows, in
``position`` order, into ``packed_upper``, and its classes, in the order of the
diagonal's rows, into ``classes``. Values are covariances of monthly log returns.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Literal

import pyarrow as pa

from norn._planned import planned

Layout = Literal["model_independent", "model", "small"]

I32 = pa.int32()
I64 = pa.int64()
F32 = pa.float32()
F64 = pa.float64()
DATE = pa.date32()
BOOL = pa.bool_()
STR = pa.string()

#: Every float column is written BYTE_STREAM_SPLIT, every integer and date
#: DELTA_BINARY_PACKED, booleans RLE and strings PLAIN; dictionary encoding is off
#: (fafnir ADR 0038 §4). The manifest records the encoding as written.
ENCODINGS: dict[pa.DataType, str] = {
    F32: "BYTE_STREAM_SPLIT",
    F64: "BYTE_STREAM_SPLIT",
    I32: "DELTA_BINARY_PACKED",
    I64: "DELTA_BINARY_PACKED",
    DATE: "DELTA_BINARY_PACKED",
    BOOL: "RLE",
    STR: "PLAIN",
}

#: A code, as the contract writes one (``$defs.code``).
CODE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


@dataclass(frozen=True)
class Spec:
    """One dataset's file layout.

    ``key``: the columns a row is unique on, and the order the file is sorted in.
    ``date``: the column a row's date is read from: the file's ``date_from`` and
    ``date_to``, and for a security-level file its calendar year. ``not_null``: the
    columns that may never be null (the key's, unless named in ``nullable_key``).
    ``origins``: whether every date must be one of the run's origins (a target or an
    accuracy row is dated by an earlier origin).
    """

    name: str
    layout: Layout
    key: tuple[str, ...]
    date: str
    not_null: frozenset[str]
    origins: bool

    @property
    def security_level(self) -> bool:
        return self.layout != "small"


def _spec(
    name: str,
    layout: Layout,
    key: Sequence[str],
    date_column: str,
    *,
    not_null: Sequence[str] = (),
    nullable_key: Sequence[str] = (),
    origins: bool = True,
) -> Spec:
    required = (set(key) - set(nullable_key)) | set(not_null) | {"run_id"}
    return Spec(name, layout, tuple(key), date_column, frozenset(required), origins)


SPECS: dict[str, Spec] = {
    s.name: s
    for s in (
        _spec(
            "security_realized", "model_independent", ("security_id", "origin_date"), "origin_date"
        ),
        _spec(
            "security_target",
            "model_independent",
            ("security_id", "origin_date", "horizon_sessions"),
            "origin_date",
            not_null=("matured_on", "pending"),
            origins=False,
        ),
        _spec(
            "security_state",
            "model",
            ("security_id", "origin_date"),
            "origin_date",
            not_null=("input_dq",),
        ),
        _spec(
            "security_monthend",
            "model",
            ("security_id", "origin_date", "series_code", "horizon_sessions"),
            "origin_date",
            not_null=("flags", "input_dq"),
        ),
        _spec(
            "security_param",
            "model",
            ("security_id", "series_code", "refit_date", "horizon_sessions"),
            "refit_date",
            nullable_key=("horizon_sessions",),
            not_null=("training_start", "training_end", "n_obs"),
        ),
        _spec(
            "param",
            "small",
            ("series_code", "level", "entity_code", "refit_date"),
            "refit_date",
            not_null=("training_start", "training_end", "n_obs", "params", "converged"),
        ),
        _spec(
            "aggregate_state",
            "small",
            ("series_code", "level", "entity_code", "origin_date"),
            "origin_date",
            not_null=("var_h1", "input_dq", "flags"),
        ),
        _spec(
            "aggregate_forecast",
            "small",
            ("series_code", "level", "entity_code", "origin_date", "horizon_sessions"),
            "origin_date",
            not_null=("variance", "input_dq", "flags"),
        ),
        _spec(
            "cma",
            "small",
            ("series_code", "asset_class_code", "origin_date", "horizon_sessions", "statistic"),
            "origin_date",
            not_null=("value", "assumptions"),
        ),
        _spec(
            "cma_implied",
            "small",
            ("series_code", "asset_class_code", "origin_date"),
            "origin_date",
            not_null=("reference_weight", "in_matrix", "delta"),
        ),
        _spec(
            "asset_class_covariance",
            "small",
            ("series_code", "origin_date", "position"),
            "origin_date",
            not_null=(
                "row_class_code",
                "col_class_code",
                "value",
                "n_classes",
                "n_months",
                "psd_min_eig",
            ),
        ),  # fmt: skip
        _spec(
            "aggregate_target",
            "small",
            ("level", "entity_code", "origin_date", "horizon_sessions"),
            "origin_date",
            not_null=("matured_on", "pending"),
            origins=False,
        ),
        _spec(
            "pending_target",
            "small",
            ("security_id", "origin_date", "horizon_sessions"),
            "origin_date",
            not_null=("delisting_date", "reason"),
            origins=False,
        ),
        _spec(
            "accuracy",
            "small",
            (
                "series_code",
                "horizon_sessions",
                "level",
                "entity_code",
                "slice",
                "origin_month",
                "measure",
                "provenance",
            ),  # fmt: skip
            "origin_month",
            nullable_key=("entity_code",),
            not_null=("n", "n_pending", "n_refused", "n_flagged_input", "complete_through"),
            origins=False,
        ),
        _spec(
            "diagnostic",
            "small",
            ("series_code", "origin_date", "scope", "name", "level", "entity_code"),
            "origin_date",
            nullable_key=("series_code", "origin_date", "level", "entity_code"),
            not_null=("breached",),
        ),
    )
}

#: The datasets whose layout is not fixed yet, with the milestone that fixes it.
PLANNED: dict[str, tuple[str, str, int]] = {}


def _schema(*fields: tuple[str, pa.DataType]) -> pa.Schema:
    return pa.schema([pa.field(n, t) for n, t in (*fields, ("run_id", STR))])


#: The GARCH parameters, κ, the long-run state and the standardized distribution's
#: constants, as ``security_param`` stores them (float64), in the contract example's order.
PARAM_COLUMNS = (
    "mu", "omega", "alpha", "gamma", "beta", "nu", "skew_lambda", "kappa",
    "har_b0", "har_bd", "har_bw", "har_bm",
    "unconditional_var", "long_run_var_shrunk",
    "z_q95", "z_q99", "z_es95", "z_es99",
)  # fmt: skip

_FIXED: dict[str, pa.Schema] = {
    "security_target": _schema(
        ("security_id", I64),
        ("origin_date", DATE),
        ("horizon_sessions", I32),
        ("matured_on", DATE),
        ("realized_log_return", F32),
        ("realized_variance", F32),
        ("pending", BOOL),
        ("pending_reason", STR),
        ("delisting_return_source", STR),
    ),  # fmt: skip
    "security_monthend": _schema(
        ("security_id", I64),
        ("origin_date", DATE),
        ("series_code", STR),
        ("horizon_sessions", I32),
        ("variance", F32),
        ("exp_log_return", F32),
        ("pred_sd", F32),
        ("beta", F32),
        ("rf_component", F32),
        ("erp", F32),
        ("flags", I32),
        ("input_dq", BOOL),
    ),  # fmt: skip
    "security_param": _schema(
        ("security_id", I64),
        ("series_code", STR),
        ("refit_date", DATE),
        ("horizon_sessions", I32),
        ("training_start", DATE),
        ("training_end", DATE),
        ("n_obs", I32),
        *((c, F64) for c in PARAM_COLUMNS),
        ("loglik", F64),
        ("converged", BOOL),
        ("fallback_reason", STR),
    ),  # fmt: skip
    "param": _schema(
        ("series_code", STR),
        ("level", STR),
        ("entity_code", STR),
        ("refit_date", DATE),
        ("training_start", DATE),
        ("training_end", DATE),
        ("n_obs", I32),
        ("params", STR),
        ("loglik", F64),
        ("converged", BOOL),
        ("fallback_reason", STR),
    ),  # fmt: skip
    "aggregate_state": _schema(
        ("series_code", STR),
        ("level", STR),
        ("entity_code", STR),
        ("origin_date", DATE),
        ("var_h1", F64),
        ("refit_date", DATE),
        ("input_dq", BOOL),
        ("flags", I32),
    ),  # fmt: skip
    "aggregate_forecast": _schema(
        ("series_code", STR),
        ("level", STR),
        ("entity_code", STR),
        ("origin_date", DATE),
        ("horizon_sessions", I32),
        ("variance", F64),
        ("long_run_variance", F64),
        ("blend_weight", F64),
        ("input_dq", BOOL),
        ("flags", I32),
    ),  # fmt: skip
    "cma": _schema(
        ("series_code", STR),
        ("asset_class_code", STR),
        ("origin_date", DATE),
        ("horizon_sessions", I32),
        ("statistic", STR),
        ("value", F64),
        ("assumptions", STR),
    ),  # fmt: skip
    "cma_implied": _schema(
        ("series_code", STR),
        ("asset_class_code", STR),
        ("origin_date", DATE),
        ("reference_weight", F64),
        ("in_matrix", BOOL),
        ("weight", F64),
        ("implied_excess", F64),
        ("delta", F64),
    ),  # fmt: skip
    "asset_class_covariance": _schema(
        ("series_code", STR),
        ("origin_date", DATE),
        ("position", I32),
        ("row_class_code", STR),
        ("col_class_code", STR),
        ("value", F64),
        ("n_classes", I32),
        ("n_months", I32),
        ("shrinkage", F64),
        ("psd_min_eig", F64),
    ),  # fmt: skip
    "aggregate_target": _schema(
        ("level", STR),
        ("entity_code", STR),
        ("origin_date", DATE),
        ("horizon_sessions", I32),
        ("matured_on", DATE),
        ("realized_log_return", F64),
        ("realized_variance", F64),
        ("pending", BOOL),
        ("pending_reason", STR),
        ("n_members", I32),
        ("n_members_pending", I32),
    ),  # fmt: skip
    "pending_target": _schema(
        ("security_id", I64),
        ("origin_date", DATE),
        ("horizon_sessions", I32),
        ("delisting_date", DATE),
        ("reason", STR),
    ),  # fmt: skip
    "accuracy": _schema(
        ("series_code", STR),
        ("horizon_sessions", I32),
        ("level", STR),
        ("entity_code", STR),
        ("slice", STR),
        ("origin_month", DATE),
        ("measure", STR),
        ("provenance", STR),
        ("value", F64),
        ("n", I32),
        ("n_pending", I32),
        ("n_refused", I32),
        ("n_flagged_input", I32),
        ("complete_through", DATE),
    ),  # fmt: skip
    "diagnostic": _schema(
        ("series_code", STR),
        ("origin_date", DATE),
        ("scope", STR),
        ("name", STR),
        ("level", STR),
        ("entity_code", STR),
        ("value", F64),
        ("threshold", F64),
        ("breached", BOOL),
    ),  # fmt: skip
}


def _codes(codes: Sequence[str], what: str) -> None:
    bad = [c for c in codes if not CODE.match(c)]
    if bad:
        raise ValueError(f"{what}: {bad} are not codes ({CODE.pattern})")
    if len(set(codes)) != len(codes):
        raise ValueError(f"{what}: a code is named twice in {list(codes)}")
    if not codes:
        raise ValueError(f"{what}: no series")


def realized_schema(codes: Sequence[str]) -> pa.Schema:
    """``security_realized``: one float32 column per realized series, named by its code,
    in the order given (the realized set's)."""
    _codes(codes, "security_realized")
    return _schema(
        ("security_id", I64),
        ("origin_date", DATE),
        *((c, F32) for c in codes),
        ("flags", I32),
    )


@dataclass(frozen=True)
class StateSeries:
    """A series' column group in ``security_state``: its code, and whether it carries
    HAR's own 5- and 21-session values."""

    code: str
    har: bool = False


def state_schema(series: Sequence[StateSeries]) -> pa.Schema:
    """``security_state``: per series, in the model's position order, ``<code>__var_h1``
    (float64), HAR's ``__var_h5`` and ``__var_h21`` (float32), ``__refit``,
    ``__fallback``, ``__fallback_reason`` and ``__flags``; then ``input_dq``."""
    _codes([s.code for s in series], "security_state")
    fields: list[tuple[str, pa.DataType]] = [("security_id", I64), ("origin_date", DATE)]
    for s in series:
        fields.append((f"{s.code}__var_h1", F64))
        if s.har:
            fields += [(f"{s.code}__var_h5", F32), (f"{s.code}__var_h21", F32)]
        fields += [
            (f"{s.code}__refit", DATE),
            (f"{s.code}__fallback", BOOL),
            (f"{s.code}__fallback_reason", STR),
            (f"{s.code}__flags", I32),
        ]
    fields.append(("input_dq", BOOL))
    return _schema(*fields)


def fixed_schema(dataset: str) -> pa.Schema:
    """The columns of a dataset whose layout does not depend on the model's series."""
    if dataset in PLANNED:
        planned(*PLANNED[dataset])
    if dataset not in _FIXED:
        raise KeyError(f"{dataset} has no fixed layout (realized_schema, state_schema)")
    return _FIXED[dataset]


def state_codes(schema: pa.Schema) -> tuple[str, ...]:
    """The series of a ``security_state`` schema, in column order."""
    return tuple(n[: -len("__var_h1")] for n in schema.names if n.endswith("__var_h1"))


def path(dataset: str, run_id: str, *, year: int | None, model_token: str | None) -> str:
    """A file's path inside the artifact, as the contract's patterns require."""
    spec = SPECS[dataset]
    if spec.layout == "small":
        return f"{dataset}.parquet"
    assert year is not None
    if spec.layout == "model_independent":
        return f"{dataset}/year={year:04d}/{run_id}.parquet"
    assert model_token is not None
    return f"{dataset}/model={model_token}/year={year:04d}/{run_id}.parquet"


def model_token(name: str, version: str) -> str:
    """norn's ``model=`` path token, ``<name>.<version>`` (ADR 0006 decision 4)."""
    token = f"{name}.{version}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", token):
        raise ValueError(f"{token!r} cannot be a path token")
    return token


def year_of(day: date) -> int:
    return day.year
