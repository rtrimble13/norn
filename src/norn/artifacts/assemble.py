"""The engine's tables in the artifact's layout (ADR 0006 decision 4; its amendment of
2026-12-10).

The engine's output is long and keyed by its own names (``RealizedEstimates.values``
with an estimate per column; ``WalkForwardResult`` with a row per origin, security,
method and horizon). The artifact's datasets name every series by its code and hold
the state wide. These functions do that translation and nothing else: no value is
computed here, only moved, cast to the dataset's precision and flagged.

The names are supplied by the caller: which estimate is which realized series, and
which walk-forward method each of a model's series is, in the model's position order.
They are the series library's (A6-6, norn#29); nothing here guesses them.

**Flags** (the manifest declares them, :data:`FLAG_BITS`):

- bit 0 ``fallback``: the value is served by the fallback rule (ADR 0005), its code in
  ``__fallback_reason``. For HAR's state the flag is set if any of its 1-, 5- and
  21-session values is, and the reason is the lowest such horizon's.
- bit 1 ``absent``: a value the row should carry is null: refused, short of history,
  or with no fallback to serve it, and counted in the manifest under its reason.

**input_dq** is supplied by the caller as the (origin, security) pairs flagged by an
open error-level DQ flag in the fit window or at the origin (ADR 0006 decision 2); a
pair not in it is ``false``. The caller cannot supply it without the bulk DQ read,
which ``duk`` lacks (fafnir#395): a run without it refuses (exit 3) in ``norn.data``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.compute as pc

from norn.artifacts import datasets as D
from norn.artifacts.manifest import FlagBit
from norn.realized import RealizedEstimates
from norn.walkforward import Model, WalkForwardResult

FALLBACK = 1 << 0
ABSENT = 1 << 1

FLAG_BITS: tuple[FlagBit, ...] = (
    FlagBit(
        0,
        "fallback",
        "Served by the fallback rule (ADR 0005); its code is the row's fallback_reason.",
    ),
    FlagBit(
        1,
        "absent",
        "A value of the row is null: refused, short of history or with no fallback to "
        "serve it; counted in the manifest under its reason.",
    ),
)  # fmt: skip

#: The horizons ``security_state`` stores per method: the next session, and HAR's own
#: 5- and 21-session values. Horizons from 63 sessions are ``security_monthend``'s.
STATE_HORIZONS = {Model.HAR: (1, 5, 21)}
MONTHEND_FROM = 63

_KEY = ["origin", "security_id"]


@dataclass(frozen=True)
class SeriesMethod:
    """One of a model's series and the walk-forward method that computes it."""

    code: str
    method: Model


def _const(n: int, value: object, type_: pa.DataType) -> pa.Array:
    return pa.array([value] * n, type_) if n else pa.array([], type_)


def _left(base: pa.Table, other: pa.Table, keys: Sequence[str]) -> pa.Table:
    """``other``'s columns for each row of ``base``, in ``base``'s order (a left join on
    ``keys``, which ``other`` holds at most once)."""
    index = pa.array(range(base.num_rows), D.I64)
    left = base.select(list(keys)).append_column("__row", index)
    joined = left.join(other, list(keys), join_type="left outer")
    if joined.num_rows != base.num_rows:
        raise ValueError(f"a key of {list(keys)} repeats in the joined table")
    return joined.sort_by("__row")


def _dq(base: pa.Table, input_dq: pa.Table) -> pa.ChunkedArray:
    """``input_dq`` for each row of ``base`` (origin, security_id)."""
    flagged = input_dq.select(_KEY).group_by(_KEY).aggregate([])
    flagged = flagged.append_column("__dq", _const(flagged.num_rows, True, D.BOOL))
    return pc.fill_null(_left(base, flagged, _KEY)["__dq"], False)


# ---------------------------------------------------------------------------------------
# security_realized
# ---------------------------------------------------------------------------------------


def security_realized(
    estimates: RealizedEstimates, codes: Mapping[str, str], run_id: str
) -> pa.Table:
    """The realized estimates, one float32 column per series named by its code.

    ``codes`` maps an estimate's name (``norn.realized.estimates``) to its series code,
    in the order the columns are written. Every name must be an estimate."""
    values = estimates.values
    unknown = sorted(set(codes) - set(values.schema.names))
    if unknown:
        raise ValueError(f"security_realized: {unknown} are not realized estimates")
    n = values.num_rows
    absent = _const(n, False, D.BOOL)
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        "security_id": values["security_id"],
        "origin_date": values["origin"],
    }
    for name, code in codes.items():
        col = pc.cast(values[name], D.F32)
        columns[code] = col
        absent = pc.or_(absent, pc.is_null(col))
    columns["flags"] = pc.if_else(absent, ABSENT, 0).cast(D.I32)
    columns["run_id"] = _const(n, run_id, D.STR)
    table = pa.table(columns)
    return table.cast(D.realized_schema(list(codes.values())))


# ---------------------------------------------------------------------------------------
# security_state
# ---------------------------------------------------------------------------------------


def _pick(rows: pa.Table, method: Model, horizon: int) -> pa.Table:
    mask = pc.and_(pc.equal(rows["model"], method.value), pc.equal(rows["horizon"], horizon))
    return rows.filter(mask).select([*_KEY, "value", "fallback", "fallback_reason", "training_end"])


def _base(result: WalkForwardResult, methods: Sequence[Model]) -> pa.Table:
    """Every (origin, security) with a row or a counted absence for any method, sorted."""
    names = pa.array([m.value for m in methods])
    parts = [
        t.filter(pc.is_in(t["model"], value_set=names)).select(_KEY)
        for t in (result.rows, result.absent)
    ]
    keys = pa.concat_tables(parts).group_by(_KEY).aggregate([])
    return keys.sort_by([(k, "ascending") for k in _KEY])


def _aligned(base: pa.Table, part: pa.Table, suffix: str) -> pa.Table:
    renamed = part.rename_columns([*_KEY, *(f"{c}{suffix}" for c in part.schema.names[2:])])
    return _left(base, renamed, _KEY)


def security_state(
    result: WalkForwardResult,
    series: Sequence[SeriesMethod],
    input_dq: pa.Table,
    run_id: str,
) -> pa.Table:
    """The daily state of a model's security series, one row per origin and security.

    ``series`` in the model's position order; ``input_dq`` the flagged (origin,
    security_id) pairs (see the module)."""
    base = _base(result, [s.method for s in series])
    n = base.num_rows
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        "security_id": base["security_id"],
        "origin_date": base["origin"],
    }
    for s in series:
        horizons = STATE_HORIZONS.get(s.method, (1,))
        parts = [_aligned(base, _pick(result.rows, s.method, h), f"_{h}") for h in horizons]
        values = [p[f"value_{h}"] for p, h in zip(parts, horizons, strict=True)]
        served = [p[f"fallback_{h}"] for p, h in zip(parts, horizons, strict=True)]
        reasons = [p[f"fallback_reason_{h}"] for p, h in zip(parts, horizons, strict=True)]
        ends = [p[f"training_end_{h}"] for p, h in zip(parts, horizons, strict=True)]
        any_value = _const(n, False, D.BOOL)
        any_null = _const(n, False, D.BOOL)
        any_fallback = _const(n, False, D.BOOL)
        for v, f in zip(values, served, strict=True):
            any_value = pc.or_(any_value, pc.is_valid(v))
            any_null = pc.or_(any_null, pc.is_null(v))
            any_fallback = pc.or_(any_fallback, pc.fill_null(f, False))
        reason = pc.coalesce(
            *(
                pc.if_else(pc.fill_null(f, False), r, pa.scalar(None, D.STR))
                for f, r in zip(served, reasons, strict=True)
            )
        )
        columns[f"{s.code}__var_h1"] = pc.cast(values[0], D.F64)
        if len(horizons) > 1:
            columns[f"{s.code}__var_h5"] = pc.cast(values[1], D.F32)
            columns[f"{s.code}__var_h21"] = pc.cast(values[2], D.F32)
        columns[f"{s.code}__refit"] = pc.coalesce(*ends)
        columns[f"{s.code}__fallback"] = pc.if_else(
            any_value, any_fallback, pa.scalar(None, D.BOOL)
        )
        columns[f"{s.code}__fallback_reason"] = reason
        flags = pc.add(pc.if_else(any_fallback, FALLBACK, 0), pc.if_else(any_null, ABSENT, 0))
        columns[f"{s.code}__flags"] = pc.cast(flags, D.I32)
    columns["input_dq"] = _dq(base, input_dq)
    columns["run_id"] = _const(n, run_id, D.STR)
    schema = D.state_schema([D.StateSeries(s.code, s.method is Model.HAR) for s in series])
    return pa.table(columns).cast(schema)


# ---------------------------------------------------------------------------------------
# security_monthend
# ---------------------------------------------------------------------------------------


def security_monthend(
    result: WalkForwardResult,
    series: Sequence[SeriesMethod],
    input_dq: pa.Table,
    run_id: str,
) -> pa.Table | None:
    """The stored horizons of 63 sessions and more (month-end origins), one row per
    security, origin, series and horizon; ``None`` when the run has none. A horizon
    without a value is not written: it is counted under its reason."""
    codes = {s.method.value: s.code for s in series}
    rows = result.rows.filter(
        pc.and_(
            pc.greater_equal(result.rows["horizon"], MONTHEND_FROM),
            pc.is_in(result.rows["model"], value_set=pa.array(list(codes))),
        )
    )
    n = rows.num_rows
    if n == 0:
        return None
    code = pa.array([codes[m] for m in rows["model"].to_pylist()], D.STR)
    null32 = _const(n, None, D.F32)
    table = pa.table(
        {
            "security_id": rows["security_id"],
            "origin_date": rows["origin"],
            "series_code": code,
            "horizon_sessions": rows["horizon"],
            "variance": pc.cast(rows["value"], D.F32),
            "exp_log_return": null32,
            "pred_sd": null32,
            "beta": null32,
            "rf_component": null32,
            "erp": null32,
            "flags": pc.cast(pc.if_else(rows["fallback"], FALLBACK, 0), D.I32),
            "input_dq": _dq(rows, input_dq),
            "run_id": _const(n, run_id, D.STR),
        }
    )
    return table.cast(D.fixed_schema("security_monthend"))


# ---------------------------------------------------------------------------------------
# security_param
# ---------------------------------------------------------------------------------------

_GARCH_PARAMS = (
    "mu", "omega", "alpha", "gamma", "beta", "nu", "skew_lambda", "kappa",
    "unconditional_var", "z_q95", "z_q99", "z_es95", "z_es99",
)  # fmt: skip
_HAR_PARAMS = {"har_b0": "b0", "har_bd": "b_d", "har_bw": "b_w", "har_bm": "b_m"}


def security_param(
    result: WalkForwardResult, series: Sequence[SeriesMethod], run_id: str
) -> pa.Table | None:
    """Every refit the run made, accepted or not, one row per security, series, refit
    and (HAR) horizon; ``None`` when the run made none.

    An accepted GARCH fit carries its parameters, κ, unconditional variance, the
    standardized distribution's constants and log-likelihood; an accepted HAR
    regression its four coefficients, with ``horizon_sessions`` its horizon. Every row
    carries the month-end's V̄ (``long_run_var_shrunk``), the blend's state, or null
    where it was refused. A refused refit has null parameters and its code in
    ``fallback_reason``. ``converged`` is false only for an optimizer that failed
    (``not_converged``), and null for HAR, which has no optimizer."""
    codes = {s.method.value: s.code for s in series}
    refits = result.refits.filter(pc.is_in(result.refits["model"], value_set=pa.array(list(codes))))
    n = refits.num_rows
    if n == 0:
        return None
    keyed = refits.select(["security_id", "model", "training_end", "horizon"])
    garch = result.params.select(["security_id", "model", "training_end", "loglik", *_GARCH_PARAMS])
    har = result.har_coefficients.select(
        ["security_id", "horizon", "training_end", *_HAR_PARAMS.values()]
    ).append_column("model", _const(result.har_coefficients.num_rows, Model.HAR.value, D.STR))
    anchors = result.anchors.select(["security_id", "month_end", "long_run_var_shrunk"])
    accepted = refits["accepted"]
    with_garch = _left(keyed, garch, ["security_id", "model", "training_end"])
    with_har = _left(keyed, har, ["security_id", "model", "training_end", "horizon"])
    with_anchor = _left(
        refits.select(["security_id", "refit"]).rename_columns(["security_id", "month_end"]),
        anchors,
        ["security_id", "month_end"],
    )

    def accepted_only(col: pa.ChunkedArray) -> pa.ChunkedArray:
        return pc.if_else(accepted, col, pa.scalar(None, col.type))

    is_har = pc.equal(refits["model"], Model.HAR.value)
    columns: dict[str, pa.Array | pa.ChunkedArray] = {
        "security_id": refits["security_id"],
        "series_code": pa.array([codes[m] for m in refits["model"].to_pylist()], D.STR),
        "refit_date": refits["refit"],
        "horizon_sessions": refits["horizon"],
        "training_start": refits["training_start"],
        "training_end": refits["training_end"],
        "n_obs": refits["n_obs"],
    }
    for c in D.PARAM_COLUMNS:
        if c in _HAR_PARAMS:
            columns[c] = accepted_only(with_har[_HAR_PARAMS[c]])
        elif c == "long_run_var_shrunk":
            columns[c] = with_anchor[c]
        else:
            columns[c] = accepted_only(with_garch[c])
    columns["loglik"] = accepted_only(with_garch["loglik"])
    columns["converged"] = pc.if_else(
        is_har,
        pa.scalar(None, D.BOOL),
        pc.not_equal(pc.fill_null(refits["reason"], ""), "not_converged"),
    )
    columns["fallback_reason"] = refits["reason"]
    columns["run_id"] = _const(n, run_id, D.STR)
    return pa.table(columns).cast(D.fixed_schema("security_param"))
