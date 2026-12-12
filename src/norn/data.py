"""Reads from the fafnir warehouse, through duk only (ADR 0006; methodology §3.1).

The one module that may import duk, and it does so lazily, inside
:class:`DukSource`, so norn imports without it. No SQL and no database driver
anywhere in norn. Every read returns a :class:`Read`: an Arrow table, its lineage
block (which the run manifest records) and any supporting tables.

Two sources implement :class:`Source`:

- :class:`DukSource` calls fafnir's reads (``duk.datasource.panels``, ``.db`` and
  ``.factors``) over a database connection on the host. duk ships inside the
  ``fafnir`` distribution, which norn does not declare as a dependency: it is
  installed beside norn on the host. :data:`MIN_FAFNIR` is the oldest release with
  ``panel_bars``; an older one is refused (exit 3).
- :class:`FixtureSource` serves the same columns from Parquet files, filtering each
  file as fafnir's read filters the warehouse. Every test uses it; no test touches a
  database or the network.

:data:`READS` lists every read norn makes, in one place, so the leakage test
(A4-12) can enumerate them and a read added without it fails a test. Each read's
columns are checked against :data:`CONTRACT` on every call (:func:`check_contract`),
from either source.

What duk does not serve is refused, never imitated (CLAUDE.md, invariant 4):

- the bulk read of open error-level DQ flags (fafnir ADR 0042 §1) does not exist in
  duk: :meth:`DukSource.dq_flags` refuses (exit 3). Its columns here are norn's
  proposal for that read;
- duk's ``treasury_rates`` returns no lineage block, so the curve is refused as an
  input until fafnir adds one (methodology §3.1, VM-A5);
- duk's ``calendar_days`` returns rows without a lineage block. The calendar is read
  (every run needs it) and the block norn records says that norn recorded it and that
  the calendar's load state is not identified.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from norn.errors import InputError, ReadGated, ReadUnavailable
from norn.model import AggregatesConfig

#: The oldest fafnir release whose duk has every read norn makes: ``panel_bars``
#: (fafnir ADR 0041) shipped in 3.23.0.
MIN_FAFNIR = (3, 23, 0)

#: fafnir's code for the XNYS calendar in ``ref.trading_calendar``.
CALENDAR_EXCHANGE = "NYSE"

#: Securities per read when a pass covers the whole universe: coverage, the realized
#: estimators and the walk-forward read this many at a time and merge, so memory grows
#: with the batch, never with the universe (performance budgets; A4-17, norn#61). It
#: changes no output, so it is not part of a model's configuration. 50 since A6-4: a
#: worker's batch is mostly its read, and at 100 four workers held 1.1 GB of a year
#: chunk's 1.7 GB peak; at 50 the peak falls by about a fifth, at 1.5% in time.
READ_BATCH_SIZE = 50


def batches(ids: Sequence[int], size: int) -> list[list[int]]:
    """``ids`` in consecutive batches of at most ``size``."""
    if size < 1:
        raise ValueError(f"a batch holds at least one security: {size!r}")
    return [list(ids[k : k + size]) for k in range(0, len(ids), size)]


_UTC_US = pa.timestamp("us", tz="UTC")

#: The columns norn requires of each read, with their Arrow types. A read may carry
#: more (duk's reads do); it may not lack one or carry it in another type.
CONTRACT: dict[str, dict[str, pa.DataType]] = {
    "prices": {
        "security_id": pa.int64(),
        "trade_date": pa.date32(),
        "close_raw": pa.float64(),
        "close_adj": pa.float64(),
        "volume": pa.int64(),
        "total_return": pa.float64(),
        "prev_trade_date": pa.date32(),
        "sessions_spanned": pa.int32(),
        "currency": pa.string(),
        "market_cap": pa.float64(),
        "mcap_known_from": pa.date32(),
    },
    "bars": {
        "security_id": pa.int64(),
        "trade_date": pa.date32(),
        "open_adj": pa.float64(),
        "high_adj": pa.float64(),
        "low_adj": pa.float64(),
        "close_adj": pa.float64(),
        "prev_trade_date": pa.date32(),
        "prev_close_adj": pa.float64(),
        "sessions_spanned": pa.int32(),
        "ohlc_degenerate": pa.bool_(),
    },
    "universe": {
        "security_id": pa.int64(),
        "first_trade_date": pa.date32(),
        "last_trade_date": pa.date32(),
        "delisted_date": pa.date32(),
        "delist_reason": pa.string(),
        "delist_event_date": pa.date32(),
        "share_class_role": pa.string(),
        "statements_security_id": pa.int64(),
        "exchange_code_current": pa.string(),
        "asset_type_current": pa.string(),
        "is_etf_current": pa.bool_(),
        "is_fund_current": pa.bool_(),
        "trading_currency_current": pa.string(),
        "vendor_category_current": pa.string(),
    },
    "attribute_snapshots": {
        "security_id": pa.int64(),
        "snapshot_date": pa.date32(),
        "exchange_code": pa.string(),
        "vendor_category": pa.string(),
        "trading_currency": pa.string(),
        "is_etf": pa.bool_(),
        "is_fund": pa.bool_(),
    },
    "rates": {
        "date": pa.date32(),
        "rate_pct": pa.float64(),
        "vintage_date": pa.date32(),
        "days": pa.int32(),
        "rf_return": pa.float64(),
    },
    "calendar": {
        "date": pa.date32(),
        "is_open": pa.bool_(),
    },
    "treasury_curve": {
        "date": pa.date32(),
        "tenor": pa.string(),
        "tenor_months": pa.int32(),
        "series_code": pa.string(),
        "value": pa.float64(),
        "vintage_date": pa.date32(),
    },
    "statements": {
        "security_id": pa.int64(),
        "statement": pa.string(),
        "item": pa.string(),
        "item_class": pa.string(),
        "period_type": pa.string(),
        "fiscal_date": pa.date32(),
        "value": pa.float64(),
        "version_no": pa.int32(),
        "known_from": pa.date32(),
        "known_to": pa.date32(),
        "knowledge_source": pa.string(),
        "reported_currency": pa.string(),
    },
    "splits": {
        "security_id": pa.int64(),
        "ex_date": pa.date32(),
        "split_ratio": pa.float64(),
    },
    # norn's proposal for the bulk read duk lacks (fafnir ADR 0042 §1): one row per
    # error-level flag on a bar in the range, open or since resolved, so that "open
    # at the origin" can be read from detected_at and resolved_at.
    "dq_flags": {
        "flag_id": pa.int64(),
        "security_id": pa.int64(),
        "trade_date": pa.date32(),
        "check_name": pa.string(),
        "severity": pa.string(),
        "detected_at": _UTC_US,
        "resolved_at": _UTC_US,
    },
    # duk factor specific, the rows norn takes: fu's imputed delisting returns.
    "delisting_returns": {
        "security_id": pa.int64(),
        "date": pa.date32(),
        "run_id": pa.string(),
        "total_return": pa.float64(),
        "return_imputed": pa.bool_(),
    },
    "classification": {
        "security_id": pa.int64(),
        "scheme": pa.string(),
        "code": pa.string(),
        "valid_from": pa.date32(),
        "valid_to": pa.date32(),
        "knowledge_source": pa.string(),
    },
}


@dataclass(frozen=True)
class ReadSpec:
    """One read norn makes: its name here, duk's read, and what dates its rows."""

    #: norn's name: the :class:`Source` method and the :data:`CONTRACT` key.
    name: str
    #: The duk read behind it, as the lineage block names it.
    duk_read: str
    #: The columns that date a row: what the leakage test perturbs after an origin.
    dated_by: tuple[str, ...]
    #: Where duk falls short of what ADR 0006 needs, or None.
    duk_gap: str | None = None
    #: The configuration gate the read waits on, or None.
    gate: str | None = None


#: Every read norn makes (ADR 0006 decision 2, the Phase A reads). The leakage test
#: enumerates this; a Source method that is not here fails a test.
READS: tuple[ReadSpec, ...] = (
    ReadSpec("prices", "panel_prices", ("trade_date",)),
    ReadSpec("bars", "panel_bars", ("trade_date",)),
    ReadSpec(
        "universe",
        "panel_universe",
        ("first_trade_date", "last_trade_date", "delisted_date", "delist_event_date"),
    ),
    ReadSpec("attribute_snapshots", "panel_attribute_snapshots", ("snapshot_date",)),
    ReadSpec("rates", "panel_rates", ("date", "vintage_date")),
    ReadSpec(
        "calendar",
        "calendar_days",
        ("date",),
        duk_gap="calendar_days returns no lineage block; norn records the call",
    ),
    ReadSpec(
        "treasury_curve",
        "treasury_rates",
        ("date", "vintage_date"),
        duk_gap="treasury_rates returns no lineage block; refused until fafnir adds one",
    ),
    ReadSpec("statements", "panel_statements", ("known_from",)),
    ReadSpec(
        "dq_flags",
        "dq_flags",
        ("trade_date", "detected_at", "resolved_at"),
        duk_gap="duk has no bulk read of error-level DQ flags (fafnir ADR 0042 §1)",
    ),
    ReadSpec("delisting_returns", "factor_specific", ("date",)),
    ReadSpec(
        "classification",
        "panel_classification",
        ("valid_from",),
        gate="AggregatesConfig.sectors (fafnir ADR 0028)",
    ),
)


@dataclass
class Read:
    """One read's answer: an Arrow table, its lineage block, and supporting tables."""

    table: pa.Table
    lineage: dict[str, Any]
    extras: dict[str, pa.Table] = field(default_factory=dict)


class Source(Protocol):
    """Every read norn makes, and nothing else (:data:`READS`)."""

    def prices(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read: ...

    def bars(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read: ...

    def universe(
        self, start: date, end: date, security_ids: Sequence[int] | None = None
    ) -> Read: ...

    def attribute_snapshots(
        self, start: date, end: date, security_ids: Sequence[int] | None = None
    ) -> Read: ...

    def rates(self, start: date, end: date) -> Read: ...

    def calendar(self, start: date, end: date) -> Read: ...

    def treasury_curve(self, start: date, end: date, as_of: date) -> Read: ...

    def statements(
        self,
        items: Sequence[str],
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
    ) -> Read: ...

    def dq_flags(
        self, start: date, end: date, security_ids: Sequence[int] | None = None
    ) -> Read: ...

    def delisting_returns(
        self, security_ids: Sequence[int], start: date, end: date, model: str | None = None
    ) -> Read: ...

    def classification(
        self, aggregates: AggregatesConfig, security_ids: Sequence[int] | None = None
    ) -> Read: ...


def check_contract(name: str, table: pa.Table) -> pa.Table:
    """Refuse a table that lacks a required column or carries it in another type."""
    expected = CONTRACT[name]
    problems = []
    for column, kind in expected.items():
        if column not in table.column_names:
            problems.append(f"missing column {column}")
        elif not table.schema.field(column).type.equals(kind):
            problems.append(f"{column} is {table.schema.field(column).type}, expected {kind}")
    if problems:
        raise InputError(
            f"the {name} read does not match norn's contract: " + "; ".join(problems),
            read=name,
            problems=problems,
        )
    return table


def _range(start: date, end: date, read: str) -> None:
    if end < start:
        raise InputError(f"{read}: end date {end} precedes start date {start}")


def _ids(security_ids: Iterable[int] | None) -> list[int] | None:
    if security_ids is None:
        return None
    ids = sorted({int(i) for i in security_ids})
    if not ids:
        raise InputError("security_ids is empty: name at least one, or none")
    return ids


def _check_gate(aggregates: AggregatesConfig) -> None:
    if not aggregates.sectors:
        raise ReadGated(
            "panel_classification is read only when the configuration enables sector "
            "aggregates, and sectors wait on fafnir ADR 0028's point-in-time SIC history "
            "being loaded and reviewed (ADR 0004 decision 6). Today's classification is "
            "never used.",
            read="classification",
            gate="fafnir ADR 0028",
        )


def _refuse_dq_flags() -> ReadUnavailable:
    return ReadUnavailable(
        "duk has no bulk read of the open error-level DQ flags on bars (fafnir ADR 0042 "
        "§1): norn cannot carry input_dq without it, and never reads them another way. "
        "The read is to be added to duk, in fafnir.",
        read="dq_flags",
    )


def _refuse_treasury_curve() -> ReadUnavailable:
    return ReadUnavailable(
        "duk's treasury_rates returns no lineage block, so the Treasury curve is refused "
        "as an input until fafnir adds one (methodology §3.1; VM-A5).",
        read="treasury_curve",
    )


def _version(text: str) -> tuple[int, ...]:
    try:
        return tuple(int(p) for p in text.split(".")[:3])
    except ValueError:
        raise InputError(f"cannot read fafnir's version {text!r}") from None


class DukSource:
    """fafnir's reads through duk, over a database connection on the host (ADR 0006)."""

    def __init__(self, dsn: str) -> None:
        try:
            import fafnir
            from duk.datasource import db, factors, panels
        except ImportError as exc:
            raise InputError(
                "duk is not installed: install the fafnir distribution "
                f"{'.'.join(map(str, MIN_FAFNIR))} or later beside norn (ADR 0006)"
            ) from exc
        if _version(str(fafnir.__version__)) < MIN_FAFNIR:
            raise InputError(
                f"fafnir {fafnir.__version__} lacks reads norn makes (panel_bars, fafnir "
                f"ADR 0041); {'.'.join(map(str, MIN_FAFNIR))} or later is required",
                fafnir_version=str(fafnir.__version__),
            )
        self._fafnir_version = str(fafnir.__version__)
        self._panels = panels
        self._db = db
        self._factors = factors
        self._dsn = dsn

    def _call(self, read: str, fn: Callable[..., Any], **kwargs: Any) -> Any:
        """Call a duk read; duk's refusal becomes an input error (exit 3)."""
        try:
            return fn(dsn=self._dsn, **kwargs)
        except Exception as exc:
            if type(exc).__name__ == "DataSourceError":
                raise InputError(f"duk refused the {read} read: {exc}", read=read) from exc
            raise

    def _panel(self, name: str, fn: Callable[..., Any], **kwargs: Any) -> Read:
        panel = self._call(name, fn, **kwargs)
        extras = dict(getattr(panel, "extras", {}) or {})
        return Read(check_contract(name, panel.table), dict(panel.lineage), extras)

    def prices(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        _range(start, end, "prices")
        return self._panel(
            "prices",
            self._panels.panel_prices,
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
        )

    def bars(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        _range(start, end, "bars")
        return self._panel(
            "bars",
            self._panels.panel_bars,
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
        )

    def universe(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        _range(start, end, "universe")
        return self._panel(
            "universe",
            self._panels.panel_universe,
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
        )

    def attribute_snapshots(
        self, start: date, end: date, security_ids: Sequence[int] | None = None
    ) -> Read:
        _range(start, end, "attribute_snapshots")
        return self._panel(
            "attribute_snapshots",
            self._panels.panel_attribute_snapshots,
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
        )

    def rates(self, start: date, end: date) -> Read:
        _range(start, end, "rates")
        return self._panel("rates", self._panels.panel_rates, start_date=start, end_date=end)

    def calendar(self, start: date, end: date) -> Read:
        """The XNYS calendar's rows. duk's ``calendar_days`` returns no lineage block,
        so norn records the call: the block names what was read and says the
        calendar's load state is not identified."""
        _range(start, end, "calendar")
        rows = self._call(
            "calendar",
            self._db.calendar_days,
            exchange=CALENDAR_EXCHANGE,
            start_date=start,
            end_date=end,
        )
        table = pa.table(
            {
                "date": pa.array([r["date"] for r in rows], pa.date32()),
                "is_open": pa.array([bool(r["is_open"]) for r in rows], pa.bool_()),
                "session_note": pa.array([r.get("session_note") for r in rows], pa.string()),
            }
        )
        lineage = {
            "read": "calendar_days",
            "relations": ["ref.trading_calendar"],
            "sources": [],
            "read_at": datetime.now(UTC).isoformat(),
            "fafnir_version": self._fafnir_version,
            "args": {
                "exchange": CALENDAR_EXCHANGE,
                "start_date": start.isoformat(),
                "end_date": end.isoformat(),
            },
            "recorded_by": "norn",
            "note": (
                "duk's calendar_days returns no lineage block: norn recorded the call, "
                "and the calendar's load state is not identified"
            ),
        }
        return Read(check_contract("calendar", table), lineage)

    def treasury_curve(self, start: date, end: date, as_of: date) -> Read:
        raise _refuse_treasury_curve()

    def statements(
        self,
        items: Sequence[str],
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
    ) -> Read:
        _range(start, end, "statements")
        read = self._panel(
            "statements",
            self._panels.panel_statements,
            items=sorted(set(items)),
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
        )
        if "splits" not in read.extras:
            raise InputError("the statements read returned no splits table")
        check_contract("splits", read.extras["splits"])
        return read

    def dq_flags(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        raise _refuse_dq_flags()

    def delisting_returns(
        self, security_ids: Sequence[int], start: date, end: date, model: str | None = None
    ) -> Read:
        """fu's imputed delisting returns: the rows of ``duk factor specific`` flagged
        ``return_imputed``, for the named securities. The lineage block is duk's
        provenance block as returned, with the fu runs the rows came from."""
        _range(start, end, "delisting_returns")
        ids = _ids(security_ids)
        if ids is None:
            raise InputError("delisting_returns: name the delisted securities")
        panel = self._call(
            "delisting_returns",
            self._factors.factor_specific,
            security_ids=ids,
            start_date=start,
            end_date=end,
            model=model,
        )
        table = check_contract("delisting_returns", panel.table)
        imputed = table.filter(pc.fill_null(table["return_imputed"], False))
        return Read(imputed, dict(panel.lineage))

    def classification(
        self, aggregates: AggregatesConfig, security_ids: Sequence[int] | None = None
    ) -> Read:
        _check_gate(aggregates)
        return self._panel(
            "classification",
            self._panels.panel_classification,
            security_ids=_ids(security_ids),
        )


#: The file each read is served from in a fixture directory.
FIXTURE_FILES: dict[str, str] = {
    "prices": "prices",
    "bars": "bars",
    "universe": "universe",
    "attribute_snapshots": "attribute_snapshots",
    "rates": "rates",
    "calendar": "calendar",
    "treasury_curve": "treasury_vintages",
    "statements": "statements",
    "splits": "splits",
    "dq_flags": "dq_flags",
    "delisting_returns": "factor_specific",
    "classification": "classification",
}


def _day(value: date) -> pa.Scalar:
    return pa.scalar(value, pa.date32())


def _between(column: pa.ChunkedArray, start: date, end: date) -> pa.ChunkedArray:
    return pc.and_(pc.greater_equal(column, _day(start)), pc.less_equal(column, _day(end)))


class FixtureSource:
    """The same reads from Parquet files, for tests and offline research.

    The directory holds one ``NAME.parquet`` per read (:data:`FIXTURE_FILES`), each
    optionally with a ``NAME.lineage.json``. Each read filters its file as fafnir's
    read filters the warehouse; the files hold the read over the fixture's whole
    range. ``treasury_vintages`` holds every vintage of the curve, from which a read
    as of a date is taken. ``dq_flags`` is in norn's proposed columns.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self._tables: dict[str, pa.Table] = {}

    def table(self, name: str) -> pa.Table:
        """The whole file behind read ``name``, checked against its contract."""
        if name in self._tables:
            return self._tables[name]
        path = self.directory / f"{FIXTURE_FILES[name]}.parquet"
        if not path.exists():
            raise InputError(f"fixture read {name} is missing: {path}", read=name)
        table = pq.read_table(path)
        contract = "treasury_curve" if name == "treasury_curve" else name
        self._tables[name] = check_contract(contract, table)
        return self._tables[name]

    def replace(self, name: str, table: pa.Table) -> None:
        """Substitute a read's whole table (a test perturbing an input)."""
        self._tables[name] = check_contract(name, table)

    def _lineage(self, name: str, read: str, args: dict[str, Any]) -> dict[str, Any]:
        path = self.directory / f"{FIXTURE_FILES[name]}.lineage.json"
        block: dict[str, Any]
        if path.exists():
            block = json.loads(path.read_text(encoding="utf-8"))
        else:
            block = {
                "read": read,
                "relations": [f"fixture:{FIXTURE_FILES[name]}.parquet"],
                "sources": [],
                "read_at": "1970-01-01T00:00:00+00:00",
                "fafnir_version": "fixture",
            }
        block["args"] = args
        return block

    @staticmethod
    def _args(start: date, end: date, ids: list[int] | None) -> dict[str, Any]:
        return {"start_date": start.isoformat(), "end_date": end.isoformat(), "security_ids": ids}

    def _dated(
        self, name: str, column: str, start: date, end: date, ids: list[int] | None
    ) -> pa.Table:
        t = self.table(name)
        mask = pc.and_(
            pc.greater_equal(t[column], _day(start)), pc.less_equal(t[column], _day(end))
        )
        if ids is not None:
            mask = pc.and_(mask, pc.is_in(t["security_id"], value_set=pa.array(ids, pa.int64())))
        return t.filter(mask)

    def _traded(self, start: date, end: date, ids: list[int] | None) -> pa.Array:
        """The securities with a bar in the range (or ``ids``): whom a read covers."""
        if ids is not None:
            return pa.array(ids, pa.int64())
        return pc.unique(self._dated("prices", "trade_date", start, end, None)["security_id"])

    def prices(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        _range(start, end, "prices")
        ids = _ids(security_ids)
        table = self._dated("prices", "trade_date", start, end, ids)
        return Read(table, self._lineage("prices", "panel_prices", self._args(start, end, ids)))

    def bars(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        _range(start, end, "bars")
        ids = _ids(security_ids)
        table = self._dated("bars", "trade_date", start, end, ids)
        return Read(table, self._lineage("bars", "panel_bars", self._args(start, end, ids)))

    def universe(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        """Per security with a bar in the range: lifecycle events, today's attributes."""
        _range(start, end, "universe")
        ids = _ids(security_ids)
        traded = pc.unique(self._dated("prices", "trade_date", start, end, ids)["security_id"])
        t = self.table("universe")
        table = t.filter(pc.is_in(t["security_id"], value_set=traded))
        args = self._args(start, end, ids)
        return Read(table, self._lineage("universe", "panel_universe", args))

    def attribute_snapshots(
        self, start: date, end: date, security_ids: Sequence[int] | None = None
    ) -> Read:
        """Each security's row in force on ``start``, dated ``start``, and every change
        recorded after it up to ``end``: fafnir's ``panel_attribute_snapshots``."""
        _range(start, end, "attribute_snapshots")
        ids = _ids(security_ids)
        whom = set(self._traded(start, end, ids).to_pylist())
        rows = sorted(
            (r for r in self.table("attribute_snapshots").to_pylist() if r["security_id"] in whom),
            key=lambda r: (r["security_id"], r["snapshot_date"]),
        )
        kept = []
        for i, r in enumerate(rows):
            if r["snapshot_date"] > end:
                continue
            following = rows[i + 1] if i + 1 < len(rows) else None
            next_date = (
                following["snapshot_date"]
                if following is not None and following["security_id"] == r["security_id"]
                else None
            )
            if r["snapshot_date"] >= start or next_date is None or next_date > start:
                kept.append({**r, "snapshot_date": max(r["snapshot_date"], start)})
        schema = self.table("attribute_snapshots").schema
        table = pa.Table.from_pylist(kept, schema=schema)
        args = self._args(start, end, ids)
        return Read(table, self._lineage("attribute_snapshots", "panel_attribute_snapshots", args))

    def rates(self, start: date, end: date) -> Read:
        _range(start, end, "rates")
        t = self.table("rates")
        mask = _between(t["date"], start, end)
        args = {"start_date": start.isoformat(), "end_date": end.isoformat()}
        return Read(t.filter(mask), self._lineage("rates", "panel_rates", args))

    def calendar(self, start: date, end: date) -> Read:
        _range(start, end, "calendar")
        t = self.table("calendar")
        mask = _between(t["date"], start, end)
        args = {
            "exchange": CALENDAR_EXCHANGE,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
        }
        return Read(t.filter(mask), self._lineage("calendar", "calendar_days", args))

    def treasury_curve(self, start: date, end: date, as_of: date) -> Read:
        """The curve as known on ``as_of``: each observation in the range at its latest
        vintage published on or before ``as_of``, and none first published after it
        (duk ``yc --as-of``)."""
        _range(start, end, "treasury_curve")
        t = self.table("treasury_curve")
        mask = pc.and_(
            pc.and_(pc.greater_equal(t["date"], _day(start)), pc.less_equal(t["date"], _day(end))),
            pc.less_equal(t["vintage_date"], _day(as_of)),
        )
        latest: dict[tuple[Any, Any], dict[str, Any]] = {}
        for r in t.filter(mask).to_pylist():
            key = (r["date"], r["series_code"])
            if key not in latest or r["vintage_date"] > latest[key]["vintage_date"]:
                latest[key] = r
        rows = sorted(latest.values(), key=lambda r: (r["date"], r["tenor_months"]))
        table = pa.Table.from_pylist(rows, schema=t.schema)
        args = {"start_date": start.isoformat(), "end_date": end.isoformat()}
        args["as_of"] = as_of.isoformat()
        return Read(table, self._lineage("treasury_curve", "treasury_rates", args))

    def statements(
        self,
        items: Sequence[str],
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
    ) -> Read:
        """Every version of the named items whose knowledge interval overlaps the
        range, never one known only after ``end``; the splits of the securities
        returned as ``extras["splits"]``."""
        _range(start, end, "statements")
        ids = _ids(security_ids)
        wanted = sorted(set(items))
        if not wanted:
            raise InputError("statements: name at least one item")
        t = self.table("statements")
        known = pc.less_equal(t["known_from"], _day(end))
        open_after = pc.or_kleene(pc.is_null(t["known_to"]), pc.greater(t["known_to"], _day(start)))
        mask = pc.and_kleene(
            pc.and_kleene(known, open_after), pc.is_in(t["item"], value_set=pa.array(wanted))
        )
        if ids is not None:
            mask = pc.and_kleene(
                mask, pc.is_in(t["security_id"], value_set=pa.array(ids, pa.int64()))
            )
        table = t.filter(mask)
        splits = self.table("splits")
        splits = splits.filter(
            pc.is_in(splits["security_id"], value_set=pc.unique(table["security_id"]))
        )
        args = {**self._args(start, end, ids), "items": wanted}
        lineage = self._lineage("statements", "panel_statements", args)
        return Read(table, lineage, {"splits": splits})

    def dq_flags(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        """Every error-level flag on a bar in the range, open or since resolved, in
        norn's proposed columns (the duk read does not exist yet: see the module)."""
        _range(start, end, "dq_flags")
        ids = _ids(security_ids)
        t = self._dated("dq_flags", "trade_date", start, end, ids)
        t = t.filter(pc.equal(t["severity"], "error"))
        args = self._args(start, end, ids)
        return Read(t, self._lineage("dq_flags", "dq_flags", args))

    def delisting_returns(
        self, security_ids: Sequence[int], start: date, end: date, model: str | None = None
    ) -> Read:
        """fu's imputed delisting returns: the extract's rows flagged
        ``return_imputed``, for the named securities, in the range."""
        _range(start, end, "delisting_returns")
        ids = _ids(security_ids)
        if ids is None:
            raise InputError("delisting_returns: name the delisted securities")
        t = self._dated("delisting_returns", "date", start, end, ids)
        t = t.filter(pc.fill_null(t["return_imputed"], False))
        args = {**self._args(start, end, ids), "model": model}
        return Read(t, self._lineage("delisting_returns", "factor_specific", args))

    def classification(
        self, aggregates: AggregatesConfig, security_ids: Sequence[int] | None = None
    ) -> Read:
        _check_gate(aggregates)
        ids = _ids(security_ids)
        t = self.table("classification")
        if ids is not None:
            t = t.filter(pc.is_in(t["security_id"], value_set=pa.array(ids, pa.int64())))
        return Read(
            t, self._lineage("classification", "panel_classification", {"security_ids": ids})
        )
