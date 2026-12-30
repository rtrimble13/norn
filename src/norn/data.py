"""Reads from the fafnir warehouse, through duk only (ADR 0006; methodology §3.1).

The one module that may import duk, and it does so lazily, inside
:class:`DukSource`, so norn imports without it. No SQL and no database driver
anywhere in norn. Every read returns a :class:`Read`: an Arrow table, its lineage
block (which the run manifest records) and any supporting tables.

Two sources implement :class:`Source`:

- :class:`DukSource` calls fafnir's reads (``duk.datasource.panels``, ``.db``,
  ``.factors`` and ``.macro``) over a database connection on the host. duk ships inside the
  ``fafnir`` distribution, which norn does not declare as a dependency: it is
  installed beside norn on the host. :data:`MIN_FAFNIR` is the oldest release with
  every read norn makes; an older one is refused (exit 3).
- :class:`FixtureSource` serves the same columns from Parquet files, filtering each
  file as fafnir's read filters the warehouse. Every test uses it; no test touches a
  database or the network.

:data:`READS` lists every read norn makes, in one place, so the leakage test
(A4-12) can enumerate them and a read added without it fails a test. Each read's
columns are checked against :data:`CONTRACT` on every call (:func:`check_contract`),
from either source.

What duk does not serve is refused, never imitated (CLAUDE.md, invariant 4). Every
read norn makes is now a duk read with its own lineage block: the bulk read of DQ
flags on bars (``panel_dq_flags``, fafnir ADR 0042 §1, fafnir#395, 3.46.0), the
curve as known at a date (``panel_treasury_rates``) and the calendar
(``panel_calendar``, both fafnir#396, 3.41.0). The yields the ETF classes' CMAs take
(methodology §8.11) are series of fafnir's indicator registry, read by vintage
(``panel_indicator_vintages``, fafnir ADR 0032).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from norn.errors import InputError, ReadGated
from norn.model import AggregatesConfig

#: The oldest fafnir release whose duk has every read norn makes: ``panel_dq_flags``
#: (fafnir ADR 0042 §1, fafnir#395) shipped in 3.46.0, after ``panel_bars`` (3.23.0)
#: and ``panel_calendar`` and ``panel_treasury_rates`` (3.41.0); ``panel_prices``
#: without the market cap in 3.92.0 (norn#110).
MIN_FAFNIR = (3, 92, 0)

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
        "volume_factor": pa.float64(),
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
    "yields": {
        "code": pa.string(),
        "obs_date": pa.date32(),
        "period_end": pa.date32(),
        "realtime_start": pa.date32(),
        "value": pa.float64(),
        "available_on": pa.date32(),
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
    # duk's panel_dq_flags (fafnir ADR 0042 §1), in the columns norn proposed: one row
    # per error-level flag on a bar in the range, open or since resolved, so that
    # "open at the origin" is read from detected_at and resolved_at.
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
    # fu's model versions and their factors, in position order: which version is in
    # production, and what each row and column of its covariance is.
    "factor_models": {
        "model_name": pa.string(),
        "model_version": pa.string(),
        "model_status": pa.string(),
        "config_hash": pa.string(),
        "published_at": _UTC_US,
        "position": pa.int32(),
        "factor_code": pa.string(),
        "role": pa.string(),
    },
    # duk factor specific again, the columns fu's risk forecasts are scored from.
    "factor_risk": {
        "security_id": pa.int64(),
        "date": pa.date32(),
        "run_id": pa.string(),
        "covered": pa.bool_(),
        "specific_return": pa.float64(),
        "specific_risk": pa.float64(),
        "specific_risk_structural": pa.bool_(),
    },
    # One session's cross-section; the model's styles are float64 columns beside these.
    "factor_exposures": {
        "security_id": pa.int64(),
        "date": pa.date32(),
        "run_id": pa.string(),
        "industry_code": pa.string(),
    },
    # One session's matrix, labelled: a float64 column per factor beside ``factor``.
    "factor_covariance": {
        "factor": pa.string(),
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


#: The ``prices`` columns a read with ``market_cap=False`` does not have (norn#110):
#: fafnir computes no market cap for it, and its volume factor goes with it.
MARKET_CAP_COLUMNS = frozenset(
    {
        "volume_factor",
        "currency",
        "shares_outstanding",
        "share_factor",
        "market_cap",
        "mcap_fiscal_date",
        "mcap_known_from",
    }
)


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


#: Every read norn makes (ADR 0006 decision 2, the Phase A reads, and fu's model, risk,
#: exposures and covariance, which the evaluation report scores: A8-6). The leakage test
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
    ReadSpec("calendar", "panel_calendar", ("date",)),
    ReadSpec("treasury_curve", "panel_treasury_rates", ("date", "vintage_date")),
    ReadSpec("yields", "panel_indicator_vintages", ("available_on",)),
    ReadSpec("statements", "panel_statements", ("known_from",)),
    ReadSpec("dq_flags", "panel_dq_flags", ("trade_date", "detected_at", "resolved_at")),
    ReadSpec("delisting_returns", "factor_specific", ("date",)),
    ReadSpec("factor_models", "factor_models", ("published_at",)),
    ReadSpec("factor_risk", "factor_specific", ("date",)),
    ReadSpec("factor_exposures", "factor_exposures", ("date",)),
    ReadSpec("factor_covariance", "factor_covariance", ("date",)),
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

    def prices(
        self,
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
        *,
        market_cap: bool = True,
    ) -> Read: ...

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

    def yields(self, codes: Sequence[str], start: date, end: date, as_of: date) -> Read: ...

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

    def factor_models(self) -> Read: ...

    def factor_risk(
        self, security_ids: Sequence[int], start: date, end: date, model: str
    ) -> Read: ...

    def factor_exposures(self, day: date, model: str) -> Read: ...

    def factor_covariance(self, day: date, model: str) -> Read: ...

    def classification(
        self, aggregates: AggregatesConfig, security_ids: Sequence[int] | None = None
    ) -> Read: ...


def check_contract(name: str, table: pa.Table, without: frozenset[str] = frozenset()) -> pa.Table:
    """Refuse a table that lacks a required column or carries it in another type.
    ``without`` names the columns this call of the read did not ask for."""
    expected = CONTRACT[name]
    problems = []
    for column, kind in expected.items():
        if column in without:
            continue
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
            from duk.datasource import factors, macro, panels
        except ImportError as exc:
            raise InputError(
                "duk is not installed: install the fafnir distribution "
                f"{'.'.join(map(str, MIN_FAFNIR))} or later beside norn (ADR 0006)"
            ) from exc
        if _version(str(fafnir.__version__)) < MIN_FAFNIR:
            raise InputError(
                f"fafnir {fafnir.__version__} lacks reads norn makes (panel_prices without "
                f"the market cap, norn#110); {'.'.join(map(str, MIN_FAFNIR))} or later is required",
                fafnir_version=str(fafnir.__version__),
            )
        self._fafnir_version = str(fafnir.__version__)
        self._panels = panels
        self._factors = factors
        self._macro = macro
        self._dsn = dsn

    def _call(self, read: str, fn: Callable[..., Any], **kwargs: Any) -> Any:
        """Call a duk read; duk's refusal becomes an input error (exit 3)."""
        try:
            return fn(dsn=self._dsn, **kwargs)
        except Exception as exc:
            if type(exc).__name__ == "DataSourceError":
                raise InputError(f"duk refused the {read} read: {exc}", read=read) from exc
            raise

    def _panel(
        self,
        name: str,
        fn: Callable[..., Any],
        without: frozenset[str] = frozenset(),
        **kwargs: Any,
    ) -> Read:
        panel = self._call(name, fn, **kwargs)
        extras = dict(getattr(panel, "extras", {}) or {})
        return Read(check_contract(name, panel.table, without), dict(panel.lineage), extras)

    def prices(
        self,
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
        *,
        market_cap: bool = True,
    ) -> Read:
        """The bars' closes and total returns. ``market_cap`` False asks duk to leave out
        :data:`MARKET_CAP_COLUMNS`, in about a third of the time: every other column is
        the same to the bit (fafnir ADR 0025, amendment of 2026-12-30)."""
        _range(start, end, "prices")
        asked: dict[str, Any] = {} if market_cap else {"market_cap": False}
        return self._panel(
            "prices",
            self._panels.panel_prices,
            without=frozenset() if market_cap else MARKET_CAP_COLUMNS,
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
            **asked,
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
        """The XNYS calendar's rows, with duk's lineage block: the calendar's state,
        a digest of every row of the venue, since no ingestion run loads it."""
        _range(start, end, "calendar")
        return self._panel(
            "calendar",
            self._panels.panel_calendar,
            start_date=start,
            end_date=end,
            exchange=CALENDAR_EXCHANGE,
        )

    def treasury_curve(self, start: date, end: date, as_of: date) -> Read:
        """The curve from ``start`` to ``end`` as known at ``as_of``: each value at its
        latest vintage on or before it, nothing first published after it."""
        _range(start, end, "treasury_curve")
        return self._panel(
            "treasury_curve",
            self._panels.panel_treasury_rates,
            start_date=start,
            end_date=end,
            as_of=as_of,
        )

    def yields(self, codes: Sequence[str], start: date, end: date, as_of: date) -> Read:
        """Every vintage of the yield series ``codes`` (FRED's codes, in fafnir's
        indicator registry) observed from ``start`` to ``end`` and available **before**
        ``as_of`` (fafnir ADR 0032). A code the registry does not hold is refused."""
        _range(start, end, "yields")
        return self._panel(
            "yields",
            self._macro.panel_indicator_vintages,
            codes=sorted(set(codes)),
            as_of=as_of,
            start_date=start,
            end_date=end,
        )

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
        """Every error-level flag on a bar in the range, open or since resolved: the
        consumer decides "open at t" from ``detected_at`` and ``resolved_at``."""
        _range(start, end, "dq_flags")
        return self._panel(
            "dq_flags",
            self._panels.panel_dq_flags,
            start_date=start,
            end_date=end,
            security_ids=_ids(security_ids),
            min_severity="error",
        )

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

    def factor_models(self) -> Read:
        """fu's registered model versions, one row per version and factor."""
        return self._panel("factor_models", self._factors.factor_models)

    def factor_risk(self, security_ids: Sequence[int], start: date, end: date, model: str) -> Read:
        """fu's one-day specific risk and specific return per security and session, from
        each session's current run; no row where fu has none."""
        _range(start, end, "factor_risk")
        return self._panel(
            "factor_risk",
            self._factors.factor_specific,
            security_ids=_ids(security_ids),
            start_date=start,
            end_date=end,
            model=model,
        )

    def factor_exposures(self, day: date, model: str) -> Read:
        """fu's exposures at the close of ``day``, every security of its cross-section."""
        return self._panel(
            "factor_exposures", self._factors.factor_exposures, date=day, model=model
        )

    def factor_covariance(self, day: date, model: str) -> Read:
        """fu's daily factor covariance in force on ``day``. The block's ``as_of`` is the
        session it was made at, which may be earlier. An empty table when fu had made none
        by then, which duk refuses in words that name it; any other refusal stands."""
        try:
            return self._panel(
                "factor_covariance", self._factors.factor_covariance, date=day, model=model
            )
        except InputError as exc:
            if "no factor covariance of" not in str(exc):
                raise
        return Read(NO_COVARIANCE, _no_covariance(day, model, self._fafnir_version))

    def classification(
        self, aggregates: AggregatesConfig, security_ids: Sequence[int] | None = None
    ) -> Read:
        _check_gate(aggregates)
        return self._panel(
            "classification",
            self._panels.panel_classification,
            security_ids=_ids(security_ids),
        )


#: What a covariance read holds when fu had made none by the day asked.
NO_COVARIANCE = pa.table({"factor": pa.array([], pa.string())})


def _no_covariance(day: date, model: str, version: str) -> dict[str, Any]:
    return {
        "read": "factor_covariance",
        "run_ids": [],
        "notes": [f"no factor covariance on or before {day}"],
        "as_of": None,
        "read_at": "1970-01-01T00:00:00+00:00",
        "fafnir_version": version,
        "args": {"date": day.isoformat(), "model": model},
    }


#: The file each read is served from in a fixture directory.
FIXTURE_FILES: dict[str, str] = {
    "prices": "prices",
    "bars": "bars",
    "universe": "universe",
    "attribute_snapshots": "attribute_snapshots",
    "rates": "rates",
    "calendar": "calendar",
    "treasury_curve": "treasury_vintages",
    "yields": "yield_vintages",
    "statements": "statements",
    "splits": "splits",
    "dq_flags": "dq_flags",
    "delisting_returns": "factor_specific",
    "factor_models": "factor_models",
    "factor_risk": "factor_specific",
    "factor_exposures": "factor_exposures",
    "factor_covariance": "factor_covariance",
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
    ``factor_covariance`` holds every session's matrix, dated and with its run.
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

    def prices(
        self,
        start: date,
        end: date,
        security_ids: Sequence[int] | None = None,
        *,
        market_cap: bool = True,
    ) -> Read:
        _range(start, end, "prices")
        ids = _ids(security_ids)
        table = self._dated("prices", "trade_date", start, end, ids)
        args = self._args(start, end, ids)
        if not market_cap:
            table = table.select([c for c in table.column_names if c not in MARKET_CAP_COLUMNS])
            args["market_cap"] = False
        return Read(table, self._lineage("prices", "panel_prices", args))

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
        return Read(t.filter(mask), self._lineage("calendar", "panel_calendar", args))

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
        return Read(table, self._lineage("treasury_curve", "panel_treasury_rates", args))

    def yields(self, codes: Sequence[str], start: date, end: date, as_of: date) -> Read:
        """The vintages of ``codes`` in the observation range available before ``as_of``,
        as fafnir's ``panel_indicator_vintages`` serves them; a code the file does not
        hold is refused, as an unregistered one is."""
        _range(start, end, "yields")
        t = self.table("yields")
        wanted = sorted(set(codes))
        unknown = sorted(set(wanted) - set(t["code"].to_pylist()))
        if unknown:
            raise InputError(f"fixture read yields has no series {unknown}", read="yields")
        mask = pc.and_(_between(t["obs_date"], start, end), pc.less(t["available_on"], _day(as_of)))
        table = t.filter(pc.and_(mask, pc.is_in(t["code"], value_set=pa.array(wanted))))
        args: dict[str, Any] = {"codes": wanted, "as_of": as_of.isoformat()}
        args |= {"start_date": start.isoformat(), "end_date": end.isoformat()}
        return Read(table, self._lineage("yields", "panel_indicator_vintages", args))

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
        return Read(t, self._lineage("dq_flags", "panel_dq_flags", args))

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

    def factor_models(self) -> Read:
        return Read(
            self.table("factor_models"), self._lineage("factor_models", "factor_models", {})
        )

    def factor_risk(self, security_ids: Sequence[int], start: date, end: date, model: str) -> Read:
        _range(start, end, "factor_risk")
        ids = _ids(security_ids)
        t = self._dated("factor_risk", "date", start, end, ids)
        args = {**self._args(start, end, ids), "model": model}
        return Read(t, self._runs(self._lineage("factor_risk", "factor_specific", args), t))

    def factor_exposures(self, day: date, model: str) -> Read:
        t = self._dated("factor_exposures", "date", day, day, None)
        args = {"date": day.isoformat(), "model": model}
        return Read(t, self._runs(self._lineage("factor_exposures", "factor_exposures", args), t))

    def factor_covariance(self, day: date, model: str) -> Read:
        """The latest matrix made on or before ``day``, as duk's read picks it."""
        t = self.table("factor_covariance")
        t = t.filter(pc.less_equal(t["date"], _day(day)))
        if t.num_rows == 0:
            return Read(NO_COVARIANCE, _no_covariance(day, model, "fixture"))
        made = pc.max(t["date"])
        t = t.filter(pc.equal(t["date"], made))
        args = {"date": day.isoformat(), "model": model}
        lineage = self._runs(self._lineage("factor_covariance", "factor_covariance", args), t)
        lineage["as_of"] = made.as_py().isoformat()
        return Read(t.drop_columns(["date", "run_id"]), lineage)

    @staticmethod
    def _runs(lineage: dict[str, Any], table: pa.Table) -> dict[str, Any]:
        """A fu read's block names the fu runs its rows came from."""
        lineage["run_ids"] = sorted(set(table["run_id"].to_pylist()))
        return lineage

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
