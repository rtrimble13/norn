#!/usr/bin/env python3
# ruff: noqa: E501  (the README tables it writes are wider than code)
"""Generate the golden fixture (test strategy, test 9) from a committed seed.

Synthetic data only: no real ticker and no real data. 50 securities over the XNYS
sessions from 2022-01-03 to 2025-01-31 (773): 504 sessions of warm-up for a fit, then
the origins of 2024 and January 2025 with their 13 month-end refits, so the short
horizons mature inside the fixture and the 126- and 252-session targets are still
open at its end. Every number is drawn from ``SEED`` with NumPy's PCG64; two runs
write identical bytes, and the files are never edited by hand.

    python scripts/make_golden_fixture.py               # writes tests/fixtures/golden/
    python scripts/make_golden_fixture.py --out DIR     # somewhere else (the tests)

It writes three things (the layout is in the README it writes beside them):

- ``reads/``: every read norn makes, in the columns of duk's read over the fixture's
  whole range, each with a lineage block: what ``norn.data.FixtureSource`` serves.
  ``reads/prices.parquet`` and ``reads/bars.parquet`` are the expected bulk reads
  fafnir's CI holds ``panel_prices`` and ``panel_bars`` to, on the seed;
- ``seed/``: the database seed for fafnir's CI: the facts behind the reads (the
  security master, raw unadjusted bars, corporate actions, statements, the DTB3 and
  DGS observations with their vintages, attribute snapshots, DQ flags, the calendar,
  SIC intervals), in a documented layout fafnir maps onto its own tables;
- ``README.md`` and ``SHA256SUMS``.

The hard cases (test strategy, test 9), by security:

====  =======================================================================
1003  a 2-for-1 split (ex 2023-06-15): one total return across it
1004  quarterly cash dividends: total versus price return
1005  bankruptcy (NASDAQ), last bar 2024-06-14; fu's imputed return (-0.55, flagged
      ``return_imputed``) on 2024-06-17 in ``reads/factor_specific.parquet``; no exposures
1006  merger, last bar 2024-08-30, event recorded 2024-09-04; no fu return: pending
1007  a stale stretch: 8 repeated closes 2024-03-11..2024-03-20, each bar with an open
      error-level ``stale`` DQ flag
1008  an error-level ``outlier`` DQ flag detected 2024-02-12, resolved 2024-02-20
1009  the planted failed fit: GJR-skew-t ``nonstationary`` (see below)
1010  a short history: first bar 2023-09-01, under 504 sessions at every origin
1011  a shorter one: first bar 2024-10-01, under 63 valid returns until January; a
      screened return: +600% on 2024-11-04 (a bad print), reversed the next session
1012  a halt: no bars 2024-04-09..2024-04-11, a gap return over 4 sessions; an open
      warn-level ``gap`` flag (not error-level: not an input flag)
1013  one one-trade bar (open = high = low = close) on 2024-05-20, used as printed
1014  error-level ``outlier`` flags after the leakage test's t*: on the bar of
      2024-06-20, detected 2024-07-02 and resolved 2024-07-10; on 2024-08-15, open
1015  a secondary share class (its statements are 1035's): no market cap
1016  preferred stock, 1017 an ADR: out of scope by type
1020  a venue change recorded in the attribute snapshot (NASDAQ to NYSE, 2024-10-01)
1041  an equity ETF with quarterly distributions (an asset-class proxy)
1042  a bond ETF (an asset-class proxy)
1043  an ETF that closes: last bar 2024-09-30
1044  a mutual fund priced at NAV: every bar open = high = low = close, ``no_range``
1045  a mutual fund converted to an ETF on 2024-09-16, NAV bars until then: today's
      attributes say ETF, the snapshot says fund until then; before the first snapshot its type is today's
      (the ``instrument_type_current`` limitation made concrete)
1046  an international equity ETF
1047  a security with no category and no fund flag: ``type_unknown``
====  =======================================================================

The attribute snapshot begins on 2024-07-01 (``SNAPSHOT_START``), standing in for
fafnir ADR 0030's first snapshot, so both regimes of ADR 0004 decision 4 are in the
fixture; 1005, gone before it, is typed from ``*_current`` throughout.

**The planted failed fit (1009).** Its excess log returns follow a GJR(1,1) process
with Hansen skew-t innovations (ω = 2e-6, α = 0, γ = 0.22, β = 0.89, ν = 6, skew
λ = −0.5): ``arch``'s constraint α + γ/2 + β < 1 binds, and under the fitted
skewness κ = E[z²·1{z<0}] ≈ 0.65 > ½, so the fitted persistence φ = α + β + γκ is
at least 1 at every month-end refit: the GJR-skew-t fit fails with reason
``nonstationary`` (methodology §6.7) and takes the fallback rule. The GARCH-t fit
of the same series is not planted to fail. ``tests/test_golden_fixture.py`` fits it
with ``arch`` at every refit and holds φ ≥ 1.

The market cap follows ``mart.fn_daily_market_cap`` as of fafnir 3.28.0: the raw close
times the shares of the latest balance sheet in force (``known_from`` ≤ d <
``known_to``, ended within 730 days), put in d's share terms by the share splits with
``known_from`` < ex-date ≤ d and rounded to a whole share, times a share factor of 1.
Adjusted prices follow ``fafnir.ingest.adjustments``: a split num:den multiplies
earlier prices by den/num and volumes by num/den; a cash dividend D multiplies
earlier prices by (P − D)/P, P the raw close on the last bar before the ex-date. The
risk-free return follows ``mart.fn_risk_free``.

**The fu run** (``FU_IDS``). ``fu_golden@1`` is in production, with a market factor, two
industries and two styles, over 2024-05-01 to 2025-01-30: exposures and specific risk
from the first session, a covariance from 2024-06-03, so May has none, and nothing for
the last session of the fixture. Factor returns, exposures and the seeds of the two
EWMAs are drawn from a stream of their own (``[SEED, FU_STREAM]``); a specific return is
the session's total return less the previous close's exposures times the factor returns;
specific risk is an EWMA of its squares with an 84-session half-life, the covariance one
of the factor returns' products at 126. 1010's specific risk is flagged structural
(a short history), 1021 leaves fu's coverage on 2024-12-16, a row with ``covered`` false
and no risk, and 1006's rows end with its last bar.

**The real and corporate yields** (methodology §8.11), as fafnir's indicator registry
serves them: ``DFII5`` and ``DFII7`` every weekday, published the next day, and
``HQMCB7YR`` once a month, published on the 10th of the next. Drawn from a stream of
their own (``[SEED, YIELD_STREAM]``). ``DFII7`` of 2024-05-28 is revised on 2024-05-30,
and the corporate yield of 2024-08 is late: published on 2024-12-20. They are not in the
seed: fafnir's own tests hold the indicator reads.

What the seed does not hold: a factor run artifact made by fu itself (the test strategy
asks for one). The four ``factor_*`` files are in the columns of ``duk``'s reads, enough
for norn; the artifact needs fu run on the fixture and is open.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal, localcontext
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from arch.univariate import SkewStudent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import nyse_sessions  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "golden"
SEED = 20261207
FIRST = date(2022, 1, 3)
LAST = date(2025, 1, 31)
CALENDAR_FIRST = date(2021, 11, 1)
CALENDAR_LAST = date(2026, 12, 31)
RATES_FIRST = date(2021, 10, 1)
SNAPSHOT_START = date(2024, 7, 1)
READ_AT = "2025-01-31T23:00:00+00:00"
#: The fu run the factor files name (synthetic).
FU_RUN_ID = str(uuid.uuid5(uuid.NAMESPACE_URL, "norn:golden-fixture:fu-run"))
FU_STREAM = 2026
#: The yields' stream: beside the others, so nothing drawn before them moves.
YIELD_STREAM = 811
FU_FIRST, FU_LAST = date(2024, 5, 1), date(2025, 1, 30)
FU_COVARIANCE_FIRST = date(2024, 6, 3)
FU_EXIT = (1021, date(2024, 12, 16))
FU_IDS = (1001, 1002, 1003, 1004, 1006, 1008, 1010, 1013, 1014, 1018, 1019, 1021, 1022)
FU_FACTORS = (
    ("market", "market"),
    ("tech", "industry"),
    ("banks", "industry"),
    ("size", "style"),
    ("momentum", "style"),
)
#: 1009's own random stream, ``[SEED, PLANTED_STREAM]``. Its true persistence under κ
#: is above 1, so most streams' variance runs away within the fixture; this one stays
#: within ±8% a day, and the fit fails at every refit (tests/test_golden_fixture.py).
PLANTED_STREAM = 1014
FU_IMPUTED_RETURN = -0.55  # fu's distressed NASDAQ imputation (fu DelistingRule)

#: The Treasury tenors in the fixture: part of the curve (the gaps are deliberate).
TENORS = (
    ("DGS3MO", "month3", 3, 0.05),
    ("DGS2", "year2", 24, 0.10),
    ("DGS5", "year5", 60, 0.30),
    ("DGS10", "year10", 120, 0.55),
    ("DGS20", "year20", 240, 0.85),
    ("DGS30", "year30", 360, 0.80),
)

STOCK_CATEGORY = "Domestic Common Stock"


@dataclass
class Spec:
    """One synthetic security."""

    sid: int
    kind: str  # stock, etf, fund, preferred, adr, unknown
    category: str | None
    exchange: str = "NYSE"
    first: date = FIRST
    last: date = LAST
    role: str = "own"
    statements_sid: int | None = None
    delist: tuple[str, date, date, int | None] | None = None
    statements: bool = False
    splits: dict[date, tuple[int, int]] = field(default_factory=dict)
    dividend_months: tuple[int, ...] = ()
    dividend_day: int = 15
    dividend_yield: float = 0.0
    nav: bool = False  # every bar open = high = low = close
    nav_until: date | None = None  # NAV bars before this day (a fund converted to an ETF)

    @property
    def is_etf(self) -> bool:
        return self.kind == "etf"

    @property
    def is_fund(self) -> bool:
        return self.kind == "fund"

    @property
    def asset_type(self) -> str:
        return {"etf": "etf", "fund": "fund"}.get(self.kind, "equity")


def specs() -> list[Spec]:
    out: dict[int, Spec] = {}
    for sid in range(1001, 1041):
        exchange = "NASDAQ" if sid % 3 == 0 else "NYSE"
        out[sid] = Spec(sid, "stock", STOCK_CATEGORY, exchange=exchange, statements=True)
    for sid in range(1047, 1051):
        out[sid] = Spec(sid, "stock", STOCK_CATEGORY, statements=True)
    out[1003].splits = {date(2023, 6, 15): (2, 1)}
    out[1004].dividend_months, out[1004].dividend_yield = (2, 5, 8, 11), 0.008
    out[1005].exchange = "NASDAQ"
    out[1005].last = date(2024, 6, 14)
    out[1005].delist = ("bankruptcyliquidation", date(2024, 6, 17), date(2024, 6, 17), None)
    out[1006].last = date(2024, 8, 30)
    out[1006].delist = ("acquisitionby", date(2024, 8, 30), date(2024, 9, 4), 1020)
    out[1010].first = date(2023, 9, 1)
    out[1011].first = date(2024, 10, 1)
    out[1015].role, out[1015].statements_sid = "secondary", 1035
    out[1015].category, out[1015].statements = "Domestic Common Stock Secondary Class", False
    out[1035].category = "Domestic Common Stock Primary Class"
    out[1016].kind, out[1016].category = "preferred", "Domestic Preferred Stock"
    out[1016].statements = False
    out[1017].kind, out[1017].category, out[1017].statements = "adr", "ADR Common Stock", False
    out[1020].exchange = "NYSE"  # today's; NASDAQ until the snapshot records the move
    out[1047].kind, out[1047].category, out[1047].statements = "unknown", None, False
    out[1041] = Spec(1041, "etf", "ETF", exchange="NYSEARCA", dividend_months=(3, 6, 9, 12))
    out[1041].dividend_day, out[1041].dividend_yield = 20, 0.0035
    out[1042] = Spec(1042, "etf", "ETF", exchange="NYSEARCA")
    out[1043] = Spec(1043, "etf", "ETF", exchange="NYSEARCA", last=date(2024, 9, 30))
    out[1043].delist = ("voluntarydelisting", date(2024, 10, 1), date(2024, 10, 1), None)
    out[1044] = Spec(1044, "fund", None, exchange="NASDAQ", nav=True, dividend_months=(12,))
    out[1044].dividend_yield = 0.02
    out[1045] = Spec(1045, "etf", "ETF", exchange="NYSEARCA", nav_until=date(2024, 9, 16))
    out[1046] = Spec(1046, "etf", "ETF", exchange="NYSEARCA")
    for s in out.values():
        if s.statements and s.statements_sid is None:
            s.statements_sid = s.sid
    return [out[k] for k in sorted(out)]


# --------------------------------------------------------------------------- simulation


def garch_t(
    rng: np.random.Generator, n: int, var: float, alpha: float, beta: float, nu: float
) -> np.ndarray:
    """A GARCH(1,1) path with unit-variance Student-t shocks and unconditional
    variance ``var``, after a burn-in."""
    burn = 250
    z = rng.standard_t(nu, n + burn) * math.sqrt((nu - 2) / nu)
    omega = var * (1 - alpha - beta)
    s2, out = var, np.empty(n + burn)
    for t in range(n + burn):
        out[t] = math.sqrt(s2) * z[t]
        s2 = omega + alpha * out[t] ** 2 + beta * s2
    return out[burn:]


def gjr_skewt(rng: np.random.Generator, n: int) -> np.ndarray:
    """1009's series: GJR(1,1) with Hansen skew-t shocks, persistent past 1 under κ."""
    omega, alpha, gamma, beta, nu, lam = 2e-6, 0.0, 0.22, 0.89, 6.0, -0.5
    z = SkewStudent().ppf(rng.uniform(size=n), np.array([nu, lam]))
    s2, out = 4e-4, np.empty(n)
    for t in range(n):
        out[t] = math.sqrt(s2) * z[t]
        s2 = omega + (alpha + gamma * (out[t] < 0)) * out[t] ** 2 + beta * s2
    return out


def log_returns(
    rng: np.random.Generator, specs_: list[Spec], n: int
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, float]]]:
    """Per security, a log total return for every fixture session, and its levels."""
    daily = 1 / 252
    market = garch_t(rng, n, 0.17**2 * daily, 0.08, 0.90, 6.0) + 0.0003
    out: dict[int, np.ndarray] = {}
    levels: dict[int, dict[str, float]] = {}
    for s in specs_:
        beta = rng.uniform(0.6, 1.4)
        vol = rng.uniform(0.18, 0.45)
        a = rng.uniform(0.04, 0.09)
        b = min(rng.uniform(0.86, 0.93), 0.95 - a)
        nu = rng.uniform(5.0, 10.0)
        idio = garch_t(rng, n, vol**2 * daily, a, b, nu)
        price0 = float(rng.uniform(12.0, 150.0))
        shares0 = float(np.exp(rng.normal(18.5, 1.2)))
        levels[s.sid] = {"price0": price0, "shares0": shares0, "vol": vol}
        if s.sid == 1009:
            out[s.sid] = gjr_skewt(np.random.default_rng([SEED, PLANTED_STREAM]), n) + 0.0003
        elif s.sid == 1041:
            out[s.sid] = market + rng.normal(0, 0.002, n)
        elif s.sid == 1042:
            out[s.sid] = garch_t(rng, n, 0.05**2 * daily, 0.05, 0.92, 8.0) + 0.0001
        elif s.sid in (1043, 1046):
            out[s.sid] = 0.85 * market + garch_t(rng, n, 0.12**2 * daily, 0.05, 0.9, 8.0)
        elif s.sid in (1044, 1045):
            out[s.sid] = 0.95 * market + rng.normal(0, 0.03 / math.sqrt(252), n)
        else:
            out[s.sid] = beta * market + idio
    return out, levels


# --------------------------------------------------------------------------- prices


def cents(x: float) -> float:
    return float(Decimal(repr(x)).quantize(Decimal("0.01"), ROUND_HALF_UP))


@dataclass
class RawBar:
    day: date
    open: float
    high: float
    low: float
    close: float
    volume: int


def first_session_on_or_after(sessions: list[date], day: date) -> date:
    return next(d for d in sessions if d >= day)


def corporate_actions(specs_: list[Spec], sessions: list[date]) -> dict[int, list[dict[str, Any]]]:
    """Splits as declared; dividend ex-dates (amounts are set while pricing)."""
    out: dict[int, list[dict[str, Any]]] = {}
    for s in specs_:
        acts = [
            {"action_type": "split", "ex_date": d, "num": num, "den": den}
            for d, (num, den) in s.splits.items()
        ]
        for year in range(FIRST.year, LAST.year + 1):
            for month in s.dividend_months:
                if date(year, month, s.dividend_day) > LAST:
                    continue
                ex = first_session_on_or_after(sessions, date(year, month, s.dividend_day))
                if s.first < ex <= min(s.last, LAST):
                    acts.append({"action_type": "dividend", "ex_date": ex, "amount": None})
        out[s.sid] = sorted(acts, key=lambda a: (a["ex_date"], a["action_type"]))
    return out


def raw_bars(
    rng: np.random.Generator,
    s: Spec,
    r: np.ndarray,
    level: dict[str, float],
    sessions: list[date],
    actions: list[dict[str, Any]],
) -> list[RawBar]:
    """The security's unadjusted bars, built so that the adjusted close's return is
    the drawn log return (up to rounding to the cent)."""
    index = {d: i for i, d in enumerate(sessions)}
    halted = {date(2024, 4, 9), date(2024, 4, 10), date(2024, 4, 11)} if s.sid == 1012 else set()
    stale = (
        {d for d in sessions if date(2024, 3, 11) <= d <= date(2024, 3, 20)}
        if s.sid == 1007
        else set()
    )
    one_trade = {date(2024, 5, 20)} if s.sid == 1013 else set()
    if s.sid == 1011:  # a +600% print, reversed the next session
        k = index[date(2024, 11, 4)]
        r = r.copy()
        r[k] += math.log(7.0)
        r[k + 1] -= math.log(7.0)
    sigma = level["vol"] / math.sqrt(252)
    latent = np.cumsum(r)
    by_day = {a["ex_date"]: a for a in actions}
    shares = level["shares0"]
    bars: list[RawBar] = []
    anchor_close = anchor_latent = 0.0
    for d in sessions:
        if d < s.first or d > s.last or d in halted:
            continue
        i = index[d]
        if not bars:  # the first bar: a price level, no return
            anchor_close, anchor_latent = cents(level["price0"]), float(latent[i])
            base, prev = anchor_close, anchor_close
            close = anchor_close
        else:
            prev = bars[-1].close
            base = anchor_close
        act = by_day.get(d) if bars else None
        if act is not None and act["action_type"] == "split":
            base = anchor_close * act["den"] / act["num"]
            shares *= act["num"] / act["den"]
        elif act is not None and act["action_type"] == "dividend":
            act["amount"] = cents(prev * s.dividend_yield)
            base = anchor_close - act["amount"]
        if d in stale:
            bars.append(RawBar(d, prev, prev, prev, prev, 0))
            continue
        if bars:
            close = cents(base * math.exp(float(latent[i]) - anchor_latent))
            anchor_close, anchor_latent = close, float(latent[i])
        if s.nav or (s.nav_until is not None and d < s.nav_until) or d in one_trade:
            volume = 100 if d in one_trade else 0
            bars.append(RawBar(d, close, close, close, close, volume))
            continue
        opened = cents(base * math.exp(rng.normal(0, 0.3 * sigma)))
        high = cents(max(opened, close) * math.exp(abs(rng.normal(0, 0.5 * sigma))))
        low = max(0.01, cents(min(opened, close) * math.exp(-abs(rng.normal(0, 0.5 * sigma)))))
        volume = 0 if s.kind == "fund" else int(shares * rng.uniform(0.002, 0.012))
        bars.append(RawBar(d, opened, high, low, close, volume))
    return bars


def factors(
    bars: list[RawBar], actions: list[dict[str, Any]]
) -> tuple[list[Decimal], list[Decimal]]:
    """The cumulative price and volume factor of each bar (fafnir's adjustments)."""
    per_price: dict[date, Decimal] = {}
    per_volume: dict[date, Decimal] = {}
    with localcontext() as ctx:
        ctx.prec = 28
        for a in actions:
            ex = a["ex_date"]
            if a["action_type"] == "split":
                num, den = Decimal(a["num"]), Decimal(a["den"])
                per_price[ex] = per_price.get(ex, Decimal(1)) * den / num
                per_volume[ex] = per_volume.get(ex, Decimal(1)) * num / den
        for a in actions:
            if a["action_type"] == "dividend":
                prior = [b.close for b in bars if b.day < a["ex_date"]]
                p = Decimal(repr(prior[-1]))
                amount = Decimal(repr(a["amount"]))
                per_price[a["ex_date"]] = per_price.get(a["ex_date"], Decimal(1)) * (p - amount) / p
        price, volume = [], []
        for b in bars:
            fp, fv = Decimal(1), Decimal(1)
            for ex, f in per_price.items():
                if ex > b.day:
                    fp *= f
            for ex, f in per_volume.items():
                if ex > b.day:
                    fv *= f
            price.append(fp)
            volume.append(fv)
    return price, volume


# --------------------------------------------------------------------------- statements


def quarter_ends(start: date, end: date) -> list[date]:
    out = []
    for year in range(start.year, end.year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            d = date(year, month, day)
            if start <= d <= end:
                out.append(d)
    return out


def statements(
    rng: np.random.Generator,
    specs_: list[Spec],
    levels: dict[int, dict[str, float]],
    actions: dict[int, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Quarterly statement versions of each own-class common stock, known 40 days after
    the quarter; 1001's 2023-06-30 shares restated on 2023-11-20."""
    rows = []
    for s in specs_:
        if not s.statements:
            continue
        lv = levels[s.sid]
        split_dates = [
            (a["ex_date"], a["num"] / a["den"])
            for a in actions[s.sid]
            if a["action_type"] == "split"
        ]
        pays = s.dividend_yield > 0
        for q, fiscal in enumerate(quarter_ends(date(2021, 6, 30), date(2024, 12, 31))):
            known = fiscal + timedelta(days=40)
            if known > LAST or fiscal < s.first - timedelta(days=120) or fiscal > s.last:
                continue
            shares = round(lv["shares0"] * 0.997**q)
            for ex, ratio in split_dates:
                if ex <= fiscal:
                    shares = round(shares * ratio)
            cap = lv["shares0"] * lv["price0"]
            values = {
                ("balance_sheet", "shares_outstanding", "share_count"): float(shares),
                ("income", "net_income_common", "flow"): round(
                    cap * 0.012 * float(rng.normal(1.0, 0.3)), 2
                ),
                ("cash_flow", "dividends_paid", "flow"): (
                    round(-cap * s.dividend_yield, 2) if pays else 0.0
                ),
                ("cash_flow", "net_equity_issuance", "flow"): round(
                    -cap * 0.002 * float(rng.uniform(0.5, 1.5)), 2
                ),
            }
            for (statement, item, item_class), value in values.items():
                row = {
                    "security_id": s.sid,
                    "statement": statement,
                    "item": item,
                    "item_class": item_class,
                    "period_type": "quarter",
                    "fiscal_date": fiscal,
                    "fiscal_year": fiscal.year,
                    "fiscal_period": f"Q{(fiscal.month - 1) // 3 + 1}",
                    "value": value,
                    "version_no": 1,
                    "known_from": known,
                    "known_to": None,
                    "knowledge_source": "filed",
                    "reported_currency": "USD",
                }
                restated = s.sid == 1001 and item == "shares_outstanding"
                if restated and fiscal == date(2023, 6, 30):
                    again = date(2023, 11, 20)
                    rows.append({**row, "known_to": again})
                    row = {**row, "value": float(round(value * 1.01)), "version_no": 2}
                    row["known_from"] = again
                rows.append(row)
    return sorted(
        rows,
        key=lambda r: (
            r["security_id"],
            r["statement"],
            r["item"],
            r["fiscal_date"],
            r["known_from"],
        ),
    )


def market_caps(
    s: Spec, bars: list[RawBar], rows: list[dict[str, Any]], actions: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """``mart.fn_daily_market_cap`` per bar (see the module docstring)."""
    counts = [r for r in rows if r["security_id"] == s.sid and r["item"] == "shares_outstanding"]
    splits = [
        (a["ex_date"], Decimal(a["num"]) / Decimal(a["den"]))
        for a in actions
        if a["action_type"] == "split"
    ]
    out = []
    for b in bars:
        live = [
            r
            for r in counts
            if r["known_from"] <= b.day
            and (r["known_to"] is None or b.day < r["known_to"])
            and r["fiscal_date"] >= b.day - timedelta(days=730)
            and r["value"] > 0
        ]
        if not live:
            out.append(
                {
                    "shares_outstanding": None,
                    "share_factor": None,
                    "market_cap": None,
                    "mcap_fiscal_date": None,
                    "mcap_known_from": None,
                }
            )
            continue
        v = sorted(live, key=lambda r: (r["fiscal_date"], r["known_from"]), reverse=True)[0]
        with localcontext() as ctx:
            ctx.prec = 28
            ratio = Decimal(1)
            for ex, rr in splits:
                if v["known_from"] < ex <= b.day:
                    ratio *= rr
            so = (Decimal(repr(v["value"])) * ratio).quantize(Decimal(1), ROUND_HALF_UP)
            cap = Decimal(repr(b.close)) * so
        out.append(
            {
                "shares_outstanding": float(so),
                "share_factor": 1.0,
                "market_cap": float(cap),
                "mcap_fiscal_date": v["fiscal_date"],
                "mcap_known_from": v["known_from"],
            }
        )
    return out


# --------------------------------------------------------------------------- rates


def dtb3(rng: np.random.Generator, days: list[date]) -> list[float]:
    """A synthetic 3-month bill rate (percent): rising through 2022, flat, then easing."""
    out, level = [], 0.05
    for d in days:
        if d < date(2023, 7, 1):
            target = 0.05 + 5.2 * (d - RATES_FIRST).days / (date(2023, 7, 1) - RATES_FIRST).days
        elif d < date(2024, 9, 1):
            target = 5.25
        else:
            target = 5.25 - 1.0 * (d - date(2024, 9, 1)).days / 150
        level = 0.7 * level + 0.3 * target + float(rng.normal(0, 0.01))
        out.append(round(max(level, 0.01), 2))
    return out


def risk_free(calendar: list[date], obs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``mart.fn_risk_free``: the latest observation published before each session."""
    rows = []
    published = sorted(obs, key=lambda o: (o["obs_date"], o["vintage_date"]))
    for k, d in enumerate(calendar):
        if not FIRST <= d <= LAST:
            continue
        prev, prev2 = calendar[k - 1], calendar[k - 2]
        known = [o for o in published if o["vintage_date"] < d]
        o = max(known, key=lambda o: (o["obs_date"], o["vintage_date"]))
        days = (d - prev).days
        price = 1 - o["value"] / 100 * 91 / 360
        rows.append(
            {
                "date": d,
                "series_code": "DTB3",
                "rate_pct": o["value"],
                "rate_obs_date": o["obs_date"],
                "vintage_date": o["vintage_date"],
                "vintage_source": o["vintage_source"],
                "rate_carried": o["obs_date"] < prev2,
                "days": days,
                "rf_return": (1 / price) ** (days / 91) - 1,
            }
        )
    return rows


# --------------------------------------------------------------------------- writing

SCHEMAS: dict[str, list[tuple[str, pa.DataType]]] = {
    "prices": [
        ("security_id", pa.int64()),
        ("trade_date", pa.date32()),
        ("close_raw", pa.float64()),
        ("close_adj", pa.float64()),
        ("price_factor", pa.float64()),
        ("volume", pa.int64()),
        ("volume_factor", pa.float64()),
        ("total_return", pa.float64()),
        ("prev_trade_date", pa.date32()),
        ("sessions_spanned", pa.int32()),
        ("currency", pa.string()),
        ("shares_outstanding", pa.float64()),
        ("share_factor", pa.float64()),
        ("market_cap", pa.float64()),
        ("mcap_fiscal_date", pa.date32()),
        ("mcap_known_from", pa.date32()),
    ],
    "bars": [
        ("security_id", pa.int64()),
        ("trade_date", pa.date32()),
        ("open_adj", pa.float64()),
        ("high_adj", pa.float64()),
        ("low_adj", pa.float64()),
        ("close_adj", pa.float64()),
        ("close_raw", pa.float64()),
        ("price_factor", pa.float64()),
        ("volume", pa.int64()),
        ("prev_trade_date", pa.date32()),
        ("prev_close_adj", pa.float64()),
        ("sessions_spanned", pa.int32()),
        ("ohlc_degenerate", pa.bool_()),
    ],
    "universe": [
        ("security_id", pa.int64()),
        ("first_trade_date", pa.date32()),
        ("last_trade_date", pa.date32()),
        ("delisted_date", pa.date32()),
        ("delist_reason", pa.string()),
        ("delist_event_date", pa.date32()),
        ("acquirer_security_id", pa.int64()),
        ("survivorship_complete_from", pa.date32()),
        ("share_class_role", pa.string()),
        ("statements_security_id", pa.int64()),
        ("minted_by", pa.string()),
        ("symbol_current", pa.string()),
        ("company_name_current", pa.string()),
        ("exchange_code_current", pa.string()),
        ("asset_type_current", pa.string()),
        ("is_etf_current", pa.bool_()),
        ("is_fund_current", pa.bool_()),
        ("is_actively_trading_current", pa.bool_()),
        ("country_current", pa.string()),
        ("trading_currency_current", pa.string()),
        ("reported_currency_current", pa.string()),
        ("vendor_category_current", pa.string()),
        ("vendor_exchange_current", pa.string()),
        ("cik_current", pa.string()),
    ],
    "attribute_snapshots": [
        ("security_id", pa.int64()),
        ("snapshot_date", pa.date32()),
        ("exchange_code", pa.string()),
        ("vendor_category", pa.string()),
        ("trading_currency", pa.string()),
        ("is_etf", pa.bool_()),
        ("is_fund", pa.bool_()),
    ],
    "rates": [
        ("date", pa.date32()),
        ("series_code", pa.string()),
        ("rate_pct", pa.float64()),
        ("rate_obs_date", pa.date32()),
        ("vintage_date", pa.date32()),
        ("vintage_source", pa.string()),
        ("rate_carried", pa.bool_()),
        ("days", pa.int32()),
        ("rf_return", pa.float64()),
    ],
    "calendar": [("date", pa.date32()), ("is_open", pa.bool_()), ("session_note", pa.string())],
    "yield_vintages": [
        ("code", pa.string()),
        ("obs_date", pa.date32()),
        ("period_end", pa.date32()),
        ("realtime_start", pa.date32()),
        ("value", pa.float64()),
        ("available_on", pa.date32()),
    ],
    "treasury_vintages": [
        ("date", pa.date32()),
        ("tenor", pa.string()),
        ("tenor_months", pa.int32()),
        ("series_code", pa.string()),
        ("value", pa.float64()),
        ("vintage_date", pa.date32()),
        ("vintage_source", pa.string()),
    ],
    "statements": [
        ("security_id", pa.int64()),
        ("statement", pa.string()),
        ("item", pa.string()),
        ("item_class", pa.string()),
        ("period_type", pa.string()),
        ("fiscal_date", pa.date32()),
        ("fiscal_year", pa.int32()),
        ("fiscal_period", pa.string()),
        ("value", pa.float64()),
        ("version_no", pa.int32()),
        ("known_from", pa.date32()),
        ("known_to", pa.date32()),
        ("knowledge_source", pa.string()),
        ("reported_currency", pa.string()),
    ],
    "splits": [
        ("security_id", pa.int64()),
        ("ex_date", pa.date32()),
        ("split_ratio", pa.float64()),
    ],
    "dq_flags": [
        ("flag_id", pa.int64()),
        ("security_id", pa.int64()),
        ("trade_date", pa.date32()),
        ("check_name", pa.string()),
        ("severity", pa.string()),
        ("detected_at", pa.timestamp("us", tz="UTC")),
        ("resolved_at", pa.timestamp("us", tz="UTC")),
    ],
    "factor_specific": [
        ("security_id", pa.int64()),
        ("date", pa.date32()),
        ("run_id", pa.string()),
        ("covered", pa.bool_()),
        ("in_estu", pa.bool_()),
        ("total_return", pa.float64()),
        ("return_imputed", pa.bool_()),
        ("specific_return", pa.float64()),
        ("specific_risk", pa.float64()),
        ("specific_risk_structural", pa.bool_()),
        ("regression_weight", pa.float64()),
    ],
    "factor_models": [
        ("model_name", pa.string()),
        ("model_version", pa.string()),
        ("model_status", pa.string()),
        ("model_family", pa.string()),
        ("config_hash", pa.string()),
        ("start_date", pa.date32()),
        ("published_at", pa.timestamp("us", tz="UTC")),
        ("position", pa.int32()),
        ("factor_code", pa.string()),
        ("factor_name", pa.string()),
        ("role", pa.string()),
    ],
    "factor_exposures": [
        ("security_id", pa.int64()),
        ("date", pa.date32()),
        ("run_id", pa.string()),
        ("in_estu", pa.bool_()),
        ("covered", pa.bool_()),
        ("industry_code", pa.string()),
        *((code, pa.float64()) for code, role in FU_FACTORS if role == "style"),
    ],
    "factor_covariance": [
        ("date", pa.date32()),
        ("run_id", pa.string()),
        ("factor", pa.string()),
        *((code, pa.float64()) for code, _ in FU_FACTORS),
    ],
    "classification": [
        ("security_id", pa.int64()),
        ("scheme", pa.string()),
        ("code", pa.string()),
        ("valid_from", pa.date32()),
        ("valid_to", pa.date32()),
        ("knowledge_source", pa.string()),
        ("source_ref", pa.string()),
        ("ff49_code", pa.int16()),
        ("ff49_name", pa.string()),
        ("model_industry", pa.string()),
    ],
    # the seed's own tables
    "seed_calendar": [
        ("exchange_code", pa.string()),
        ("trade_date", pa.date32()),
        ("is_open", pa.bool_()),
    ],
    "seed_daily_bars": [
        ("security_id", pa.int64()),
        ("trade_date", pa.date32()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.int64()),
    ],
    "seed_corporate_actions": [
        ("security_id", pa.int64()),
        ("action_type", pa.string()),
        ("ex_date", pa.date32()),
        ("split_numerator", pa.float64()),
        ("split_denominator", pa.float64()),
        ("split_kind", pa.string()),
        ("dividend_amount", pa.float64()),
        ("pay_date", pa.date32()),
    ],
    "seed_economic_observations": [
        ("series_code", pa.string()),
        ("obs_date", pa.date32()),
        ("value", pa.float64()),
        ("vintage_date", pa.date32()),
        ("vintage_source", pa.string()),
    ],
    "seed_dq_flags": [
        ("flag_id", pa.int64()),
        ("security_id", pa.int64()),
        ("trade_date", pa.date32()),
        ("check_name", pa.string()),
        ("severity", pa.string()),
        ("record_key", pa.string()),
        ("detected_at", pa.timestamp("us", tz="UTC")),
        ("resolved_at", pa.timestamp("us", tz="UTC")),
    ],
}

#: The duk read behind each file in reads/ (the lineage block's ``read``).
DUK_READS = {
    "prices": "panel_prices",
    "bars": "panel_bars",
    "universe": "panel_universe",
    "attribute_snapshots": "panel_attribute_snapshots",
    "rates": "panel_rates",
    "calendar": "panel_calendar",
    "treasury_vintages": "panel_treasury_rates",
    "yield_vintages": "panel_indicator_vintages",
    "statements": "panel_statements",
    "splits": "panel_statements",
    "dq_flags": "panel_dq_flags",
    "factor_specific": "factor_specific",
    "factor_models": "factor_models",
    "factor_exposures": "factor_exposures",
    "factor_covariance": "factor_covariance",
    "classification": "panel_classification",
}


def table(schema: str, rows: list[dict[str, Any]]) -> pa.Table:
    fields = SCHEMAS[schema]
    columns = {name: pa.array([r[name] for r in rows], kind) for name, kind in fields}
    return pa.table(columns, schema=pa.schema(fields))


def write(path: Path, t: pa.Table) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, path, compression="zstd", compression_level=9, use_dictionary=False)


def write_read(out: Path, name: str, rows: list[dict[str, Any]]) -> None:
    write(out / "reads" / f"{name}.parquet", table(name, rows))
    lineage = {
        "read": DUK_READS[name],
        "relations": [f"fixture:{name}.parquet"],
        "sources": [],
        "read_at": READ_AT,
        "fafnir_version": "fixture",
        "args": {},
    }
    text = json.dumps(lineage, indent=1, sort_keys=True) + "\n"
    (out / "reads" / f"{name}.lineage.json").write_text(text, encoding="utf-8")


def at(day: date, hour: int = 23) -> datetime:
    return datetime(day.year, day.month, day.day, hour, 0, tzinfo=UTC)


def yield_vintages(days: list[date]) -> list[dict[str, Any]]:
    """DFII5 and DFII7 on ``days`` and HQMCB7YR of every month they span, by vintage."""
    rng = np.random.default_rng([SEED, YIELD_STREAM])

    def row(code: str, day: date, end: date, value: float, published: date) -> dict[str, Any]:
        return {
            "code": code,
            "obs_date": day,
            "period_end": end,
            "realtime_start": published,
            "value": round(value, 2),
            "available_on": published,
        }

    rows = []
    level = 1.6
    for d in days:
        level += float(rng.normal(0.0, 0.03)) + 0.01 * (1.9 - level)
        for code, spread in (("DFII5", 0.0), ("DFII7", 0.08)):
            value = level + spread + float(rng.normal(0.0, 0.01))
            rows.append(row(code, d, d, value, d + timedelta(days=1)))
            if code == "DFII7" and d == date(2024, 5, 28):  # a revised vintage
                rows.append(row(code, d, d, value + 0.05, date(2024, 5, 30)))
    for first in sorted({d.replace(day=1) for d in days}):
        after = (first + timedelta(days=31)).replace(day=1)
        published = after + timedelta(days=9)
        if first == date(2024, 8, 1):  # a late month
            published = date(2024, 12, 20)
        value = 4.9 + float(rng.normal(0.0, 0.15))
        rows.append(row("HQMCB7YR", first, after - timedelta(days=1), value, published))
    return sorted(rows, key=lambda r: (r["code"], r["obs_date"], r["realtime_start"]))


def fu_run(
    price_rows: list[dict[str, Any]], sessions: list[date]
) -> dict[str, list[dict[str, Any]]]:
    """The synthetic fu run (module docstring): the rows of the four factor files, but
    1005's extract."""
    rng = np.random.default_rng([SEED, FU_STREAM])
    days = [d for d in sessions if FU_FIRST <= d <= FU_LAST]
    returns = {(r["security_id"], r["trade_date"]): r["total_return"] for r in price_rows}
    codes = [code for code, _ in FU_FACTORS]
    k, n = len(codes), len(FU_IDS)
    styles = rng.normal(0, 1, (n, 2))
    scale = np.array([0.009, 0.004, 0.005, 0.003, 0.004])
    factor_returns = rng.normal(0, 1, (len(days), k)) * scale
    covariance = np.diag(scale**2)
    variance = rng.uniform(0.012, 0.025, n) ** 2
    slow, fast = 0.5 ** (1 / 126), 0.5 ** (1 / 84)
    specific, exposures, matrices = [], [], []
    x = np.zeros((n, k))
    for t, d in enumerate(days):
        f = factor_returns[t]
        covariance = slow * covariance + (1 - slow) * np.outer(f, f)
        before = x
        styles = styles + rng.normal(0, 0.02, styles.shape)
        industry = [1 + i % 2 for i in range(n)]
        x = np.zeros((n, k))
        x[:, 0], x[:, 3:] = 1.0, styles
        x[np.arange(n), industry] = 1.0
        for i, sid in enumerate(FU_IDS):
            r = returns.get((sid, d))
            if r is None or (sid == FU_EXIT[0] and d > FU_EXIT[1]):
                continue
            gone = (sid, d) == FU_EXIT
            own = None if t == 0 else float(r - math.fsum(before[i] * f))
            if own is not None:
                variance[i] = fast * variance[i] + (1 - fast) * own**2
            row = {"security_id": sid, "date": d, "run_id": FU_RUN_ID, "covered": not gone,
                   "in_estu": not gone}  # fmt: skip
            specific.append(
                {
                    **row,
                    "total_return": r,
                    "return_imputed": False,
                    "specific_return": own,
                    "specific_risk": None if gone else math.sqrt(variance[i]),
                    "specific_risk_structural": None if gone else sid == 1010,
                    "regression_weight": 1.0,
                }
            )
            exposures.append(
                {
                    **row,
                    "industry_code": None if gone else codes[industry[i]],
                    "size": None if gone else float(styles[i, 0]),
                    "momentum": None if gone else float(styles[i, 1]),
                }
            )
        if d >= FU_COVARIANCE_FIRST:
            for j, code in enumerate(codes):
                values = {c: float(covariance[j, m]) for m, c in enumerate(codes)}
                matrices.append({"date": d, "run_id": FU_RUN_ID, "factor": code, **values})
    config = hashlib.sha256(json.dumps(FU_FACTORS).encode()).hexdigest()
    models = [
        {
            "model_name": "fu_golden",
            "model_version": "1",
            "model_status": "production",
            "model_family": "equity_factor",
            "config_hash": config,
            "start_date": FU_FIRST,
            "published_at": at(date(2024, 12, 2)),
            "position": j,
            "factor_code": code,
            "factor_name": code,
            "role": role,
        }
        for j, (code, role) in enumerate(FU_FACTORS)
    ]
    by_security = ("security_id", "date")
    return {
        "factor_models": models,
        "factor_specific": sorted(specific, key=lambda r: [r[c] for c in by_security]),
        "factor_exposures": sorted(exposures, key=lambda r: [r[c] for c in by_security]),
        "factor_covariance": matrices,
    }


def generate(out: Path) -> None:
    rng = np.random.default_rng(SEED)
    calendar = list(nyse_sessions.sessions(CALENDAR_FIRST, CALENDAR_LAST))
    sessions = [d for d in calendar if FIRST <= d <= LAST]
    position = {d: i for i, d in enumerate(calendar)}
    specs_ = specs()
    returns, levels = log_returns(rng, specs_, len(sessions))
    actions = corporate_actions(specs_, sessions)

    bars_of: dict[int, list[RawBar]] = {}
    for s in specs_:
        bars_of[s.sid] = raw_bars(rng, s, returns[s.sid], levels[s.sid], sessions, actions[s.sid])
    statement_rows = statements(rng, specs_, levels, actions)

    price_rows: list[dict[str, Any]] = []
    bar_rows: list[dict[str, Any]] = []
    for s in specs_:
        bars = bars_of[s.sid]
        pf, vf = factors(bars, actions[s.sid])
        caps = market_caps(s, bars, statement_rows, actions[s.sid])
        prev_adj: Decimal | None = None
        prev_day: date | None = None
        for b, fp, fv, cap in zip(bars, pf, vf, caps, strict=True):
            with localcontext() as ctx:
                ctx.prec = 28
                adj = {
                    k: Decimal(repr(getattr(b, k))) * fp for k in ("open", "high", "low", "close")
                }
                total = None if prev_adj is None else float(adj["close"] / prev_adj - 1)
            spanned = None if prev_day is None else position[b.day] - position[prev_day]
            price_rows.append(
                {
                    "security_id": s.sid,
                    "trade_date": b.day,
                    "close_raw": b.close,
                    "close_adj": float(adj["close"]),
                    "price_factor": float(fp),
                    "volume": b.volume,
                    "volume_factor": float(fv),
                    "total_return": total,
                    "prev_trade_date": prev_day,
                    "sessions_spanned": spanned,
                    "currency": "USD",
                    **cap,
                }
            )
            bar_rows.append(
                {
                    "security_id": s.sid,
                    "trade_date": b.day,
                    "open_adj": float(adj["open"]),
                    "high_adj": float(adj["high"]),
                    "low_adj": float(adj["low"]),
                    "close_adj": float(adj["close"]),
                    "close_raw": b.close,
                    "price_factor": float(fp),
                    "volume": b.volume,
                    "prev_trade_date": prev_day,
                    "prev_close_adj": None if prev_adj is None else float(prev_adj),
                    "sessions_spanned": spanned,
                    "ohlc_degenerate": b.open == b.high == b.low == b.close,
                }
            )
            prev_adj, prev_day = adj["close"], b.day

    universe_rows = []
    for s in specs_:
        bars = bars_of[s.sid]
        reason, delisted, event, acquirer = s.delist or (None, None, None, None)
        current = s
        if s.sid == 1045:  # converted: today it is an ETF
            current = Spec(s.sid, "etf", "ETF", exchange="NYSEARCA")
        universe_rows.append(
            {
                "security_id": s.sid,
                "first_trade_date": bars[0].day,
                "last_trade_date": bars[-1].day,
                "delisted_date": delisted,
                "delist_reason": reason,
                "delist_event_date": event,
                "acquirer_security_id": acquirer,
                "survivorship_complete_from": date(1998, 1, 2),
                "share_class_role": s.role if s.kind == "stock" else "none",
                "statements_security_id": s.statements_sid,
                "minted_by": "fixture",
                "symbol_current": f"SYN{s.sid}",
                "company_name_current": f"Synthetic {s.sid}",
                "exchange_code_current": current.exchange,
                "asset_type_current": current.asset_type,
                "is_etf_current": current.is_etf,
                "is_fund_current": current.is_fund,
                "is_actively_trading_current": s.delist is None,
                "country_current": "US",
                "trading_currency_current": "USD",
                "reported_currency_current": "USD",
                "vendor_category_current": current.category,
                "vendor_exchange_current": current.exchange,
                "cik_current": f"{s.sid:010d}",
            }
        )

    snapshot_rows = []
    for s in specs_:
        bars = bars_of[s.sid]
        if bars[-1].day < SNAPSHOT_START:
            continue  # gone before the snapshot began: never recorded
        first = max(SNAPSHOT_START, bars[0].day)
        row = {
            "security_id": s.sid,
            "snapshot_date": first,
            "exchange_code": s.exchange,
            "vendor_category": s.category,
            "trading_currency": "USD",
            "is_etf": s.is_etf,
            "is_fund": s.is_fund,
        }
        if s.sid == 1045:
            row.update(vendor_category=None, is_etf=False, is_fund=True, exchange_code="NASDAQ")
            snapshot_rows.append(row)
            row = {
                **row,
                "snapshot_date": date(2024, 9, 16),
                "vendor_category": "ETF",
                "is_etf": True,
                "is_fund": False,
                "exchange_code": "NYSEARCA",
            }
        if s.sid == 1020:
            snapshot_rows.append({**row, "exchange_code": "NASDAQ"})
            row = {**row, "snapshot_date": date(2024, 10, 1)}
        snapshot_rows.append(row)

    obs_days = list(nyse_sessions.sessions(RATES_FIRST, LAST))
    bill = dtb3(rng, obs_days)
    observations = [
        {
            "series_code": "DTB3",
            "obs_date": d,
            "value": v,
            "vintage_date": d + timedelta(days=1),
            "vintage_source": "estimated",
        }
        for d, v in zip(obs_days, bill, strict=True)
    ]
    curve_rows = []
    for d, v in zip(obs_days, bill, strict=True):
        if d < FIRST:
            continue
        for code, tenor, months, spread in TENORS:
            value = round(v + spread * (1 - min(1.0, v / 6)) + float(rng.normal(0, 0.02)), 2)
            row = {
                "date": d,
                "tenor": tenor,
                "tenor_months": months,
                "series_code": code,
                "value": value,
                "vintage_date": d + timedelta(days=1),
                "vintage_source": "estimated",
            }
            curve_rows.append(row)
            if code == "DGS10" and d == date(2024, 5, 15):  # a revised vintage
                curve_rows.append(
                    {**row, "value": round(value + 0.03, 2), "vintage_date": date(2024, 5, 20)}
                )
    observations += [
        {
            "series_code": r["series_code"],
            "obs_date": r["date"],
            "value": r["value"],
            "vintage_date": r["vintage_date"],
            "vintage_source": r["vintage_source"],
        }
        for r in curve_rows
    ]
    rate_rows = risk_free(calendar, observations[: len(obs_days)])

    flags = []
    for k, d in enumerate(
        sorted(b.day for b in bars_of[1007] if date(2024, 3, 11) <= b.day <= date(2024, 3, 20))
    ):
        flags.append(
            {
                "security_id": 1007,
                "trade_date": d,
                "check_name": "stale",
                "severity": "error",
                "detected_at": at(d),
                "resolved_at": None,
                "n": k,
            }
        )
    flags.append(
        {
            "security_id": 1008,
            "trade_date": date(2024, 2, 12),
            "check_name": "outlier",
            "severity": "error",
            "detected_at": at(date(2024, 2, 12)),
            "resolved_at": at(date(2024, 2, 20)),
        }
    )
    flags.append(
        {
            "security_id": 1012,
            "trade_date": date(2024, 4, 12),
            "check_name": "gap",
            "severity": "warn",
            "detected_at": at(date(2024, 4, 12)),
            "resolved_at": None,
        }
    )
    # 1014: flags dated after the leakage test's t* (2024-06-28). An error on a bar before
    # it, detected after it and resolved since; an error on a later bar, still open.
    for day, detected, resolved in (
        (date(2024, 6, 20), date(2024, 7, 2), date(2024, 7, 10)),
        (date(2024, 8, 15), date(2024, 8, 15), None),
    ):
        flags.append(
            {
                "security_id": 1014,
                "trade_date": day,
                "check_name": "outlier",
                "severity": "error",
                "detected_at": at(detected),
                "resolved_at": None if resolved is None else at(resolved),
            }
        )
    for i, f in enumerate(flags, start=1):
        f["flag_id"] = i
        f["record_key"] = json.dumps({"trade_date": f["trade_date"].isoformat()})

    imputed_day = date(2024, 6, 17)
    specific_rows = []
    tail = [r for r in price_rows if r["security_id"] == 1005][-5:]
    for r in tail:
        specific_rows.append(
            {
                "security_id": 1005,
                "date": r["trade_date"],
                "run_id": FU_RUN_ID,
                "covered": True,
                "in_estu": True,
                "total_return": r["total_return"],
                "return_imputed": False,
                "specific_return": r["total_return"],
                "specific_risk": 0.03,
                "specific_risk_structural": False,
                "regression_weight": 1.0,
            }
        )
    specific_rows.append(
        {
            "security_id": 1005,
            "date": imputed_day,
            "run_id": FU_RUN_ID,
            "covered": True,
            "in_estu": False,
            "total_return": FU_IMPUTED_RETURN,
            "return_imputed": True,
            "specific_return": None,
            "specific_risk": None,
            "specific_risk_structural": None,
            "regression_weight": None,
        }
    )

    sic_rows = [
        {
            "security_id": s.sid,
            "scheme": "sic",
            "code": ("3571", "6022", "2834", "4911")[s.sid % 4],
            "valid_from": bars_of[s.sid][0].day,
            "valid_to": None,
            "knowledge_source": "filed",
            "source_ref": None,
            "ff49_code": None,
            "ff49_name": None,
            "model_industry": None,
        }
        for s in specs_
        if s.kind == "stock"
    ]
    split_rows = [
        {"security_id": sid, "ex_date": a["ex_date"], "split_ratio": a["num"] / a["den"]}
        for sid in sorted(actions)
        for a in actions[sid]
        if a["action_type"] == "split"
    ]
    action_rows = [
        {
            "security_id": sid,
            "action_type": a["action_type"],
            "ex_date": a["ex_date"],
            "split_numerator": float(a["num"]) if a["action_type"] == "split" else None,
            "split_denominator": float(a["den"]) if a["action_type"] == "split" else None,
            "split_kind": "shares" if a["action_type"] == "split" else None,
            "dividend_amount": a.get("amount"),
            "pay_date": a["ex_date"] + timedelta(days=14)
            if a["action_type"] == "dividend"
            else None,
        }
        for sid in sorted(actions)
        for a in actions[sid]
    ]
    calendar_rows = [{"date": d, "is_open": True, "session_note": None} for d in calendar]

    # ---- reads/: what FixtureSource serves; prices and bars are fafnir's expected reads
    write_read(out, "prices", price_rows)
    write_read(out, "bars", bar_rows)
    write_read(out, "universe", universe_rows)
    write_read(out, "attribute_snapshots", snapshot_rows)
    write_read(out, "rates", rate_rows)
    write_read(out, "calendar", calendar_rows)
    write_read(out, "treasury_vintages", curve_rows)
    write_read(out, "yield_vintages", yield_vintages([d for d in obs_days if d >= FIRST]))
    write_read(out, "statements", statement_rows)
    write_read(out, "splits", split_rows)
    write_read(out, "dq_flags", flags)
    fu = fu_run(price_rows, sessions)
    fu["factor_specific"] = sorted(
        fu["factor_specific"] + specific_rows, key=lambda r: (r["security_id"], r["date"])
    )
    for name, fu_rows in fu.items():
        write_read(out, name, fu_rows)
    write_read(out, "classification", sic_rows)

    # ---- seed/: the facts for fafnir's database
    seed = out / "seed"
    write(
        seed / "calendar.parquet",
        table(
            "seed_calendar",
            [{"exchange_code": "NYSE", "trade_date": d, "is_open": True} for d in calendar],
        ),
    )
    write(seed / "securities.parquet", table("universe", universe_rows))
    write(
        seed / "daily_bars.parquet",
        table(
            "seed_daily_bars",
            [
                {
                    "security_id": sid,
                    "trade_date": b.day,
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": b.volume,
                }
                for sid in sorted(bars_of)
                for b in bars_of[sid]
            ],
        ),
    )
    write(seed / "corporate_actions.parquet", table("seed_corporate_actions", action_rows))
    write(seed / "statements.parquet", table("statements", statement_rows))
    write(
        seed / "economic_observations.parquet",
        table(
            "seed_economic_observations",
            sorted(
                observations, key=lambda o: (o["series_code"], o["obs_date"], o["vintage_date"])
            ),
        ),
    )
    write(seed / "attribute_snapshots.parquet", table("attribute_snapshots", snapshot_rows))
    write(seed / "dq_flags.parquet", table("seed_dq_flags", flags))
    write(seed / "classification.parquet", table("classification", sic_rows))

    (out / "README.md").write_text(readme(), encoding="utf-8")
    sums = []
    # expected/ is norn compute's, with its own checksums (make_golden_expected.py).
    mine = (
        p
        for p in out.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and p.relative_to(out).parts[0] != "expected"
    )
    for path in sorted(mine):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums.append(f"{digest}  {path.relative_to(out).as_posix()}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")


def readme() -> str:
    doc = __doc__ or ""
    return f"""# The golden fixture

Generated by `scripts/make_golden_fixture.py` from seed {SEED}; never edit by hand.
Regenerate with `python scripts/make_golden_fixture.py`; a change that moves these
files is a change of norn's inputs and is reviewed as one. Every number is synthetic.

## Layout

`reads/` holds one Parquet file per read norn makes, in the columns of the duk read
over the fixture's whole range ({FIRST} to {LAST}; the calendar {CALENDAR_FIRST} to
{CALENDAR_LAST}), each with a `NAME.lineage.json`. `norn.data.FixtureSource` serves
them, filtering as duk's read filters the warehouse.

| File | duk read | Notes |
|---|---|---|
| `prices.parquet` | `panel_prices` | **expected bulk read** for fafnir's CI, every column of the read |
| `bars.parquet` | `panel_bars` | **expected bulk read** for fafnir's CI, every column of the read |
| `universe.parquet` | `panel_universe` | |
| `attribute_snapshots.parquet` | `panel_attribute_snapshots` | snapshot begins {SNAPSHOT_START} |
| `rates.parquet` | `panel_rates` | DTB3, every session {FIRST} to {LAST} |
| `calendar.parquet` | `panel_calendar` (exchange `NYSE`) | open sessions only, as fafnir's seed writes them |
| `treasury_vintages.parquet` | `panel_treasury_rates` | every vintage of six DGS tenors; a read as of a date is taken from it |
| `yield_vintages.parquet` | `panel_indicator_vintages` | every vintage of `DFII5`, `DFII7` and `HQMCB7YR`; a read as of a date keeps those available before it |
| `statements.parquet`, `splits.parquet` | `panel_statements` and its `splits` extra | |
| `dq_flags.parquet` | `panel_dq_flags` | every flag, any severity; the read keeps error level |
| `factor_specific.parquet` | `factor_specific` | the synthetic fu run's specific returns and risk, and 1005's last five rows with fu's imputed return |
| `factor_models.parquet` | `factor_models` | one version, `fu_golden@1`, in production |
| `factor_exposures.parquet` | `factor_exposures` | industry and final style exposures; the read takes one session's |
| `factor_covariance.parquet` | `factor_covariance` | every session's matrix, dated; the read takes the latest on or before a day |
| `classification.parquet` | `panel_classification` | read only behind the sectors gate |

`seed/` is the database seed for fafnir's CI: the facts the reads are computed from,
for fafnir to load into its own tables (norn knows none of them). Dates are dates,
times are UTC, prices are as traded.

| File | One row per | Columns |
|---|---|---|
| `calendar.parquet` | open session | `exchange_code` (`NYSE`), `trade_date`, `is_open` |
| `securities.parquet` | security | the security master in `panel_universe`'s columns: lifecycle events and today's attributes |
| `daily_bars.parquet` | security and bar | raw, unadjusted `open`, `high`, `low`, `close` (to the cent) and `volume` (shares) |
| `corporate_actions.parquet` | action | `action_type` `split` (`split_numerator`, `split_denominator`, `split_kind` `shares`) or `dividend` (`dividend_amount` as declared, per share; `pay_date`), `ex_date` |
| `statements.parquet` | statement version and item | as `panel_statements` returns them: `known_from`, `known_to`, `version_no` |
| `economic_observations.parquet` | series, observation and vintage | `DTB3` and `DGS*` in percent, `vintage_date` the day published, `vintage_source` `estimated` |
| `attribute_snapshots.parquet` | security and recorded change | as `panel_attribute_snapshots` returns them over the whole range |
| `dq_flags.parquet` | flag | `flag_id`, `security_id`, `trade_date` (the bar flagged), `check_name`, `severity`, `record_key` (JSON), `detected_at`, `resolved_at` (null while open) |
| `classification.parquet` | SIC interval | as `panel_classification` returns them |

`SHA256SUMS` lists every file's sha256. fafnir copies `reads/prices.parquet`,
`reads/bars.parquet` and `seed/` byte for byte, seeds its database from `seed/` and
holds `panel_prices` and `panel_bars` over {FIRST} to {LAST} to the two reads: flags,
counts and identifiers exactly, floats within 1e-9 relative. The expected run
artifacts are in `expected/`, made by `norn compute` (`scripts/make_golden_expected.py`,
which writes its own `SHA256SUMS`); the expected `duk forecast` reads follow in A6-8.

## How it was made

```text
{doc.strip()}
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, default=OUT, help="where to write (default: %(default)s)"
    )
    args = parser.parse_args()
    generate(args.out)


if __name__ == "__main__":
    main()
