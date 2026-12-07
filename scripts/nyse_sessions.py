"""The NYSE's sessions, as fafnir's calendar generator produces them.

A port of ``fafnir.db.seed`` (``us_market_holidays``, ``AD_HOC_CLOSURES``,
``trading_days``), copied from fu's ``scripts/nyse_sessions.py``, so a synthetic
fixture's sessions are the sessions the warehouse's calendar holds. norn itself never
derives a calendar: at run time its sessions are the calendar read's. This module is
for the scripts that build synthetic data. Keep it identical to fafnir's rules.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, timedelta

MLK_DAY_FIRST_CLOSED = 1998

AD_HOC_CLOSURES = frozenset(
    {
        date(1994, 4, 27),
        date(2001, 9, 11),
        date(2001, 9, 12),
        date(2001, 9, 13),
        date(2001, 9, 14),
        date(2004, 6, 11),
        date(2007, 1, 2),
        date(2012, 10, 29),
        date(2012, 10, 30),
        date(2018, 12, 5),
        date(2025, 1, 9),
    }
)


def _easter(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ll = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ll) // 451
    month = (h + ll - 7 * m + 114) // 31
    day = ((h + ll - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    if n > 0:
        d = date(year, month, 1)
        return d + timedelta(days=(weekday - d.weekday()) % 7 + 7 * (n - 1))
    nxt = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    d = nxt - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def holidays(year: int) -> set[date]:
    out = {
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 2, 0, 3),
        _easter(year) - timedelta(days=2),
        _nth_weekday(year, 5, 0, -1),
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(date(year, 12, 25)),
    }
    if year >= MLK_DAY_FIRST_CLOSED:
        out.add(_nth_weekday(year, 1, 0, 3))
    if year >= 2022:
        out.add(_observed(date(year, 6, 19)))
    return out


def sessions(start: date, end: date) -> Iterator[date]:
    """Every NYSE session in ``[start, end]``.

    As fafnir's ``trading_days``: a year's holidays close only that year's dates, so a
    New Year's Day on a Saturday, observed on 31 December of the year before, leaves
    that 31 December a session. The warehouse's calendar is what a fixture must match.
    """
    d = start
    by_year: dict[int, set[date]] = {}
    while d <= end:
        closed = by_year.setdefault(d.year, holidays(d.year))
        if d.weekday() < 5 and d not in closed and d not in AD_HOC_CLOSURES:
            yield d
        d += timedelta(days=1)
