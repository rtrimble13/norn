"""The walk-forward driver and the fallback rule (ADR 0005; methodology §6.7-§6.9; A4-10),
on hand-checked calendars and small synthetic series.

Each fallback step is triggered deliberately: the GARCH fit is replaced by a script of
accepted and refused refits (``garch.fit`` returns a ``RejectedFit`` with the planted
reason), and HAR's refits are the real ones with planted refusals or coefficients. The
golden fixture's run, its integrity on every row and chunk invariance are
``test_walkforward_golden.py``.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from norn import walkforward as W
from norn.errors import (
    ExitCode,
    FallbackReason,
    HarRefusal,
    InputError,
    OutputInvariantError,
    UnknownFitFailure,
)
from norn.model import GARCH_V1, WALK_FORWARD_V1
from norn.realized import SessionInputs, classify, longest_zero_run
from norn.volatility import garch
from norn.volatility import har as H
from norn.volatility import longrun as LR
from norn.volatility.ewma import advance as ewma_advance

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from nyse_sessions import sessions as nyse_sessions  # noqa: E402

# ---------------------------------------------------------------------------------------
# Origins and refit sessions on a hand-checked calendar
# ---------------------------------------------------------------------------------------


def _calendar(start: date, end: date, known_through: date | None = None) -> W.Calendar:
    return W.Calendar(tuple(nyse_sessions(start, end)), known_through or end)


def test_month_ends_of_2024_by_hand() -> None:
    """Each month's last XNYS session. March 2024's last weekday, Friday the 29th, is
    Good Friday: its month-end is Thursday the 28th. June's last weekday is the 28th."""
    cal = _calendar(date(2023, 12, 1), date(2025, 1, 31))
    assert W.month_ends(cal, date(2024, 1, 1), date(2024, 12, 31)) == (
        date(2024, 1, 31),
        date(2024, 2, 29),
        date(2024, 3, 28),
        date(2024, 4, 30),
        date(2024, 5, 31),
        date(2024, 6, 28),
        date(2024, 7, 31),
        date(2024, 8, 30),
        date(2024, 9, 30),
        date(2024, 10, 31),
        date(2024, 11, 29),
        date(2024, 12, 31),
    )
    assert date(2024, 3, 29) not in cal.sessions


def test_origins_are_every_session_and_refits_the_month_ends() -> None:
    cal = _calendar(date(2024, 3, 1), date(2024, 4, 30))
    org = W.origins(cal, date(2024, 3, 25), date(2024, 4, 2))
    assert org.daily == (
        date(2024, 3, 25),
        date(2024, 3, 26),
        date(2024, 3, 27),
        date(2024, 3, 28),
        date(2024, 4, 1),
        date(2024, 4, 2),
    )
    assert org.month_end == (date(2024, 3, 28),)
    assert W.refit_dates(cal, date(2024, 3, 1), date(2024, 4, 30)) == (
        date(2024, 3, 28),
        date(2024, 4, 30),
    )


def test_a_session_is_a_month_end_only_where_the_schedule_says_so() -> None:
    """2024-06-27 is not June's last session, but a calendar known only through it
    cannot tell: refused (exit 3). Known through June's end, the 28th is its month-end."""
    short = _calendar(date(2024, 6, 3), date(2024, 6, 27))
    with pytest.raises(InputError, match="cannot tell") as err:
        W.origins(short, date(2024, 6, 3), date(2024, 6, 27))
    assert err.value.exit_code is ExitCode.INPUT
    known = _calendar(date(2024, 6, 3), date(2024, 6, 28), known_through=date(2024, 6, 30))
    assert W.origins(known, date(2024, 6, 3), date(2024, 6, 28)).month_end == (date(2024, 6, 28),)


def test_the_rolling_window_is_the_2520_sessions_ending_at_the_refit() -> None:
    cal = _calendar(date(2010, 1, 4), date(2024, 12, 31))
    first, last = W.fit_window(cal, date(2024, 3, 28))
    assert last == date(2024, 3, 28)
    assert sum(1 for d in cal.sessions if first <= d <= last) == 2520
    short = _calendar(date(2023, 1, 3), date(2024, 12, 31))
    assert W.fit_window(short, date(2024, 3, 28))[0] == date(2023, 1, 3)


@pytest.mark.parametrize(
    ("training_end", "refit", "age", "carry"),
    [
        (date(2024, 1, 31), date(2024, 2, 29), 1, True),
        (date(2024, 1, 31), date(2024, 4, 30), 3, True),  # exactly fallback_max_age_months
        (date(2024, 1, 31), date(2024, 5, 31), 4, False),
        (date(2023, 12, 29), date(2024, 3, 28), 3, True),  # across a year end
        (date(2023, 12, 29), date(2024, 4, 30), 4, False),
    ],
)
def test_the_age_of_carried_parameters(
    training_end: date, refit: date, age: int, carry: bool
) -> None:
    assert WALK_FORWARD_V1.fallback_max_age_months == 3
    assert W.fallback_age_months(training_end, refit) == age
    assert W.may_carry(training_end, refit) is carry


# ---------------------------------------------------------------------------------------
# Synthetic series
# ---------------------------------------------------------------------------------------

CAL = _calendar(date(2018, 1, 2), date(2024, 12, 31))
START, END = date(2024, 1, 2), date(2024, 7, 31)
SID = 7001


def _series(
    x: np.ndarray,
    first_index: int = 0,
    rho_missing: tuple[date, ...] = (),
    ewma_eligible: np.ndarray | None = None,
    cal: W.Calendar = CAL,
) -> W.SeriesInputs:
    """A security on ``cal`` whose excess log returns are ``x`` (risk-free zero), with bars
    that have a range, covered on every session it trades; on CAL, with its V̄."""
    n = len(cal.sessions)
    has_bar = np.arange(n) >= first_index
    close = 100.0 * np.exp(np.cumsum(np.where(has_bar, x, 0.0)))
    prev = np.concatenate([[close[0]], close[:-1]])
    total = np.where(has_bar, np.expm1(x), np.nan)
    total[first_index] = np.nan  # a first bar has no return
    inputs = SessionInputs(
        security_id=SID,
        has_bar=has_bar,
        total_return=total,
        spanned=has_bar.astype(np.int64),
        close_adj=np.where(has_bar, close, np.nan),
        open=np.where(has_bar, prev, np.nan),
        high=np.where(has_bar, np.maximum(prev, close) * 1.004, np.nan),
        low=np.where(has_bar, np.minimum(prev, close) * 0.996, np.nan),
        close=np.where(has_bar, close, np.nan),
        degenerate=np.zeros(n, dtype=bool),
        first_index=first_index,
    )
    rho = np.zeros(n)
    for d in rho_missing:
        rho[cal.index(d)] = np.nan
    returns = classify(inputs, rho)
    series = W.SeriesInputs(
        security_id=SID,
        returns=returns,
        bars=inputs,
        fund=np.zeros(n, dtype=bool),
        covered=has_bar.copy(),
        ewma_eligible=np.ones(n, dtype=bool) if ewma_eligible is None else ewma_eligible,
        first_index=first_index,
    )
    return dataclasses.replace(series, anchors=_solo_anchors(series)) if cal is CAL else series


def _solo_anchors(series: W.SeriesInputs) -> dict[date, LR.AnchorResult]:
    """V̄ at every month-end of CAL from 2024 with no peers (``no_peer``: V̄ = V^LR),
    through the functions the cross section uses."""
    x = series.returns.valid_x
    out: dict[date, LR.AnchorResult] = {}
    for i in np.flatnonzero(CAL.month_end == 1).tolist():
        day = CAL.sessions[i]
        if day.year < 2024:
            continue
        own = W.long_run_own(SID, x, series.returns, CAL.sessions, i, series, WALK_FORWARD_V1)
        out[day] = LR.anchors(day, {SID: own}, {}, WALK_FORWARD_V1.long_run)[SID]
    return out


def _returns(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.012 * rng.standard_normal(len(CAL.sessions))


PARAMS = garch.GarchParams(
    family=garch.Family.GARCH_T,
    mu=0.0,
    omega=2e-6,
    alpha=0.06,
    gamma=0.0,
    beta=0.92,
    nu=8.0,
    skew_lambda=None,
    kappa=0.5,
)


def _scripted_fit(script: dict[date, FallbackReason | None]) -> Callable[..., garch.FitResult]:
    """garch.fit replaced: accepted on the dates mapped to None, refused with the mapped
    reason elsewhere, ``short_history`` on any refit the script does not name."""

    def fit(
        family: garch.Family, returns: np.ndarray, sessions: np.ndarray, config: Any
    ) -> garch.FitResult:
        end = sessions[-1].astype("datetime64[D]").item()
        window = returns[-config.fit_window_max :]
        n_obs = int(np.sum(~np.isnan(window)))
        reason = script.get(end, FallbackReason.SHORT_HISTORY)
        if reason is not None:
            return garch.RejectedFit(
                family, reason, f"planted {reason.value}", n_obs, None, end, None, None, None
            )
        params = dataclasses.replace(PARAMS, family=family)
        state = 1.5e-4 + 1e-6 * end.month  # distinct per refit
        return garch.AcceptedFit(
            family=family,
            params=params,
            tails=garch.t_tail_constants(params.nu, GARCH_V1.var_levels),
            loglik=0.0,
            n_obs=n_obs,
            training_start=CAL.sessions[0],
            training_end=end,
            initial=garch.InitialState("arch_backcast", 1e-4, 1e-4, 5e-5),
            state=state,
            iterations=1,
        )

    return fit


def _rows(result: W.WalkForwardResult, model: str, horizon: int = 1) -> dict[date, dict[str, Any]]:
    out = {}
    for r in result.rows.to_pylist():
        if r["model"] == model and r["horizon"] == horizon:
            out[r["origin"]] = r
    return out


def _absent(
    result: W.WalkForwardResult, model: str, horizon: int = 1
) -> dict[date, dict[str, Any]]:
    return {
        r["origin"]: r
        for r in result.absent.to_pylist()
        if r["model"] == model and r["horizon"] == horizon
    }


# ---------------------------------------------------------------------------------------
# GARCH: steps 1 and 2, the age boundary, and the filter carried forward
# ---------------------------------------------------------------------------------------


def test_garch_fallback_steps_and_the_age_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accepted on 2024-01-31, refused (``not_converged``) on the four month-ends after:
    carried at ages 1, 2 and 3 (step 1), the EWMA state at age 4 (step 2); accepted again
    on 2024-06-28. Before the first acceptance there is nothing to carry (step 2)."""
    nc = FallbackReason.NOT_CONVERGED
    script: dict[date, FallbackReason | None] = {
        date(2024, 1, 31): None,
        date(2024, 2, 29): nc,
        date(2024, 3, 28): nc,
        date(2024, 4, 30): nc,
        date(2024, 5, 31): nc,
        date(2024, 6, 28): None,
    }
    monkeypatch.setattr(garch, "fit", _scripted_fit(script))
    s = _series(_returns())
    result = W.walk_forward(CAL, [s], START, END)
    rows = _rows(result, "garch_t")
    ewma = _rows(result, "ewma")

    jan = rows[date(2024, 1, 30)]
    assert (jan["fallback_step"], jan["fallback_reason"]) == (2, "short_history")
    assert jan["value"] == ewma[date(2024, 1, 30)]["value"]
    assert jan["training_end"] is None

    fitted = rows[date(2024, 1, 31)]
    assert not fitted["fallback"] and fitted["training_end"] == date(2024, 1, 31)
    assert fitted["value"] == 1.5e-4 + 1e-6

    for day in (date(2024, 2, 29), date(2024, 3, 28), date(2024, 4, 30), date(2024, 5, 30)):
        r = rows[day]
        assert (r["fallback_step"], r["fallback_reason"]) == (1, "not_converged"), day
        assert r["training_end"] == date(2024, 1, 31), day
        assert "carrying the parameters fitted on 2024-01-31" in r["fallback_detail"]
    assert "3 month(s) old" in rows[date(2024, 4, 30)]["fallback_detail"]

    for day in (date(2024, 5, 31), date(2024, 6, 27)):
        r = rows[day]
        assert (r["fallback_step"], r["fallback_reason"]) == (2, "not_converged"), day
        assert r["value"] == ewma[day]["value"] and r["training_end"] is None
        assert "over 3 months old" in r["fallback_detail"]

    assert not rows[date(2024, 6, 28)]["fallback"]
    assert rows[date(2024, 7, 31)]["training_end"] == date(2024, 6, 28)
    W.check_integrity(result.rows)


def test_carried_parameters_keep_filtering_day_by_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step 1 filters with the carried parameters from the state they left: σ² on every
    origin through March is the accepted state of 2024-01-31 advanced by the daily
    filter through each session since (§6.4), not a refit's or a restarted state."""
    script = {date(2024, 1, 31): None, date(2024, 2, 29): FallbackReason.BOUND}
    monkeypatch.setattr(garch, "fit", _scripted_fit(script))
    s = _series(_returns(11))
    result = W.walk_forward(CAL, [s], START, date(2024, 3, 27))
    rows = _rows(result, "garch_t")
    v = 1.5e-4 + 1e-6
    x = s.returns.valid_x
    for i in range(CAL.index(date(2024, 2, 1)), CAL.index(date(2024, 3, 27)) + 1):
        v = garch.advance(PARAMS, v, float(x[i]))
        r = rows[CAL.sessions[i]]
        assert r["value"] == v, CAL.sessions[i]
        if CAL.sessions[i] >= date(2024, 2, 29):
            assert (r["fallback_step"], r["fallback_reason"]) == (1, "bound")


def test_step_three_is_absent_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A security whose first bar is 30 sessions before the run: no EWMA state until its
    63rd valid return, so GARCH has neither parameters nor EWMA (step 3): absent,
    counted under the refusal's code. Then the EWMA state serves (step 2)."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    first = CAL.index(START) - 30
    s = _series(_returns(3), first_index=first)
    result = W.walk_forward(CAL, [s], START, date(2024, 4, 30))
    seeded = CAL.sessions[first + 63]  # the 63rd valid return; the first bar has none
    for model in ("garch_t", "gjr_skewt"):
        absent = _absent(result, model)
        rows = _rows(result, model)
        assert set(absent) == {d for d in CAL.sessions if START <= d < seeded}
        assert all(
            a["reason"] == "short_history" and a["fallback_step"] == 3 for a in absent.values()
        )
        assert min(rows) == seeded and all(r["fallback_step"] == 2 for r in rows.values())
    ewma_absent = _absent(result, "ewma")
    assert set(ewma_absent) == {d for d in CAL.sessions if START <= d < seeded}
    n = len(ewma_absent)
    counts = result.absent_counts()
    assert counts[("garch_t", "short_history")] == counts[("gjr_skewt", "short_history")] == n
    assert counts[("ewma", "short_history")] == n


def test_coverage_short_of_ewma_history_is_step_three(monkeypatch: pytest.MonkeyPatch) -> None:
    """Short of Coverage's ``history_min_ewma_har`` on an origin, the EWMA state does not
    serve, as a benchmark or as a fallback."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    eligible = np.ones(len(CAL.sessions), dtype=bool)
    eligible[CAL.index(date(2024, 2, 5))] = False
    result = W.walk_forward(
        CAL, [_series(_returns(), ewma_eligible=eligible)], START, date(2024, 2, 9)
    )
    for model in ("ewma", "garch_t", "gjr_skewt"):
        assert date(2024, 2, 5) in _absent(result, model)
        assert date(2024, 2, 5) not in _rows(result, model)
        assert date(2024, 2, 6) in _rows(result, model)


# ---------------------------------------------------------------------------------------
# HAR: singular_design steps 1-2, nonpositive_forecast step 2, lags_missing absent
# ---------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------
# Stale prices: §3.4, §6.7 (norn#56)
# ---------------------------------------------------------------------------------------


def test_the_longest_zero_run_is_clipped_at_the_window_and_broken_by_any_other_session() -> None:
    ret = _series(_returns()).returns
    zero = np.zeros(ret.zero.size, dtype=bool)
    zero[10:22] = True  # 12 in a row
    zero[30:35] = True
    zero[36:40] = True  # 5 and 4: the session between breaks the run
    r = dataclasses.replace(ret, zero=zero)
    assert longest_zero_run(r, 0, 100) == 12
    assert longest_zero_run(r, 15, 100) == 7  # a run that starts before the window
    assert longest_zero_run(r, 25, 100) == 5
    assert longest_zero_run(r, 40, 100) == 0
    with pytest.raises(InputError):
        longest_zero_run(r, 5, 4)


def _with_zero_run(length: int, last: date) -> np.ndarray:
    """The synthetic returns with ``length`` exact zeros ending on ``last``."""
    x = _returns()
    k = CAL.sessions.index(last)
    x[k - length + 1 : k + 1] = 0.0
    return x


def _counting_fit(script: dict[date, FallbackReason | None], calls: list[date]) -> Any:
    inner = _scripted_fit(script)

    def fit(family: garch.Family, returns: np.ndarray, sessions: np.ndarray, config: Any) -> Any:
        calls.append(sessions[-1].astype("datetime64[D]").item())
        return inner(family, returns, sessions, config)

    return fit


ACCEPT_ALL: dict[date, FallbackReason | None] = {
    d: None for d in W.month_ends(CAL, date(2023, 9, 1), END)
}


def test_a_run_of_stale_run_max_zero_returns_is_fitted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exactly ``stale_run_max`` (10) zero returns in a row is a quiet stock, not a stale
    price: every refit is accepted, GARCH and HAR alike."""
    assert WALK_FORWARD_V1.realized.stale_run_max == 10
    calls: list[date] = []
    monkeypatch.setattr(garch, "fit", _counting_fit(ACCEPT_ALL, calls))
    result = W.walk_forward(CAL, [_series(_with_zero_run(10, date(2024, 2, 27)))], START, END)
    assert date(2024, 2, 29) in calls
    for model in ("garch_t", "gjr_skewt"):
        assert not any(r["fallback"] for r in _rows(result, model).values())
    assert not any(r["fallback"] for r in _rows(result, "har", 1).values())


def test_a_stale_window_is_refused_before_the_fit_and_falls_back_by_the_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Eleven zero returns in a row ending 2024-02-27 stay in every later window: each
    refit from 2024-02-29 is refused ``stale_input`` without the fit being called. GARCH
    and HAR carry January's parameters at ages 1-3 (step 1), then serve the EWMA state
    (step 2), under ``stale_input``."""
    calls: list[date] = []
    monkeypatch.setattr(garch, "fit", _counting_fit(ACCEPT_ALL, calls))
    result = W.walk_forward(CAL, [_series(_with_zero_run(11, date(2024, 2, 27)))], START, END)
    assert all(d <= date(2024, 1, 31) for d in calls), "a stale window reached the fit"
    refits = [
        r
        for r in result.refits.to_pylist()
        if r["refit"] >= date(2024, 2, 29) and r["model"] in ("garch_t", "har")
    ]
    assert refits and {r["reason"] for r in refits} == {"stale_input"}
    assert all("11 consecutive zero returns" in r["detail"] for r in refits)
    ewma = _rows(result, "ewma")
    for model, h in (("garch_t", 1), ("gjr_skewt", 1), ("har", 1), ("har", 21)):
        rows = _rows(result, model, h)
        assert not rows[date(2024, 2, 28)]["fallback"], model
        for day in (date(2024, 2, 29), date(2024, 4, 30), date(2024, 5, 30)):
            r = rows[day]
            assert (r["fallback_step"], r["fallback_reason"]) == (1, "stale_input"), (model, day)
            assert r["training_end"] == date(2024, 1, 31)
        r = rows[date(2024, 5, 31)]
        assert (r["fallback_step"], r["fallback_reason"]) == (2, "stale_input"), model
        assert r["value"] == h * ewma[date(2024, 5, 31)]["value"]
    W.check_integrity(result.rows)


def test_short_history_names_itself_before_a_stale_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """§6.7 checks history before stale prices. With 300 valid returns and eleven zeros
    in them, GARCH (``history_min_garch`` = 504) goes to the fit, which refuses it
    ``short_history``; HAR (63) has the history, so its regressions are refused
    ``stale_input``, except h = 252, which is short of rows and keeps ``short_history``."""
    k = CAL.sessions.index(date(2024, 2, 29))
    first = k - 300  # well short of history_min_garch = 504
    calls: list[date] = []
    script = {**ACCEPT_ALL, date(2024, 2, 29): FallbackReason.SHORT_HISTORY}
    monkeypatch.setattr(garch, "fit", _counting_fit(script, calls))
    x = _with_zero_run(11, date(2024, 2, 27))
    result = W.walk_forward(CAL, [_series(x, first_index=first)], START, END)
    assert date(2024, 2, 29) in calls
    reasons = {
        (r["model"], r["horizon"]): r["reason"]
        for r in result.refits.to_pylist()
        if r["refit"] == date(2024, 2, 29)
    }
    assert reasons[("garch_t", None)] == reasons[("gjr_skewt", None)] == "short_history"
    assert reasons[("har", 252)] == "short_history"
    assert {reasons[("har", h)] for h in (1, 5, 21, 63, 126)} == {"stale_input"}


def _har_patched(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[date, H.HarFit], H.HarFit]
) -> None:
    real = H.fit

    def fit(inputs: H.HarInputs, origin: int, config: Any) -> H.HarFit:
        result = real(inputs, origin, config)
        return change(inputs.sessions[origin].astype("datetime64[D]").item(), result)

    monkeypatch.setattr(H, "fit", fit)


def test_har_singular_design_carries_then_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refused ``singular_design`` on the four month-ends after 2024-01-31: carried at
    ages 1-3 (step 1), then h·σ² of the EWMA state (step 2), at every horizon."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    refused = {date(2024, 2, 29), date(2024, 3, 28), date(2024, 4, 30), date(2024, 5, 31)}

    def change(day: date, fit: H.HarFit) -> H.HarFit:
        if day not in refused:
            return fit
        regs = {
            h: H.HarRegression(h, None, r.n_rows, 1e15, HarRefusal.SINGULAR_DESIGN, "planted")
            for h, r in fit.regressions.items()
        }
        return dataclasses.replace(fit, regressions=regs)

    _har_patched(monkeypatch, change)
    result = W.walk_forward(CAL, [_series(_returns())], START, END)
    ewma = _rows(result, "ewma")
    for h in (1, 5, 21):
        rows = _rows(result, "har", h)
        assert not rows[date(2024, 2, 28)]["fallback"]
        for day in (date(2024, 2, 29), date(2024, 4, 30), date(2024, 5, 30)):
            r = rows[day]
            assert (r["fallback_step"], r["fallback_reason"]) == (1, "singular_design")
            assert r["training_end"] == date(2024, 1, 31)
        r = rows[date(2024, 5, 31)]
        assert (r["fallback_step"], r["fallback_reason"]) == (2, "singular_design")
        assert r["value"] == h * ewma[date(2024, 5, 31)]["value"] and r["training_end"] is None
        assert not rows[date(2024, 6, 28)]["fallback"]
    vbar = {r["month_end"]: r["long_run_var_shrunk"] for r in result.anchors.to_pylist()}
    for h in (63, 126, 252):
        rows = _rows(result, "har", h)
        assert set(rows) == set(W.month_ends(CAL, START, END))
        assert rows[date(2024, 4, 30)]["fallback_step"] == 1
        day = date(2024, 5, 31)
        sigma2 = ewma[day]["value"]
        # step 2 above 63: the EWMA state capped and blended toward V̄ (φ = 1, §6.6)
        expected = garch.horizon_variance(sigma2, 1.0, 0.0, h, vbar[day], GARCH_V1)
        assert rows[day]["value"] == expected
        if h == 63:
            assert expected == h * sigma2


def test_har_nonpositive_forecast_takes_the_ewma_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Coefficients planted to give V_HAR ≤ 0 through March: never clipped; each origin
    and horizon takes h·σ² of the EWMA state, flagged ``nonpositive_forecast``."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))

    def change(day: date, fit: H.HarFit) -> H.HarFit:
        if day != date(2024, 2, 29):
            return fit
        neg = H.HarCoefficients(-1.0, 0.0, 0.0, 0.0)
        regs = {h: dataclasses.replace(r, coefficients=neg) for h, r in fit.regressions.items()}
        return dataclasses.replace(fit, regressions=regs)

    _har_patched(monkeypatch, change)
    result = W.walk_forward(CAL, [_series(_returns())], START, date(2024, 4, 30))
    ewma = _rows(result, "ewma")
    for h in (1, 5, 21):
        rows = _rows(result, "har", h)
        for day in (date(2024, 2, 29), date(2024, 3, 27)):
            r = rows[day]
            assert (r["fallback_step"], r["fallback_reason"]) == (2, "nonpositive_forecast")
            assert r["value"] == h * ewma[day]["value"]
        assert not rows[date(2024, 3, 28)]["fallback"]
    assert result.fallback_counts()[("har", "nonpositive_forecast")] > 0


def test_har_lags_missing_is_absent_with_no_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """An origin with no valid return (here a NULL ``rf_return``) has no HAR row: absent
    and counted under ``lags_missing``, never served from the EWMA state (A4-10, owner
    to confirm); the other models' rows are produced."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    day = date(2024, 3, 12)
    result = W.walk_forward(
        CAL, [_series(_returns(), rho_missing=(day,))], START, date(2024, 3, 15)
    )
    for h in (1, 5, 21):
        assert day not in _rows(result, "har", h)
        a = _absent(result, "har", h)[day]
        assert (a["reason"], a["fallback_step"]) == ("lags_missing", None)
    assert day in _rows(result, "ewma") and day in _rows(result, "garch_t")
    assert result.absent_counts()[("har", "lags_missing")] == 3
    assert "lags_missing" not in {r.value for r in FallbackReason}


# ---------------------------------------------------------------------------------------
# V̄ (§6.10) in the walk: the blend above 63, and what a walk refuses
# ---------------------------------------------------------------------------------------


def _scaled_anchors(series: W.SeriesInputs, factor: float) -> dict[date, LR.AnchorResult]:
    assert series.anchors is not None
    out: dict[date, LR.AnchorResult] = {}
    for day, got in series.anchors.items():
        assert isinstance(got, LR.Anchor)
        out[day] = dataclasses.replace(got, variance=factor * got.variance)
    return out


def test_v_bar_moves_har_only_above_63_by_w_h_times_h(monkeypatch: pytest.MonkeyPatch) -> None:
    """Doubling V̄ leaves every HAR value at h ≤ 63 alone and moves the value at h > 63
    by exactly w̄_h · h · ΔV̄ (V = (1 − w̄_h) V_HAR + w̄_h h V̄, §6.6)."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    series = _series(_returns())
    end = date(2024, 5, 31)
    base = W.walk_forward(CAL, [series], START, end)
    moved = W.walk_forward(
        CAL, [dataclasses.replace(series, anchors=_scaled_anchors(series, 2.0))], START, end
    )
    assert series.anchors is not None
    for h in (1, 5, 21, 63):
        assert _rows(moved, "har", h) == _rows(base, "har", h), h
    for h in (126, 252):
        w = H.blend_weight(h, GARCH_V1)
        assert 0.0 < w < 1.0
        one, two = _rows(base, "har", h), _rows(moved, "har", h)
        assert set(one) == set(two) == set(W.month_ends(CAL, START, end))
        for day in one:
            anchor = series.anchors[day]
            assert isinstance(anchor, LR.Anchor)
            delta = two[day]["value"] - one[day]["value"]
            assert delta == pytest.approx(w * h * anchor.variance, rel=1e-9), (h, day)
    assert _rows(moved, "garch_t") == _rows(base, "garch_t")
    assert _rows(moved, "ewma") == _rows(base, "ewma")


def test_a_refit_without_its_v_bar_is_refused_exit_3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    series = _series(_returns())
    assert series.anchors is not None
    gone = {d: a for d, a in series.anchors.items() if d != date(2024, 3, 28)}
    with pytest.raises(InputError, match="no V̄ .* on 2024-03-28") as caught:
        W.walk_forward(CAL, [dataclasses.replace(series, anchors=gone)], START, END)
    assert caught.value.exit_code == ExitCode.INPUT == 3


def test_v_bar_from_other_moments_than_the_walks_is_an_invariant_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cross section and the walk read the same window: own moments that differ mean
    one of them read the wrong one (exit 4)."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    series = _series(_returns())
    assert series.anchors is not None
    day = date(2024, 4, 30)
    anchor = series.anchors[day]
    assert isinstance(anchor, LR.Anchor)
    other = dataclasses.replace(anchor.own, n_obs=anchor.own.n_obs - 1)
    planted = {**series.anchors, day: dataclasses.replace(anchor, own=other)}
    with pytest.raises(OutputInvariantError, match="own moments on 2024-04-30 differ") as caught:
        W.walk_forward(CAL, [dataclasses.replace(series, anchors=planted)], START, END)
    assert caught.value.exit_code == ExitCode.OUTPUT_INVALID == 4


def test_a_refused_v_bar_leaves_har_above_63_absent_under_its_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window refused for V̄ (here planted ``stale_input``, its own moments matching the
    walk's count) leaves HAR at 126 and 252 absent on that month-end, counted under the
    refusal's code; 63 and below are served, and the anchors table keeps the refusal.
    (The check that the walk refuses the same window is set aside: a window the walk
    would refuse for V̄ alone, with HAR fitted, cannot be built from one series.)"""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    series = _series(_returns())
    assert series.anchors is not None
    day = date(2024, 4, 30)
    anchor = series.anchors[day]
    assert isinstance(anchor, LR.Anchor)
    refused = LR.LongRunRefusal(
        SID, day, FallbackReason.STALE_INPUT, "planted", anchor.own.n_obs, None, day
    )
    planted = {**series.anchors, day: refused}
    walked = dataclasses.replace(series, anchors=planted)
    monkeypatch.setattr(W, "_same_own", lambda own, got: True)
    result = W.walk_forward(CAL, [walked], START, date(2024, 5, 31))
    for h in (126, 252):
        assert day not in _rows(result, "har", h)
        a = _absent(result, "har", h)[day]
        assert (a["reason"], a["fallback_step"]) == ("stale_input", None)
        assert "no V̄ on 2024-04-30 (§6.10): planted" in a["detail"]
        assert date(2024, 5, 31) in _rows(result, "har", h)
    for h in (1, 5, 21, 63):
        assert day in _rows(result, "har", h)
    rows = {r["month_end"]: r for r in result.anchors.to_pylist()}
    assert rows[day]["long_run_var_shrunk"] is None and rows[day]["reason"] == "stale_input"
    assert rows[date(2024, 5, 31)]["reason"] is None


# ---------------------------------------------------------------------------------------
# Errors: unknown failures, refusals of inputs and states
# ---------------------------------------------------------------------------------------


def test_an_unknown_fit_failure_is_an_error_never_a_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any) -> garch.FitResult:
        raise UnknownFitFailure("planted: no code names this")

    monkeypatch.setattr(garch, "fit", broken)
    with pytest.raises(UnknownFitFailure, match="planted") as err:
        W.walk_forward(CAL, [_series(_returns())], START, date(2024, 2, 9))
    assert err.value.exit_code is ExitCode.ERROR


def test_any_unexpected_exception_from_a_fit_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: Any) -> garch.FitResult:
        raise RuntimeError("planted")

    monkeypatch.setattr(garch, "fit", broken)
    with pytest.raises(RuntimeError, match="planted"):
        W.walk_forward(CAL, [_series(_returns())], START, date(2024, 2, 9))


def test_a_har_refusal_no_step_names_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))

    def change(day: date, fit: H.HarFit) -> H.HarFit:
        regs = {
            h: H.HarRegression(h, None, 0, None, HarRefusal.NO_RANGE, "planted")
            for h in fit.regressions
        }
        return dataclasses.replace(fit, regressions=regs)

    _har_patched(monkeypatch, change)
    with pytest.raises(UnknownFitFailure) as err:
        W.walk_forward(CAL, [_series(_returns())], START, date(2024, 2, 9))
    assert err.value.exit_code is ExitCode.ERROR


def test_a_cold_start_without_the_history_is_refused() -> None:
    """A security that traded before the inputs begin, after realized_start: its EWMA
    state cannot be rebuilt, and nothing is computed short (exit 3)."""
    s = dataclasses.replace(_series(_returns()), first_index=-1)
    with pytest.raises(InputError, match="cold start") as err:
        W.walk_forward(CAL, [s], START, END)
    assert err.value.exit_code is ExitCode.INPUT


def test_a_refit_window_reaching_before_the_inputs_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run handed a state, whose inputs start 2019-06-03 for a security that traded
    before: the refit on 2024-02-29 needs 2,520 sessions and the inputs hold fewer, so
    it is refused (exit 3) rather than fitted on a short window."""
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    full = _series(_returns())
    state = W.walk_forward(CAL, [full], START, date(2024, 1, 31)).state
    cut = CAL.index(date(2019, 6, 3))
    short = W.Calendar(CAL.sessions[cut:], CAL.known_through)
    trimmed = W.SeriesInputs(
        SID,
        _cut(full.returns, cut),
        _cut(full.bars, cut),
        full.fund[cut:],
        full.covered[cut:],
        full.ewma_eligible[cut:],
        -1,
        anchors=full.anchors,
    )
    with pytest.raises(InputError, match="lookback") as err:
        W.walk_forward(short, [trimmed], date(2024, 2, 1), date(2024, 2, 29), state=state)
    assert err.value.exit_code is ExitCode.INPUT


def _cut(obj: Any, k: int) -> Any:
    return dataclasses.replace(
        obj,
        **{
            f.name: getattr(obj, f.name)[k:]
            for f in dataclasses.fields(obj)
            if isinstance(getattr(obj, f.name), np.ndarray)
        },
    )


def test_a_state_must_be_as_of_the_session_before_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(garch, "fit", _scripted_fit({}))
    s = _series(_returns())
    first = W.walk_forward(CAL, [s], START, date(2024, 1, 31))
    with pytest.raises(InputError, match="as of"):
        W.walk_forward(CAL, [s], date(2024, 2, 2), date(2024, 2, 29), state=first.state)
    second = W.walk_forward(CAL, [s], date(2024, 2, 1), date(2024, 2, 29), state=first.state)
    assert second.state.as_of == date(2024, 2, 29)


def test_no_origin_before_forecast_origin_start() -> None:
    with pytest.raises(InputError, match="forecast_origin_start"):
        W.walk_forward(CAL, [], date(2000, 12, 29), date(2001, 1, 5))


# ---------------------------------------------------------------------------------------
# The integrity check (ADR 0005 decision 4): a planted violation is refused, exit 4
# ---------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_rows() -> pa.Table:
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(
            garch,
            "fit",
            _scripted_fit({date(2024, 1, 31): None, date(2024, 2, 29): FallbackReason.NON_FINITE}),
        )
        return W.walk_forward(CAL, [_series(_returns())], START, date(2024, 3, 27)).rows
    finally:
        mp.undo()


def _planted(rows: pa.Table, change: Callable[[dict[str, Any]], None]) -> pa.Table:
    records = rows.to_pylist()
    fitted = next(k for k, r in enumerate(records) if r["training_end"] is not None)
    change(records[fitted])
    return pa.Table.from_pylist(records, schema=W.ROWS_SCHEMA)


def test_a_planted_training_end_after_its_origin_is_refused(synthetic_rows: pa.Table) -> None:
    W.check_integrity(synthetic_rows)

    def late(r: dict[str, Any]) -> None:
        r["training_end"] = r["origin"] + timedelta(days=1)

    with pytest.raises(OutputInvariantError, match="fitted after their origin") as err:
        W.check_integrity(_planted(synthetic_rows, late))
    assert err.value.exit_code is ExitCode.OUTPUT_INVALID


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(
            fallback=True, fallback_step=1, fallback_reason="nearest_code", fallback_detail="x"
        ),
        lambda r: r.update(
            fallback=True, fallback_step=1, fallback_reason="bound", fallback_detail=None
        ),
        lambda r: r.update(fallback_reason="bound"),
        lambda r: r.update(training_end=None),
        lambda r: r.update(training_start=r["origin"] + timedelta(days=2)),
    ],
    ids=[
        "code-outside-the-list",
        "no-reason-string",
        "code-on-a-plain-row",
        "fitted-without-training-end",
        "start-after-end",
    ],
)
def test_other_planted_violations_are_refused(
    synthetic_rows: pa.Table, change: Callable[[dict[str, Any]], None]
) -> None:
    with pytest.raises(OutputInvariantError) as err:
        W.check_integrity(_planted(synthetic_rows, change))
    assert err.value.exit_code is ExitCode.OUTPUT_INVALID


def test_rows_are_sorted_and_unique(synthetic_rows: pa.Table) -> None:
    keys = list(
        zip(
            *(synthetic_rows[c].to_pylist() for c in ("origin", "security_id", "model", "horizon")),
            strict=True,
        )
    )
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert all(math.isfinite(v) and v > 0 for v in synthetic_rows["value"].to_pylist())


def test_the_ewma_rows_are_the_recursion() -> None:
    """EWMA's rows are the state of §5.3, advanced session by session."""
    s = _series(_returns())
    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(garch, "fit", _scripted_fit({}))
        result = W.walk_forward(CAL, [s], START, date(2024, 1, 10))
    finally:
        mp.undo()
    from norn.volatility.ewma import INITIAL

    state = INITIAL
    x = s.returns.valid_x
    expected = {}
    for i, d in enumerate(CAL.sessions):
        state = ewma_advance(state, float(x[i]), WALK_FORWARD_V1.ewma)
        if START <= d <= date(2024, 1, 10):
            expected[d] = state.variance
    assert {d: r["value"] for d, r in _rows(result, "ewma").items()} == expected


def test_an_aggregates_v_bar_window_expands_from_its_first_return() -> None:
    """``lr_window_aggregate`` (§6.10): a security's V̄ reads the fit window (2,520
    sessions), an aggregate's everything from its first return."""
    cal = _calendar(date(2010, 1, 4), date(2024, 12, 31))
    rng = np.random.default_rng(11)
    series = _series(0.012 * rng.standard_normal(len(cal.sessions)), first_index=5, cal=cal)
    pooled = dataclasses.replace(series, aggregate=True, bars=None)
    i = cal.index(date(2024, 6, 28))
    window = WALK_FORWARD_V1.garch.fit_window_max
    assert i > window
    x = series.returns.valid_x
    own = W.long_run_own(SID, x, series.returns, cal.sessions, i, series, WALK_FORWARD_V1)
    agg = W.long_run_own(SID, x, pooled.returns, cal.sessions, i, pooled, WALK_FORWARD_V1)
    assert isinstance(own, LR.OwnLongRun) and isinstance(agg, LR.OwnLongRun)
    assert (own.n_obs, own.training_start) == (window, cal.sessions[i - window + 1])
    assert own.variance == pytest.approx(
        float(np.mean(np.square(x[i - window + 1 : i + 1]))), rel=1e-12
    )
    assert agg.n_obs == i - 5  # every session after the first bar, which has no return
    assert agg.training_start == cal.sessions[6]
    assert agg.variance == pytest.approx(float(np.nanmean(np.square(x[: i + 1]))), rel=1e-12)
