"""``us_ret_v1``'s run (A5-1, A6-6, norn#19, #29; methodology §7, ``norn.ret_run``).

What could silently be wrong: months or a market that are not the ones the methodology
names (a window that starts elsewhere, a bucket of another review); a predictive
variance that is not the variance model's served one (a carried fit's old V̄, a fallback
row left uncapped above 63 sessions, another origin's refit); an equity premium from
another month, horizon or form; an origin read from a run that is not the only one that
made it; a figure at a month that depends on where the run started.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from golden import (
    EXPECTED_DIR,
    FIRST_ORIGIN,
    GOLDEN_CMA_HISTORY,
    LAST_ORIGIN,
    READS_DIR,
    golden_cma_model,
    golden_inputs,
    golden_model,
    golden_ret_model,
)
from norn import aggregates as AG
from norn import ret_run as RR
from norn import run as RUN
from norn import scoring as S
from norn.cli import main
from norn.data import FixtureSource
from norn.errors import InputError, UsageError
from norn.library import load_model_file, model_file_text
from norn.model import GARCH_V1, UsRetConfig, WalkForwardConfig
from norn.volatility.garch import session_variances

T = date(2024, 6, 28)
ARTIFACTS = [EXPECTED_DIR / "golden_vol.1", EXPECTED_DIR / "golden_cma.1"]
HORIZONS = (21, 63, 126, 252)


def _config() -> UsRetConfig:
    config = golden_ret_model().config
    assert isinstance(config, UsRetConfig)
    return config


def _sources() -> RR.Sources:
    return RR.resolve_sources(golden_ret_model(), _config(), golden_inputs())


def _runs() -> list[S.ScoredRun]:
    return RR.open_runs(ARTIFACTS, _sources(), golden_inputs(), None)


def _compute(start: date, end: date) -> RR.Computed:
    runs, sources = _runs(), _sources()
    return RR.compute_tables(
        FixtureSource(READS_DIR), _config(), sources, start, end,
        lambda origins: RR.input_tables(runs, sources, _config(), origins),
    )  # fmt: skip


@pytest.fixture(scope="module")
def full() -> RR.Computed:
    return _compute(FIRST_ORIGIN, LAST_ORIGIN)


def _at(got: RR.Computed, t: date, series: str) -> dict[tuple[int, int], dict[str, object]]:
    assert got.table is not None
    return {
        (r["security_id"], r["horizon_sessions"]): r
        for r in got.table.to_pylist()
        if r["origin_date"] == t and r["series_code"] == series
    }


# -- The run as a whole --------------------------------------------------------------------


def test_one_month_gives_the_rows_a_longer_run_gives_at_that_month(full: RR.Computed) -> None:
    one = _compute(date(2024, 6, 3), T)
    assert one.origins == [T] and full.origins[0] == date(2024, 1, 31)
    assert len(full.origins) == 13
    assert one.table is not None and full.table is not None
    at_t = full.table.filter(pc.equal(full.table["origin_date"], pa.scalar(T, pa.date32())))
    assert at_t.num_rows > 0 and one.table.equals(at_t.combine_chunks())


def test_every_covered_security_has_a_value_or_a_counted_refusal(full: RR.Computed) -> None:
    from norn import universe as U

    assert full.table is not None
    cov = U.coverage(FixtureSource(READS_DIR), FIRST_ORIGIN, LAST_ORIGIN)
    covered = sum(len(cov.members(o)) for o in full.origins)
    refused = sum(n for k, n in full.refused.items() if k != U.TYPE_UNKNOWN)
    assert full.table.num_rows + refused == covered * 2 * len(HORIZONS)
    sizes = [len(cov.members(o)) for o in full.origins]
    assert full.covered == (min(sizes), max(sizes))


def test_a_range_without_a_month_end_or_before_the_first_origin_is_refused() -> None:
    with pytest.raises(InputError, match="no month-end session"):
        _compute(date(2024, 6, 3), date(2024, 6, 20))
    with pytest.raises(UsageError, match="first origin"):
        _compute(date(2023, 12, 1), T)


# -- The benchmarks, recomputed from the reads --------------------------------------------


def _months(days: Sequence[date]) -> list[tuple[int, int]]:
    return sorted({(d.year, d.month) for d in days})


def test_beta_and_the_shrunk_mean_from_the_reads_by_another_path(full: RR.Computed) -> None:
    """Every common stock's β and shrunk mean at T from the raw reads, with NumPy's
    regression: the months, the market, the buckets and the cross-section are the run's."""
    source = FixtureSource(READS_DIR)
    lo = date(2022, 2, 1)  # the month before history_start
    assert lo.month == GOLDEN_CMA_HISTORY.month - 1
    agg = AG.aggregates(source, lo, T, final_review=True)
    months = _months(agg.sessions)
    rho = {m: 0.0 for m in months}
    mkt = {m: 0.0 for m in months}
    for d, p, r in zip(agg.sessions, agg.rho, agg.total_returns(AG.MARKET), strict=True):
        rho[(d.year, d.month)] += float(p)
        mkt[(d.year, d.month)] += math.log1p(r)
    first = {
        r["security_id"]: r["first_trade_date"]
        for r in source.universe(lo, T).table.to_pylist()
    }  # fmt: skip
    bars: dict[int, dict[tuple[int, int], list[float]]] = {}
    for r in source.prices(lo, T).table.to_pylist():
        d, v = r["trade_date"], r["total_return"]
        if v is None and d == first[r["security_id"]]:
            v = 0.0  # a first bar: its month is not counted below
        x = math.nan if v is None or v > 5.0 else math.log1p(v)
        bars.setdefault(r["security_id"], {}).setdefault((d.year, d.month), []).append(x)

    capm = _at(full, T, "sec_ret_capm")
    js = _at(full, T, "sec_ret_shrunk_mean")
    stocks = sorted({s for s, _ in js} | {1015})  # 1015: a secondary class, in no bucket
    ols: dict[int, tuple[float, float]] = {}
    own: dict[int, tuple[float, float]] = {}
    for sid in stocks:
        got = bars[sid]
        ok = [
            m
            for k, m in enumerate(months)
            if k and m in got and months[k - 1] in got and not np.isnan(got[m]).any()
        ]
        excess = np.array([math.fsum(got[m]) - rho[m] for m in ok])
        y = np.array([math.exp(math.fsum(got[m])) - math.exp(rho[m]) for m in ok])
        x = np.array([math.exp(mkt[m]) - math.exp(rho[m]) for m in ok])
        design = np.column_stack([np.ones(x.size), x])
        coef, ssr, *_ = np.linalg.lstsq(design, y, rcond=None)
        se2 = float(ssr[0]) / (x.size - 2) * float(np.linalg.inv(design.T @ design)[1, 1])
        ols[sid] = (float(coef[1]), se2)
        own[sid] = (float(excess.mean()), float(excess.var(ddof=1)) / excess.size)
    centre = np.mean([b for b, _ in ols.values()])
    spread = np.var([b for b, _ in ols.values()], ddof=1)
    for sid in stocks:
        b, se2 = ols[sid]
        want = centre + spread / (spread + se2) * (b - centre)
        assert capm[(sid, 252)]["beta"] == pytest.approx(want, rel=1e-5), sid

    buckets = {
        r["security_id"]: r["bucket"]
        for r in agg.buckets.to_pylist()
        if r["review_date"] == T and r["security_id"] in own
    }
    for sid, bucket in buckets.items():
        peers = [own[s] for s, k in buckets.items() if k == bucket]
        m_bar = float(np.mean([m for m, _ in peers]))
        noise = float(np.mean([s for _, s in peers]))
        tau2 = max(0.0, float(np.var([m for m, _ in peers], ddof=1)) - noise)
        m, s2 = own[sid]
        weight = min(1.0, max(0.5, s2 / (s2 + tau2)))
        mu = m_bar + (1.0 - weight) * (m - m_bar)
        row = js[(sid, 252)]
        assert row["exp_log_return"] - row["rf_component"] == pytest.approx(12 * mu, abs=1e-6)  # type: ignore[operator]


def test_every_capm_row_is_its_components(full: RR.Computed) -> None:
    for (_, _h), r in _at(full, T, "sec_ret_capm").items():
        gross = math.exp(r["rf_component"]) + r["beta"] * r["erp"]  # type: ignore[arg-type,operator]
        want = math.log(gross) - r["pred_sd"] ** 2 / 2  # type: ignore[operator]
        assert r["exp_log_return"] == pytest.approx(want, abs=2e-7)
        assert r["variance"] is None  # the variance is another model's
    for r in _at(full, T, "sec_ret_shrunk_mean").values():
        assert r["beta"] is None and r["erp"] is None and r["variance"] is None


def test_funds_get_the_capm_return_only(full: RR.Computed) -> None:
    etf = 1046
    assert (etf, 21) in _at(full, T, "sec_ret_capm")
    assert (etf, 21) not in _at(full, T, "sec_ret_shrunk_mean")


# -- The predictive variance (§7.5) ---------------------------------------------------------


def test_pred_sd_is_the_served_garch_t_variance_capped_and_blended(full: RR.Computed) -> None:
    """√ of the sum of the session variances, from the run's own state and parameters,
    at every horizon, the fallback rows included."""
    run = _runs()[0]
    code = "sec_vol_garch_t"
    state = run.dataset("security_state")
    params = run.dataset("security_param")
    assert state is not None and params is not None and full.table is not None
    fits, bars = {}, {}
    for p in params.to_pylist():
        if p["series_code"] == code:
            bars[(p["security_id"], p["refit_date"])] = p["long_run_var_shrunk"]
            if p["omega"] is not None:
                fits[(p["security_id"], p["training_end"])] = p
    rows = {(r["security_id"], r["origin_date"]): r for r in state.to_pylist()}
    kinds = set()
    for r in full.table.to_pylist():
        sid, t, h = r["security_id"], r["origin_date"], r["horizon_sessions"]
        s = rows[(sid, t)]
        fit = fits.get((sid, s[f"{code}__refit"]))
        phi, omega = (1.0, 0.0) if fit is None else (fit["alpha"] + fit["beta"], fit["omega"])
        total = session_variances(s[f"{code}__var_h1"], phi, omega, h, bars[(sid, t)], GARCH_V1)
        assert r["pred_sd"] ** 2 == pytest.approx(math.fsum(total), rel=1e-6)
        assert r["flags"] == (1 if s[f"{code}__fallback"] else 0)
        assert r["input_dq"] == s["input_dq"]
        kinds.add((s[f"{code}__fallback"], fit is None))
    assert kinds == {(False, False), (True, True), (True, False)}


def _state(**row: object) -> pa.Table:
    base = {
        "security_id": 1, "origin_date": T, "input_dq": False, "var_h1": 4e-4,
        "refit": T, "fallback": False, "run_id": "a",
    }  # fmt: skip
    schema = pa.schema(
        [("security_id", pa.int64()), ("origin_date", pa.date32()), ("input_dq", pa.bool_()),
         ("var_h1", pa.float64()), ("refit", pa.date32()), ("fallback", pa.bool_()),
         ("run_id", pa.string())]
    )  # fmt: skip
    return pa.Table.from_pylist([{**base, **row}], schema=schema)


def _param(run_id: str, refit: date, bar: float | None, omega: float | None) -> dict[str, object]:
    fitted = omega is not None
    return {
        "security_id": 1, "series_code": "x", "refit_date": refit, "horizon_sessions": None,
        "training_end": refit, "omega": omega, "alpha": 0.05 if fitted else None,
        "beta": 0.90 if fitted else None, "gamma": None, "kappa": 0.5 if fitted else None,
        "long_run_var_shrunk": bar, "run_id": run_id,
    }  # fmt: skip


def _params(*rows: dict[str, object]) -> pa.Table:
    fields = [("security_id", pa.int64()), ("series_code", pa.string())]
    fields += [("refit_date", pa.date32()), ("horizon_sessions", pa.int32())]
    fields += [("training_end", pa.date32())]
    fields += [(c, pa.float64()) for c in ("omega", "alpha", "beta", "gamma", "kappa")]
    fields += [("long_run_var_shrunk", pa.float64()), ("run_id", pa.string())]
    return pa.Table.from_pylist(list(rows), schema=pa.schema(fields))


MAY, APRIL = date(2024, 5, 31), date(2024, 4, 30)


def _served(state: pa.Table, params: pa.Table) -> tuple[RR.ServedVariance, set[str]]:
    empty = pa.table({"series_code": pa.array([], pa.string())})
    got, used = RR.served_variances(RR.InputTables(state, params, empty), GARCH_V1, (21, 252))
    return got[(T, 1)], used


def test_a_carried_fit_takes_the_month_ends_own_long_run_level() -> None:
    """The refit on T was refused and May's parameters, from another run, are carried: V̄
    is T's, not May's, and both runs were read."""
    params = _params(_param("a", T, 3e-4, None), _param("b", MAY, 9e-4, 2e-5))
    got, used = _served(_state(refit=MAY, fallback=True), params)
    want = math.fsum(session_variances(4e-4, 0.95, 2e-5, 252, 3e-4, GARCH_V1))
    assert got.by_horizon[252] == pytest.approx(want, rel=1e-12)
    assert got.fallback and used == {"a", "b"}


def test_a_row_on_the_ewma_state_is_capped_and_blended_above_63() -> None:
    got, _ = _served(_state(refit=None, fallback=True), _params(_param("a", T, 3e-4, None)))
    want = math.fsum(session_variances(4e-4, 1.0, 0.0, 252, 3e-4, GARCH_V1))
    assert got.by_horizon[252] == pytest.approx(want, rel=1e-12)
    assert got.by_horizon[252] < 252 * 4e-4  # type: ignore[operator]  # toward V̄, not flat
    assert got.by_horizon[21] == pytest.approx(21 * 4e-4, rel=1e-12)


def test_no_value_and_no_long_run_level_are_none_never_a_number() -> None:
    absent, _ = _served(_state(var_h1=None, refit=None), _params(_param("a", T, None, None)))
    assert dict(absent.by_horizon) == {21: None, 252: None}
    short, _ = _served(_state(), _params(_param("a", T, None, 2e-5)))
    assert short.by_horizon[252] is None and short.by_horizon[21] is not None


def test_a_refit_in_no_run_given_or_in_two_that_differ_is_refused() -> None:
    carried = _state(refit=APRIL, fallback=True)
    refused = _param("a", T, 3e-4, None)
    with pytest.raises(InputError, match="in no run given"):
        _served(carried, _params(refused))
    two = _params(refused, _param("b", APRIL, 3e-4, 2e-5), _param("c", APRIL, 3e-4, 3e-5))
    with pytest.raises(InputError, match="different parameters"):
        _served(carried, two)
    with pytest.raises(InputError, match="no refit and no fallback"):
        _served(_state(refit=None), _params(refused))
    with pytest.raises(InputError, match="after it"):
        _served(_state(refit=date(2024, 7, 31)), _params(refused))
    with pytest.raises(InputError, match="no refit of security 1"):
        _served(_state(refit=None, fallback=True), _params(_param("b", APRIL, 3e-4, 2e-5)))


# -- The equity premium (§7.3) ------------------------------------------------------------


def test_the_erp_is_the_ex_valuation_three_year_figure_at_the_same_month_end(
    full: RR.Computed,
) -> None:
    cma = _runs()[1].dataset("cma")
    assert cma is not None
    for t in full.origins:
        mine = {
            (r["series_code"], r["statistic"]): r["value"]
            for r in cma.to_pylist()
            if r["origin_date"] == t
            and r["horizon_sessions"] == 756
            and r["asset_class_code"] in ("us_equity", "cash")
        }
        # A_Y = exp(μ + s²/2) − 1 and G_Y = exp(μ) − 1: the figures, not their inputs.
        equity = 1 + mine[("ac_cma_building_block_exval", "exp_return_arith")]
        cash = 1 + mine[("ac_cma_cash", "exp_return_geo")]
        for h in HORIZONS:
            row = _at(full, t, "sec_ret_capm")[(1001, h)]
            want = equity ** (h / 252) - cash ** (h / 252)
            assert row["erp"] == pytest.approx(want, rel=1e-5)


def test_an_origin_whose_equity_figure_was_refused_has_no_premium() -> None:
    cma = _runs()[1].dataset("cma", (T, T))
    assert cma is not None
    config = golden_cma_model().config
    whole = RR.erp_inputs(cma, config, 3, [T])  # type: ignore[arg-type]
    assert whole[T] is not None
    no_equity = cma.filter(pc.not_equal(cma["series_code"], "ac_cma_building_block_exval"))
    no_cash = cma.filter(pc.not_equal(cma["series_code"], "ac_cma_cash"))
    for table in (no_equity, no_cash):
        assert RR.erp_inputs(table, config, 3, [T]) == {T: None}  # type: ignore[arg-type]


# -- The runs it reads (§7.6) --------------------------------------------------------------


def test_an_origin_in_no_run_or_in_two_is_refused() -> None:
    runs = _runs()
    vol = golden_model().spec
    with pytest.raises(InputError, match="in no run of golden_vol@1"):
        RR.covering(runs[1:], vol, [T])
    with pytest.raises(InputError, match="is in runs"):
        RR.covering([runs[0], runs[0]], vol, [T])
    assert RR.covering(runs, vol, [T])[T] is runs[0]


def test_a_run_of_another_model_or_named_twice_is_refused() -> None:
    source = RUN.SourceSpec(fixture=READS_DIR)
    model, given = golden_ret_model(), golden_inputs()

    def go(artifacts: Sequence[Path], tmp: Path = Path("unused")) -> None:
        RUN.compute(model, T, T, source, tmp, "research", allow_dirty=True,
                    artifacts=artifacts, input_models=given)  # fmt: skip

    with pytest.raises(UsageError, match="name their artifacts with --artifact"):
        go([])
    with pytest.raises(UsageError, match="given twice"):
        go([ARTIFACTS[0], ARTIFACTS[0], ARTIFACTS[1]])
    with pytest.raises(InputError, match="no forecasts"):
        go([EXPECTED_DIR / "realized", *ARTIFACTS])


def test_it_keeps_no_state_has_no_chunked_backfill_and_no_other_model_takes_runs(
    tmp_path: Path,
) -> None:
    model, source = golden_ret_model(), RUN.SourceSpec(fixture=READS_DIR)
    with pytest.raises(UsageError, match="keeps no state"):
        RUN.compute(model, T, T, source, tmp_path, "research", state_dir=tmp_path,
                    allow_dirty=True, artifacts=ARTIFACTS)  # fmt: skip
    with pytest.raises(UsageError, match="keeps no state"):
        RUN.backfill(model, T, T, source, tmp_path, state_dir=tmp_path)
    with pytest.raises(UsageError, match="reads none"):
        RUN.compute(golden_cma_model(), T, T, source, tmp_path, "research", allow_dirty=True,
                    artifacts=ARTIFACTS)  # fmt: skip


def test_a_return_model_file_reads_back_as_its_version(tmp_path: Path) -> None:
    model = golden_ret_model()
    path = tmp_path / "golden_ret-1.json"
    path.write_text(model_file_text(model), encoding="utf-8")
    assert load_model_file(path) == model


def test_the_command_writes_the_run_and_reproduces_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("NORN_GIT_SHA", "0" * 40)
    model = tmp_path / "golden_ret-1.json"
    model.write_text(model_file_text(golden_ret_model()), encoding="utf-8")
    named = []
    for a in ARTIFACTS:
        named += ["--artifact", str(a)]
    for name in ("golden_vol-1.json", "golden_cma-1.json"):
        named += ["--input-model-file", str(EXPECTED_DIR / name)]
    reads = ["--fixture", str(READS_DIR), "--model-file", str(model), *named]
    head = ["--format", "json"]
    args = ["--from", "2024-06-03", "--to", "2024-06-28", "--run-type", "backfill"]
    assert main([*head, "compute", *args, "--out", str(tmp_path / "out"), *reads]) == 0
    made = json.loads(capsys.readouterr().out)
    manifest = json.loads((Path(made["artifact"]) / "manifest.json").read_text(encoding="utf-8"))
    named_runs = {i["run_id"]: i["model"]["name"] for i in manifest["inputs"]
                  if i["read"] == "norn_run"}  # fmt: skip
    assert sorted(named_runs.values()) == ["golden_cma", "golden_vol"]
    assert {o["dataset"] for o in manifest["outputs"]} == {"security_monthend"}
    assert manifest["model"]["name"] == "golden_ret"
    path = str(Path(made["artifact"]) / "manifest.json")
    assert main([*head, "run", "reproduce", path, *reads]) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["same_run_id"] and again["leaving_state"] is None


def test_the_sources_must_be_what_the_benchmarks_read() -> None:
    from dataclasses import replace

    model, given = golden_ret_model(), golden_inputs()
    walk = golden_model().config
    assert isinstance(walk, WalkForwardConfig)
    for change, match in (
        ({"variance_model": "golden_cma@1"}, "not a volatility model"),
        ({"cma_model": "golden_vol@1"}, "not a CMA model"),
        ({"variance_model": "nobody@1"}, "--input-model-file"),
    ):
        config = replace(_config(), **change)
        with pytest.raises(InputError, match=match):
            RR.resolve_sources(model, config, given)
    ewma = replace(_config(), returns=replace(_config().returns, return_sd_source="sec_vol_ewma"))
    with pytest.raises(InputError, match="not a GARCH series"):
        RR.resolve_sources(model, ewma, given)
