"""The regime, size and liquidity slices, the market's history and the promotion rule
(norn#88, A8-6; ADR 0007 decision 6; methodology §9.7, §9.8).

Hand-built markets and prices fix the labels; the golden fixture fixes how they are
made from the reads: the same whatever chunks the history was made in, from the review
an origin follows, and refused from a file that is not this model's.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from golden import EXPECTED_DIR, READS_DIR, golden_model
from norn import aggregates as AG
from norn import report as R
from norn import scoring as S
from norn import slices as SL
from norn.artifacts.datasets import CODE
from norn.cli import main
from norn.data import FixtureSource
from norn.errors import ExitCode, InputError, UsageError
from norn.evaluation import model as M
from norn.evaluation.model import Target
from norn.model import REALIZED_V1
from norn.run import SourceSpec

D = date
GOLDEN_RUN = EXPECTED_DIR / "golden_vol.1"
MODEL_FILE = EXPECTED_DIR / "golden_vol-1.json"
AS_OF = D(2025, 1, 31)
HISTORY_START = D(2022, 3, 1)  # the fixture's prices begin on 2022-01-03
CODE_BLOCK = {"norn_version": "0", "norn_git_sha": "0" * 40}


@pytest.fixture(scope="module")
def model() -> Any:
    return golden_model()


@pytest.fixture(scope="module")
def history_file(tmp_path_factory: pytest.TempPathFactory, model: Any) -> Path:
    path = tmp_path_factory.mktemp("history") / "market.json.gz"
    SL.make_history(
        FixtureSource(READS_DIR), model, path, D(2024, 11, 29), code=CODE_BLOCK,
        start=HISTORY_START,
    )  # fmt: skip
    return path


# ---------------------------------------------------------------------------------------
# Regimes
# ---------------------------------------------------------------------------------------


def test_regimes_by_hand() -> None:
    """Two-session volatility, three values before a regime, the median as threshold.
    Returns x = 1%, 1%, 3%, 1%, 1%, 5%, 2%: x² means over two sessions, in units of 1e-4,
    — 1, 5, 5, 1, 13, 14.5."""
    x = np.array([0.01, 0.01, 0.03, 0.01, 0.01, 0.05, 0.02])
    config = SL.SliceConfig(regime_window=2, regime_crisis_pctile=0.5, regime_min_values=3)
    got = [SL.REGIMES[i] for i in SL.regimes(np.expm1(x), np.zeros(7), REALIZED_V1, config)]
    # Session 4: history (1, 5, 5), median 5, value 5: at it, crisis. Session 5: (1, 1,
    # 5, 5), median 3, value 1: calm. Then 13 and 14.5, each its history's highest.
    assert got == [
        "regime_unclassified", "regime_unclassified", "regime_unclassified",
        "regime_crisis", "regime_calm", "regime_crisis", "regime_crisis",
    ]  # fmt: skip


def test_a_regime_ranks_the_origin_against_its_past_only() -> None:
    """Each label is the quantile's over the values up to t, and no later return moves
    it; a session without a market return has no value once its window is short."""
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.01, 700) * np.exp(np.cumsum(rng.normal(0, 0.05, 700)))
    r[500] = math.nan
    rho = np.zeros(700)
    labels = SL.regimes(r, rho, REALIZED_V1)
    returns = np.log1p(r)
    value = np.full(700, math.nan)
    for t in range(62, 700):
        w = returns[t - 62 : t + 1]
        w = w[~np.isnan(w)]
        value[t] = float(np.mean(w**2))
    known = np.flatnonzero(~np.isnan(value))
    assert SL.REGIMES[labels[known[250]]] == "regime_unclassified"  # 251 values
    checked = set()
    for t in known[251:].tolist():
        threshold = np.quantile(value[known[known <= t]], 0.8)
        expected = "regime_crisis" if value[t] >= threshold else "regime_calm"
        assert SL.REGIMES[labels[t]] == expected, t
        checked.add(expected)
    assert len(checked) == 2
    later = r.copy()
    later[600:] *= 5.0
    assert np.array_equal(SL.regimes(later, rho, REALIZED_V1)[:600], labels[:600])


# ---------------------------------------------------------------------------------------
# Dollar volume
# ---------------------------------------------------------------------------------------


def test_dollar_volume_by_hand() -> None:
    """A five-session window needs four values at 80%. Security 1 trades 1, 2, 3,
    4, 5 dollars; 2 has a null volume on two sessions; 3 is a fund with no volume."""
    days = [D(2024, 3, d) for d in (4, 5, 6, 7, 8, 11)]
    rows = []
    for i, day in enumerate(days):
        rows.append((1, day, 1.0, i + 1))
        rows.append((2, day, 2.0, None if i in (1, 2) else 10))
        rows.append((3, day, 25.0, 0))
    prices = pa.table(
        {
            "security_id": pa.array([r[0] for r in rows], pa.int64()),
            "trade_date": pa.array([r[1] for r in rows], pa.date32()),
            "close_raw": pa.array([r[2] for r in rows], pa.float64()),
            "volume": pa.array([r[3] for r in rows], pa.int64()),
        }
    )
    config = SL.SliceConfig(liquidity_window=5)
    ids, value = SL.dollar_volume(
        prices, days, [3, 4, 5], replace(REALIZED_V1, min_valid_fraction=0.8), config
    )
    assert ids.tolist() == [1, 2, 3]
    # At session 3 only four sessions exist: 1, 2, 3, 4. At 4 the window is whole.
    assert value[0].tolist() == [2.5, 3.0, 4.0]
    assert np.isnan(value[1, 0]) and np.isnan(value[1, 1]) and np.isnan(value[1, 2])
    assert np.isnan(value[2]).all()


# ---------------------------------------------------------------------------------------
# The market's history
# ---------------------------------------------------------------------------------------


def test_a_history_is_the_same_whatever_chunks_made_it(
    tmp_path: Path, history_file: Path, model: Any
) -> None:
    source = FixtureSource(READS_DIR)
    whole = SL.MarketHistory.read(history_file, model)
    assert (whole.sessions[0], whole.sessions[-1]) == (HISTORY_START, D(2024, 11, 29))
    assert [c["from"][:4] for c in whole.chunks] == ["2022", "2023", "2024"]
    one = AG.aggregates(source, HISTORY_START, D(2024, 11, 29))
    assert np.array_equal(whole.total_return, one.total_returns("market"), equal_nan=True)
    assert np.array_equal(whole.rho, one.rho, equal_nan=True)
    # Made to a month still open, then extended: only complete months are held.
    path = tmp_path / "h.json.gz"
    made, added = SL.make_history(
        source, model, path, D(2023, 6, 14), code=CODE_BLOCK, start=HISTORY_START
    )
    assert made.sessions[-1] == D(2023, 5, 31) and added == len(made.sessions)
    before = path.read_bytes()
    _, added = SL.make_history(source, model, path, D(2023, 6, 29), code=CODE_BLOCK)
    assert added == 0 and path.read_bytes() == before
    grown, _ = SL.make_history(source, model, path, D(2024, 11, 29), code=CODE_BLOCK)
    assert grown.sha256() == whole.sha256() and grown.sessions == whole.sessions
    with pytest.raises(UsageError, match="starts on"):
        SL.make_history(source, model, path, AS_OF, code=CODE_BLOCK, start=D(2022, 4, 1))
    block = grown.input_block()
    assert block["read"] == SL.HISTORY_READ and block["args"]["sha256"] == grown.sha256()
    assert set(block) == {
        "read", "relations", "sources", "read_at", "fafnir_version", "args",
    }  # fmt: skip


def test_a_history_that_is_not_the_models_or_not_whole_is_refused(
    tmp_path: Path, history_file: Path, model: Any
) -> None:
    config = replace(model.config, aggregates=replace(model.config.aggregates, size_buckets=4))
    with pytest.raises(InputError, match="another universe"):
        SL.MarketHistory.read(history_file, replace(model, config=config))
    doc = json.loads(gzip.decompress(history_file.read_bytes()))
    doc["total_return"][100] = 0.5
    edited = tmp_path / "edited.json.gz"
    edited.write_bytes(gzip.compress(json.dumps(doc).encode()))
    with pytest.raises(InputError, match="not those it was written with"):
        SL.MarketHistory.read(edited, model)
    with pytest.raises(InputError, match="norn market-history makes one"):
        SL.MarketHistory.read(tmp_path / "none.json.gz", model)


# ---------------------------------------------------------------------------------------
# The slices of a run's origins
# ---------------------------------------------------------------------------------------


def _label(slices: SL.OriginSlices, sid: int, origin: date) -> dict[str, str]:
    codes = slices.codes(
        np.array([True]), np.array([sid]), np.array([(origin - D(1970, 1, 1)).days])
    )
    return {d: slices.dimensions[d][int(c[0])] for d, c in codes.items()}


def test_an_origin_takes_the_review_it_follows(history_file: Path, model: Any) -> None:
    source = FixtureSource(READS_DIR)
    origins = [D(2024, 11, 27), D(2024, 11, 29), D(2024, 12, 2), D(2024, 12, 31)]
    history = SL.MarketHistory.read(history_file, model)
    got = SL.origin_slices(source, model, origins, history)
    agg = AG.aggregates(source, D(2024, 11, 1), D(2024, 12, 31), final_review=True)
    buckets = {
        (r["review_date"], r["security_id"]): f"size_{r['bucket']}" for r in agg.buckets.to_pylist()
    }
    # A month-end's own review holds from its close; the day before, October's.
    follows = dict(zip(origins, [D(2024, 10, 31), D(2024, 11, 29), D(2024, 11, 29),
                                 D(2024, 12, 31)], strict=True))  # fmt: skip
    members = {s for _, s in buckets}
    assert len(members) > 5
    for origin, review in follows.items():
        for sid in members:
            assert _label(got, sid, origin)["size"] == buckets.get((review, sid), "no_bucket")
    etf = _label(got, 1042, D(2024, 12, 2))
    assert etf["size"] == "no_bucket" and etf["liquidity"].startswith("liquidity_")
    assert _label(got, 999_999, D(2024, 12, 2)) == {
        "regime": _label(got, 1042, D(2024, 12, 2))["regime"],
        "size": "no_bucket",
        "liquidity": "no_volume",
    }
    # The liquidity quintiles of November's review, from the prices alone.
    sessions = [d for d in agg.sessions if d <= D(2024, 11, 29)]
    first = sorted(set(_open(source, D(2024, 8, 1), D(2024, 11, 29))))[-63]
    prices = source.prices(first, sessions[-1]).table.to_pylist()
    from norn.universe import coverage

    covered = set(coverage(source, sessions[-1], sessions[-1]).members(sessions[-1]))
    dollars: dict[int, list[float]] = {}
    for r in prices:
        if r["volume"] is not None and r["security_id"] in covered:
            dollars.setdefault(r["security_id"], []).append(r["close_raw"] * r["volume"])
    median = {s: float(np.median(v)) for s, v in dollars.items() if len(v) >= 57}
    ranked = sorted((v, s) for s, v in median.items() if v > 0)
    for k, (_, sid) in enumerate(ranked):
        expected = f"liquidity_{5 * k // len(ranked) + 1}"
        assert _label(got, sid, D(2024, 12, 2))["liquidity"] == expected
    assert len(ranked) > 10
    # Without a history no regime is made; a longer history changes nothing.
    assert "regime" not in SL.origin_slices(source, model, origins).dimensions
    short = SL.origin_slices(source, model, origins, history.before(D(2024, 8, 1)))
    assert short.regime == got.regime
    with pytest.raises(InputError, match="starts on"):
        SL.origin_slices(source, model, [D(2022, 3, 15)], history)
    with pytest.raises(InputError, match="no regime was made"):
        _label(got, 1042, D(2024, 1, 2))


def _open(source: FixtureSource, a: date, b: date) -> list[date]:
    t = source.calendar(a, b).table
    return [d for d, o in zip(t["date"].to_pylist(), t["is_open"].to_pylist(), strict=True) if o]


def test_the_slices_are_codes_fafnir_takes(model: Any) -> None:
    dimensions = SL.origin_slices(FixtureSource(READS_DIR), model, [D(2024, 12, 2)]).dimensions
    for name in (*SL.REGIMES, *(n for names in dimensions.values() for n in names)):
        assert CODE.fullmatch(name), name


# ---------------------------------------------------------------------------------------
# Accuracy by slice
# ---------------------------------------------------------------------------------------


class _Labels:
    """Security 1 in size_1, 2 in size_2; March 4 a crisis, any other day calm."""

    dimensions = {"regime": SL.REGIMES, "size": ("size_1", "size_2", "no_bucket")}

    def codes(self, security: Any, entity: Any, origin: Any) -> dict[str, Any]:
        crisis = origin == (D(2024, 3, 4) - D(1970, 1, 1)).days
        return {
            "regime": np.where(crisis, 1, 0).astype(np.int8),
            "size": np.where(security, np.minimum(entity, 3) - 1, -1).astype(np.int8),
        }


def _row(series: str, sid: int, origin: date, v: float) -> dict[str, Any]:
    return {
        "series_code": series, "level": "security", "entity_code": None, "security_id": sid,
        "origin_date": origin, "horizon_sessions": 1, "provenance": "live", "input_dq": False,
        "fallback": False, "session_variance": [v],
    }  # fmt: skip


def test_accuracy_and_period_cells_by_label() -> None:
    o1, o2 = D(2024, 3, 4), D(2024, 3, 5)
    yes = np.array([True])
    lookup = {
        ("security", None, s, o, 1): Target(o + timedelta(days=1), False, 0.0, rv, yes, 0.0)
        for (s, o), rv in {(1, o1): 1.0, (1, o2): 2.0, (2, o1): 3.0, (2, o2): 1.0}.items()
    }
    lookup[("security", None, 3, o1, 1)] = Target(o2, True, None, None, None)
    rows = [_row(c, s, o, 1.0 if c == "b" else 2.0) for c in ("b", "c")
            for s, o in ((1, o1), (1, o2), (2, o1), (2, o2), (3, o1))]  # fmt: skip
    table = pa.Table.from_pylist(rows)
    out = M.variance_accuracy(
        table, lookup, benchmark_of={"c": "b"}, cadence="daily", labels=_Labels()
    ).to_pylist()
    mse = {
        r["slice"]: (r["value"], r["n"], r["n_pending"])
        for r in out
        if r["series_code"] == "b" and r["measure"] == "mse_var"
    }
    # Forecast 1.0 against RV: errors² 0 (1, o1), 1 (1, o2), 4 (2, o1), 0 (2, o2).
    assert mse == {
        "all": (1.25, 4, 1), "input_clean": (1.25, 4, 1), "fallback_without": (1.25, 4, 1),
        "regime_crisis": (2.0, 2, 1), "regime_calm": (0.5, 2, 0),
        "size_1": (0.5, 2, 0), "size_2": (2.0, 2, 0), "no_bucket": (None, 0, 1),
    }  # fmt: skip
    losses = M.period_losses(table, lookup, benchmark_of={"c": "b"}, labels=_Labels())
    cells = {r["slice"]: r for r in M.comparisons(losses, cadence="daily", alpha=0.05)}
    # The crossed cells are the report's: one security and origin each here.
    crossed = {k for k in cells if "/" in k}
    assert crossed == {
        "regime_crisis/size_1", "regime_crisis/size_2", "regime_calm/size_1",
        "regime_calm/size_2", "regime_crisis/no_bucket",
    }  # fmt: skip
    one = cells["regime_crisis/size_2"]
    # L_Q′ = ln σ̂² + RV/σ̂²: ln 2 + 1.5 against 3.
    assert one["qlike_prime_challenger"] == pytest.approx(math.log(2) + 1.5)
    assert (one["qlike_prime_benchmark"], one["n_pairs"], one["n_months"]) == (3.0, 1, 1)
    assert not {r["slice"] for r in out if "/" in r["slice"]}


# ---------------------------------------------------------------------------------------
# The promotion rule
# ---------------------------------------------------------------------------------------

DIMENSIONS = {"regime": SL.REGIMES, "size": (*(f"size_{b}" for b in range(1, 6)), "no_bucket")}


def _comparison(slice_: str, lower: bool, p: float | None, months: int = 30) -> dict[str, Any]:
    return {
        "challenger": "c", "benchmark": "b", "horizon_sessions": 5, "level": "security",
        "entity_code": None, "slice": slice_, "provenance": "backfilled", "n_months": months,
        "qlike_prime_challenger": 1.0 if lower else 2.0, "qlike_prime_benchmark": 1.5,
        "dm_p_less": p,
    }  # fmt: skip


def _promotion(cells: dict[str, tuple[bool, float | None, int]], **kw: Any) -> dict[str, Any]:
    rows = [_comparison("all", kw.get("lower", True), kw.get("p", 0.01))]
    rows += [_comparison(name, *c) for name, c in cells.items()]
    (one,) = M.promotion(rows, M.PromotionConfig(), kw.get("dimensions", DIMENSIONS))
    return one


CELLS = [f"{r}/size_{b}" for r in ("regime_calm", "regime_crisis") for b in range(1, 6)]


def test_the_promotion_rule_by_hand() -> None:
    # Ten cells, seven lower: 70%, enough. Three worse, none significantly.
    cells = {c: (k < 7, 0.3 if k < 7 else 0.8, 24) for k, c in enumerate(CELLS)}
    got = _promotion(cells)
    assert got["result"] == "meets" and set(got["conditions"].values()) == {True}
    assert (got["cells_voting"], got["cells_lower"], got["cells_share"]) == (10, 7, 0.7)
    # Six of ten: condition (3) fails.
    six = {c: (k < 6, 0.5, 24) for k, c in enumerate(CELLS)}
    assert _promotion(six)["conditions"]["lower_in_enough_cells"] is False
    assert _promotion(six)["result"] == "does_not_meet"
    # One cell significantly worse (p_less 0.96, so 1 − p = 0.04): condition (4) fails.
    worse = {**cells, CELLS[9]: (False, 0.96, 24)}
    got = _promotion(worse)
    assert got["conditions"]["worse_in_no_cell"] is False and got["result"] == "does_not_meet"
    assert [c["cell"] for c in got["cells"] if c.get("worse")] == [CELLS[9]]
    # The same cell with 23 months has no vote: 7 of 9 lower.
    got = _promotion({**cells, CELLS[9]: (False, 0.96, 23)})
    assert (got["result"], got["cells_voting"], got["cells_lower"]) == ("meets", 9, 7)
    # An unclassified regime and no bucket are in no cell.
    extra = {"regime_unclassified/size_1": (False, 0.99, 90),
             "regime_calm/no_bucket": (False, 0.99, 90)}  # fmt: skip
    assert _promotion({**cells, **extra})["cells_voting"] == 10


def test_a_condition_that_cannot_be_judged_is_not_met_nor_failed() -> None:
    got = _promotion({}, dimensions={"size": DIMENSIONS["size"]})
    assert got["conditions"]["lower_in_enough_cells"] is None and not got["cells"]
    assert got["result"] == "not_evaluated"
    # A failed condition decides without the others.
    assert _promotion({}, p=0.2)["result"] == "does_not_meet"
    few = {c: (True, 0.01, 23) for c in CELLS}
    assert _promotion(few)["result"] == "not_evaluated"
    # An aggregate's cells are the two regimes.
    rows = [_comparison("all", True, 0.01), _comparison("regime_calm", True, 0.1),
            _comparison("regime_crisis", True, None)]  # fmt: skip
    rows = [{**r, "level": "aggregate", "entity_code": "us_market"} for r in rows]
    (one,) = M.promotion(rows, M.PromotionConfig(), DIMENSIONS)
    assert (one["cells_voting"], one["result"]) == (2, "meets")


# ---------------------------------------------------------------------------------------
# A score run and a report with the slices
# ---------------------------------------------------------------------------------------


def test_a_score_run_stores_the_slices(tmp_path: Path, history_file: Path, model: Any) -> None:
    import pyarrow.parquet as pq

    def scored(history: Path | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        out = S.score(
            [GOLDEN_RUN], AS_OF, SourceSpec(fixture=READS_DIR), tmp_path, "backfill",
            git_sha="0" * 40, models={model.spec: model},
            months=(D(2024, 12, 1), D(2024, 12, 1)), market_history=history,
        ).summary()  # fmt: skip
        artifact = Path(out["models"][0]["artifact"])
        manifest = json.loads((artifact / "manifest.json").read_text())
        path = next(e["path"] for e in manifest["outputs"] if e["dataset"] == "accuracy")
        return manifest, pq.read_table(artifact / path).to_pylist()

    manifest, rows = scored(history_file)
    limits = {x["code"] for x in manifest["limitations"]}
    assert "regimes_not_sliced" not in limits
    (block,) = [i for i in manifest["inputs"] if i["read"] == SL.HISTORY_READ]
    assert block["args"]["to"] == "2024-11-29"
    # Each dimension partitions the forecasts: its slices' counts add up to all's.
    for series in ("sec_vol_ewma", "sec_vol_garch_t"):
        n = {
            r["slice"]: (r["n"] + r["n_pending"] + r["n_refused"])
            for r in rows
            if (r["series_code"], r["measure"], r["horizon_sessions"]) == (series, "qlike_prime", 5)
        }
        for prefix, none in (("regime_", None), ("size_", "no_bucket"),
                             ("liquidity_", "no_volume")):  # fmt: skip
            parts = [v for k, v in n.items() if k.startswith(prefix) or k == none]
            assert sum(parts) == n["all"], prefix
    assert {r["slice"] for r in rows if r["measure"] == "var_hit_rate_95"} >= {
        "size_1", "no_bucket",
    }  # fmt: skip
    without, bare = scored(None)
    assert "regimes_not_sliced" in {x["code"] for x in without["limitations"]}
    assert not [r for r in bare if r["slice"].startswith("regime_")]
    assert without["run_id"] != manifest["run_id"]
    kept = [r for r in rows if not r["slice"].startswith("regime_")]
    assert [{**r, "run_id": ""} for r in kept] == [{**r, "run_id": ""} for r in bare]


def test_the_report_states_the_whole_rule(
    tmp_path: Path, history_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "--format", "json", "report", "--as-of", "2025-01-31", "--artifact", str(GOLDEN_RUN),
        "--fixture", str(READS_DIR), "--out", str(tmp_path), "--allow-dirty",
        "--from", "2024-12", "--to", "2025-01", "--model-file", str(MODEL_FILE),
        "--market-history", str(history_file),
    ]  # fmt: skip
    code = main(argv)
    payload = json.loads(capsys.readouterr().out)
    assert code == ExitCode.OK, payload
    doc = R.check_report(Path(payload["report"]).parent)
    # Two months: no cell has twenty-four, so (3) and (4) have no vote to count.
    for p in doc["promotion"]:
        assert p["cells_voting"] == 0 and len(p["cells"]) == 10
        assert p["conditions"]["lower_in_enough_cells"] is None
        assert p["result"] in ("does_not_meet", "not_evaluated")
    assert {v["promotion_rule"] for v in doc["verdicts"]} <= {"does_not_meet", "not_evaluated"}
    slices = {r["slice"] for r in doc["comparisons"]}
    assert any(s.startswith("regime_") and "/" in s for s in slices)
    assert "## The promotion rule" in (Path(payload["report"]).parent / "report.md").read_text()


def test_norn_market_history_on_the_command_line(
    tmp_path: Path, history_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "--format", "json", "market-history", "--model-file", str(MODEL_FILE),
        "--from", "2022-03-01", "--to", "2024-11-29", "--fixture", str(READS_DIR),
        "--file", str(tmp_path / "new" / "h.json.gz"), "--allow-dirty",
    ]  # fmt: skip
    assert main(argv) == ExitCode.OK
    first = json.loads(capsys.readouterr().out)
    assert first["sessions_added"] == first["sessions"] == 693
    assert first["sha256"] == SL.MarketHistory.read(history_file, golden_model()).sha256()
    assert main(argv) == ExitCode.OK
    assert json.loads(capsys.readouterr().out)["sessions_added"] == 0
