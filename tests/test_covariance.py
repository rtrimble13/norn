"""The asset-class covariance (A5-4, norn#22; methodology §8.7).

What could silently be wrong: a shrinkage intensity that is not Ledoit and Wolf's (a
matrix that looks reasonable and weights its target wrongly); an EWMA weighted the wrong
way round; a non-PSD matrix repaired instead of refused; a matrix over months a class
has no return in, or over a class that is not present, or including cash; a return after
the origin read; a packing in another order than fafnir's.
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pyarrow as pa
import pytest

from norn.artifacts import datasets as D
from norn.artifacts import writer as WR
from norn.covariance import (
    SERIES_CODES,
    CovarianceNotPsd,
    annualized,
    check_psd,
    covariance_rows,
    ewma_covariance,
    ledoit_wolf,
    origin_covariance,
    pack_upper,
    sample_covariance,
    unpack_upper,
)
from norn.errors import CovarianceRefusal, ExitCode, InputError
from norn.model import COVARIANCE_V1, CovarianceConfig
from test_artifacts import COUNTS, ORIGINS, run_info, tables

#: Six months of three classes: small enough to follow by hand, uneven enough that the
#: intensity is strictly between 0 and 1.
Y = np.array(
    [
        [0.012, -0.004, 0.020],
        [-0.031, 0.006, -0.015],
        [0.025, 0.001, 0.034],
        [0.004, -0.009, -0.002],
        [-0.018, 0.011, -0.027],
        [0.030, 0.002, 0.012],
    ]
)


def _lw_by_hand(y: list[list[float]]) -> tuple[list[list[float]], float]:
    """§8.7's formulas, written out term by term with loops."""
    t, n = len(y), len(y[0])
    mean = [sum(row[i] for row in y) / t for i in range(n)]
    d = [[row[i] - mean[i] for i in range(n)] for row in y]
    s = [[sum(d[k][i] * d[k][j] for k in range(t)) / t for j in range(n)] for i in range(n)]
    r = [[s[i][j] / math.sqrt(s[i][i] * s[j][j]) for j in range(n)] for i in range(n)]
    rbar = sum(r[i][j] for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    f = [
        [s[i][i] if i == j else rbar * math.sqrt(s[i][i] * s[j][j]) for j in range(n)]
        for i in range(n)
    ]
    pi = [
        [sum((d[k][i] * d[k][j] - s[i][j]) ** 2 for k in range(t)) / t for j in range(n)]
        for i in range(n)
    ]
    pi_hat = sum(pi[i][j] for i in range(n) for j in range(n))
    gamma = sum((f[i][j] - s[i][j]) ** 2 for i in range(n) for j in range(n))

    def theta(a: int, i: int, j: int) -> float:  # θ̂_aa,ij
        return sum((d[k][a] ** 2 - s[a][a]) * (d[k][i] * d[k][j] - s[i][j]) for k in range(t)) / t

    rho = sum(pi[i][i] for i in range(n))
    for i in range(n):
        for j in range(n):
            if i != j:
                rho += (rbar / 2) * (
                    math.sqrt(s[j][j] / s[i][i]) * theta(i, i, j)
                    + math.sqrt(s[i][i] / s[j][j]) * theta(j, i, j)
                )
    delta = max(0.0, min(1.0, (pi_hat - rho) / (gamma * t)))
    shrunk = [[delta * f[i][j] + (1 - delta) * s[i][j] for j in range(n)] for i in range(n)]
    return shrunk, delta


def test_the_ledoit_wolf_intensity_is_the_hand_computation() -> None:
    by_hand, delta = _lw_by_hand(Y.tolist())
    got, intensity = ledoit_wolf(Y)
    assert 0.0 < delta < 1.0
    assert intensity == pytest.approx(delta, rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(got, by_hand, rtol=1e-12, atol=1e-18)
    # The target keeps the variances: shrinkage moves only the covariances.
    np.testing.assert_allclose(np.diag(got), np.diag(sample_covariance(Y)), rtol=1e-14)


def test_the_intensity_is_clipped_to_zero_and_one() -> None:
    rng = np.random.default_rng(20261214)
    # Correlations far from equal over many months: the sample is good and the
    # constant-correlation target wrong, so little shrinkage.
    corr = np.array([[1.0, 0.8, -0.5], [0.8, 1.0, 0.0], [-0.5, 0.0, 1.0]])
    long = rng.multivariate_normal(np.zeros(3), corr * 0.04**2, size=2000)
    assert 0.0 <= ledoit_wolf(long)[1] < 0.05
    # Independent classes of equal variance: the target is the truth, and the intensity
    # is clipped at 1.
    assert ledoit_wolf(rng.normal(0.0, 0.04, size=(2000, 3)))[1] == 1.0
    # One class: the target is the sample, and the intensity is 0, not 0/0.
    one, d1 = ledoit_wolf(Y[:, :1])
    assert d1 == 0.0 and one[0, 0] == pytest.approx(sample_covariance(Y[:, :1])[0, 0])


def test_the_ewma_weights_the_latest_month_most_by_hand() -> None:
    lam = 0.9
    t = len(Y)
    w = [lam ** (t - 1 - k) for k in range(t)]
    total = sum(w)
    w = [x / total for x in w]
    mean = [sum(w[k] * Y[k, i] for k in range(t)) for i in range(3)]
    by_hand = [
        [sum(w[k] * (Y[k, i] - mean[i]) * (Y[k, j] - mean[j]) for k in range(t)) for j in range(3)]
        for i in range(3)
    ]
    np.testing.assert_allclose(ewma_covariance(Y, lam), by_hand, rtol=1e-12)
    # Reversing time changes it: the weights follow the calendar.
    assert not np.allclose(ewma_covariance(Y[::-1], lam), by_hand, rtol=1e-6)


def test_both_are_symmetric_to_machine_precision_and_pass_the_psd_check() -> None:
    for m in (ledoit_wolf(Y)[0], ewma_covariance(Y, 0.97)):
        assert np.max(np.abs(m - m.T)) <= 1e-17
        assert check_psd(m) >= -1e-12 * np.linalg.eigvalsh(m)[-1]


def test_a_planted_non_psd_matrix_is_refused_and_never_repaired() -> None:
    planted = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]) * 1e-3
    before = planted.copy()
    with pytest.raises(CovarianceNotPsd, match="never repaired") as err:
        check_psd(planted)
    assert err.value.exit_code == ExitCode.OUTPUT_INVALID == 4
    np.testing.assert_array_equal(planted, before)
    with pytest.raises(CovarianceNotPsd, match="variance that is not positive"):
        check_psd(np.array([[0.0, 0.0], [0.0, 1e-3]]))
    with pytest.raises(CovarianceNotPsd, match="not symmetric"):
        check_psd(np.array([[1e-3, 2e-4], [1e-4, 1e-3]]))
    # float64 noise within psd_tol is not a refusal: a rank-one matrix whose zero
    # eigenvalue came out a hair below zero.
    noisy = np.array([[1.0, 1.0], [1.0, 1.0 - 1e-15]]) * 1e-3
    assert np.linalg.eigvalsh(noisy)[0] < 0.0
    check_psd(noisy)


def test_the_packing_is_fafnirs_row_major_upper_triangle() -> None:
    m = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]])
    assert pack_upper(m) == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    np.testing.assert_array_equal(unpack_upper(pack_upper(m), 3), m)
    assert np.array_equal(annualized(m), 12 * m)


def test_the_configuration_is_appendix_as() -> None:
    assert (
        COVARIANCE_V1.cov_min_months,
        COVARIANCE_V1.cov_ewma_lambda,
        COVARIANCE_V1.psd_tol,
    ) == (60, 0.97, 1e-12)
    with pytest.raises(ValueError, match="psd_tol"):
        CovarianceConfig(60, 0.97, 1e-3)
    with pytest.raises(ValueError, match="cov_ewma_lambda"):
        CovarianceConfig(60, 1.0, 1e-12)


# ---------------------------------------------------------------------------------------
# An origin's matrices
# ---------------------------------------------------------------------------------------


def _month_ends(n: int, first: date = date(2000, 1, 31)) -> tuple[date, ...]:
    out = []
    y, m = first.year, first.month
    for _ in range(n):
        nxt = date(y + (m // 12), m % 12 + 1, 1)
        out.append(date.fromordinal(nxt.toordinal() - 1))
        y, m = nxt.year, nxt.month
    return tuple(out)


MONTHS = _month_ends(100)
ORIGIN = MONTHS[89]
SMALL = CovarianceConfig(cov_min_months=24, cov_ewma_lambda=0.97, psd_tol=1e-12)


def _series(seed: int, start: int = 0) -> tuple[tuple[date, ...], np.ndarray]:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.005, 0.03, size=len(MONTHS))
    r[:start] = np.nan
    return MONTHS, r


def _returns() -> dict[str, tuple[tuple[date, ...], np.ndarray]]:
    return {
        "us_equity": _series(1),
        "ust_intermediate": _series(2),
        "cash": _series(3),
        "intl_developed": _series(4, start=40),  # 50 months up to the origin
        "emerging": _series(5, start=75),  # 15 months: excluded
    }


PRESENT = ("us_equity", "ust_intermediate", "cash", "intl_developed", "emerging")


def test_the_matrix_is_over_the_present_classes_but_cash_from_the_latest_start() -> None:
    got = origin_covariance(ORIGIN, _returns(), PRESENT, SMALL)
    assert got.refused is None
    assert got.classes == ("us_equity", "ust_intermediate", "intl_developed")
    assert [(e.code, e.reason) for e in got.excluded] == [
        ("emerging", CovarianceRefusal.SHORT_HISTORY)
    ]
    assert got.window == MONTHS[40:90] and got.n_months == 50 and got.dropped == ()
    y = np.column_stack([_returns()[c][1][40:90] for c in got.classes])
    np.testing.assert_allclose(got.monthly["lw"], ledoit_wolf(y)[0], rtol=1e-14)
    np.testing.assert_allclose(got.monthly["ewma"], ewma_covariance(y, 0.97), rtol=1e-14)
    assert got.shrinkage == pytest.approx(ledoit_wolf(y)[1])


def test_a_month_without_a_return_is_dropped_for_every_class_and_counted() -> None:
    returns = _returns()
    gap = returns["ust_intermediate"][1].copy()
    gap[60] = np.nan
    returns["ust_intermediate"] = (MONTHS, gap)
    got = origin_covariance(ORIGIN, returns, PRESENT, SMALL)
    assert got.dropped == (MONTHS[60],) and got.n_months == 49
    assert MONTHS[60] not in got.window


def test_returns_after_the_origin_are_never_read() -> None:
    returns = _returns()
    before = origin_covariance(ORIGIN, returns, PRESENT, SMALL)
    for code, (months, r) in returns.items():
        later = r.copy()
        later[90:] = 9.0
        returns[code] = (months, later)
    after = origin_covariance(ORIGIN, returns, PRESENT, SMALL)
    for method in ("lw", "ewma"):
        np.testing.assert_array_equal(before.monthly[method], after.monthly[method])


def test_an_absent_class_is_not_in_it_and_a_short_window_or_no_class_is_refused() -> None:
    got = origin_covariance(ORIGIN, _returns(), ("us_equity", "cash"), SMALL)
    assert got.classes == ("us_equity",) and got.refused is None
    # Version 1's 60 months: intl_developed's 50 exclude it.
    v1 = origin_covariance(ORIGIN, _returns(), PRESENT, COVARIANCE_V1)
    assert v1.classes == ("us_equity", "ust_intermediate")
    # Each class has 70 of its own months, but they share only 50.
    gappy = _returns()
    for code, holes in (("us_equity", slice(30, 50)), ("ust_intermediate", slice(60, 80))):
        r = gappy[code][1].copy()
        r[holes] = np.nan
        gappy[code] = (MONTHS, r)
    short = origin_covariance(ORIGIN, gappy, ("us_equity", "ust_intermediate"), COVARIANCE_V1)
    assert short.refused == CovarianceRefusal.SHORT_WINDOW and short.monthly == {}
    none = origin_covariance(ORIGIN, _returns(), ("cash", "emerging"), SMALL)
    assert none.refused == CovarianceRefusal.NO_CLASS and covariance_rows(none, "x") == []
    with pytest.raises(InputError, match="configuration does not"):
        origin_covariance(ORIGIN, _returns(), ("gold",), SMALL)


# ---------------------------------------------------------------------------------------
# The artifact's rows
# ---------------------------------------------------------------------------------------


def test_the_rows_pack_each_matrix_and_write_into_an_artifact(tmp_path) -> None:  # noqa: ANN001
    got = origin_covariance(ORIGIN, _returns(), PRESENT, SMALL)
    rows = covariance_rows(got, run_info().run_id)
    n = len(got.classes)
    assert len(rows) == 2 * n * (n + 1) // 2
    lw = [r for r in rows if r["series_code"] == SERIES_CODES["lw"]]
    assert [r["position"] for r in lw] == list(range(n * (n + 1) // 2))
    assert tuple(r["value"] for r in lw) == pack_upper(got.monthly["lw"])
    assert [r["row_class_code"] for r in lw if r["row_class_code"] == r["col_class_code"]] == [
        *got.classes
    ]
    assert {r["shrinkage"] for r in lw} == {got.shrinkage}
    assert {r["shrinkage"] for r in rows if r["series_code"] == "ac_cov_ewma"} == {None}

    # Dated on one of the run's origins, the rows pass the writer's checks.
    for r in rows:
        r["origin_date"] = ORIGINS[0]
    table = pa.Table.from_pylist(rows, schema=D.fixed_schema("asset_class_covariance"))
    checked = WR.check_table(run_info(), "asset_class_covariance", table)
    assert checked.num_rows == len(rows)
    artifact = WR.write_artifact(
        tmp_path / "out", run_info(), {**tables(), "asset_class_covariance": table}, COUNTS
    )
    paths = {o["path"] for o in artifact.manifest["outputs"]}
    assert "asset_class_covariance.parquet" in paths
