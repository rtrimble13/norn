"""The generic evaluation layer against hand-computed examples (test strategy §6; norn#32).

Each example is small enough to do on paper, and the arithmetic is written beside it.
The expected values are the arithmetic's, not the module's output copied back; a
chi-squared, t or normal tail is the only thing looked up. χ²(2) has the closed form
P(χ²₂ > x) = exp(−x/2), used where it helps.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from norn.evaluation import generic as g

LN2 = math.log(2.0)


# --------------------------------------------------------------------------- losses


def test_qlike_mse_and_the_comparison_form() -> None:
    # RV = (2, 1), σ̂² = (1, 2).
    # L_Q: ratio 2 → 2 − ln 2 − 1 = 1 − ln 2; ratio ½ → ½ + ln 2 − 1 = ln 2 − ½.
    # L_Q′: ln 1 + 2/1 = 2; ln 2 + 1/2.
    # MSE: (2 − 1)² = 1; (1 − 2)² = 1.
    rv, f = [2.0, 1.0], [1.0, 2.0]
    np.testing.assert_allclose(g.qlike(rv, f), [1 - LN2, LN2 - 0.5], rtol=1e-15)
    np.testing.assert_allclose(g.qlike_comparison(rv, f), [2.0, LN2 + 0.5], rtol=1e-15)
    np.testing.assert_allclose(g.mse(rv, f), [1.0, 1.0], rtol=1e-15)
    # The two forms differ by ln RV + 1, common to every model on the same target.
    np.testing.assert_allclose(
        g.qlike_comparison(rv, f) - g.qlike(rv, f), np.log(rv) + 1.0, rtol=1e-14
    )


def test_qlike_is_zero_at_a_perfect_forecast_and_needs_a_positive_target() -> None:
    np.testing.assert_allclose(g.qlike([0.5, 3.0], [0.5, 3.0]), [0.0, 0.0], atol=1e-15)
    with pytest.raises(ValueError, match="qlike_comparison"):
        g.qlike([0.0], [1.0])
    # L_Q′ exists at RV = 0: ln 4 + 0.
    np.testing.assert_allclose(g.qlike_comparison([0.0], [4.0]), [math.log(4.0)])
    with pytest.raises(ValueError, match="positive"):
        g.qlike_comparison([1.0], [0.0])


# --------------------------------------------------------------------------- HAC

# x = (1, 2, 3, 4): x̄ = 2.5, u = (−1.5, −0.5, 0.5, 1.5), T = 4.
# γ̂₀ = (2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25
# γ̂₁ = (u₂u₁ + u₃u₂ + u₄u₃)/4 = (0.75 − 0.25 + 0.75)/4 = 0.3125
# γ̂₂ = (u₃u₁ + u₄u₂)/4 = (−0.75 − 0.75)/4 = −0.375
# ℓ = 0: Ω̂ = 1.25
# ℓ = 1: w₁ = ½;           Ω̂ = 1.25 + 2·½·0.3125 = 1.5625
# ℓ = 2: w₁ = ⅔, w₂ = ⅓;   Ω̂ = 1.25 + 2·⅔·0.3125 − 2·⅓·0.375 = 17/12
X4 = [1.0, 2.0, 3.0, 4.0]


@pytest.mark.parametrize(("lags", "expected"), [(0, 1.25), (1, 1.5625), (2, 17 / 12)])
def test_newey_west_at_a_given_lag(lags: int, expected: float) -> None:
    assert g.newey_west(X4, lags=lags) == pytest.approx(expected, rel=1e-15)


# Hansen and Hodrick's, without the weights: ℓ = 1: 1.25 + 2·0.3125 = 1.875;
# ℓ = 2: 1.875 − 2·0.375 = 1.125; a series that swings can give a negative one:
# u = (1, −1, 1, −1), γ̂₀ = 1, γ̂₁ = −3/4, Ω̂ = 1 − 1.5 = −0.5.
@pytest.mark.parametrize(("lags", "expected"), [(0, 1.25), (1, 1.875), (2, 1.125)])
def test_hansen_hodrick_at_a_given_lag(lags: int, expected: float) -> None:
    assert g.hansen_hodrick(X4, lags=lags) == pytest.approx(expected, rel=1e-15)


def test_hansen_hodrick_can_be_negative() -> None:
    assert g.hansen_hodrick([1.0, -1.0, 1.0, -1.0], lags=1) == pytest.approx(-0.5, rel=1e-15)


def test_hac_covariance_of_a_mean_is_the_long_run_variance_over_t() -> None:
    # With X a column of ones, V = (1/T) S (1/T) and S = T Ω̂: V = Ω̂/T = (17/12)/4.
    u = np.array(X4) - 2.5
    cov = g.hac_covariance(np.ones((4, 1)), u, lags=2)
    assert cov[0, 0] == pytest.approx(17 / 48, rel=1e-14)


@pytest.mark.parametrize(
    ("n", "floor", "expected"),
    [
        (100, 0, 4),  # 4 (1)^{2/9} = 4
        (50, 0, 3),  # 4 (0.5)^{2/9} = 3.43
        (1000, 0, 6),  # 4 (10)^{2/9} = 6.67
        (1000, 20, 20),  # the floor wins: a 21-session target on daily origins
    ],
)
def test_newey_west_lag_rule(n: int, floor: int, expected: int) -> None:
    assert g.newey_west_lag(n, lag_floor=floor) == expected


def test_lags_must_fit_the_sample() -> None:
    with pytest.raises(ValueError, match="observations"):
        g.newey_west(X4, lags=4)
    with pytest.raises(ValueError, match="zero or more"):
        g.newey_west(X4, lags=-1)
    with pytest.raises(ValueError, match="integer"):
        g.newey_west(X4, lags=1.5)  # type: ignore[arg-type]


def test_no_lag_count_has_a_default() -> None:
    """ADR 0007 decision 1: a forgotten HAC lag cannot happen silently."""
    seen = []
    for name, fn in inspect.getmembers(g, inspect.isfunction):
        if fn.__module__ != g.__name__ or name.startswith("_"):
            continue
        for pname in ("lags", "lag_floor"):
            param = inspect.signature(fn).parameters.get(pname)
            if param is None:
                continue
            seen.append(name)
            assert param.kind is inspect.Parameter.KEYWORD_ONLY, (name, pname)
            assert param.default is inspect.Parameter.empty, (name, pname)
    assert set(seen) >= {
        "newey_west",
        "newey_west_lag",
        "hansen_hodrick",
        "hac_covariance",
        "mincer_zarnowitz",
        "diebold_mariano",
        "clark_west",
    }


# --------------------------------------------------------------------------- Mincer–Zarnowitz


def test_mincer_zarnowitz_levels() -> None:
    # σ̂² = (1, 2, 3, 4), RV = (1, 3, 3, 5).
    # z̄ = 2.5, ȳ = 3; S_zz = 5, S_zy = (−1.5)(−2) + (1.5)(2) = 6.
    # c₁ = 6/5 = 1.2, c₀ = 3 − 1.2·2.5 = 0.
    # fitted (1.2, 2.4, 3.6, 4.8), e = (−0.2, 0.6, −0.6, 0.2).
    # SSR = 0.04 + 0.36 + 0.36 + 0.04 = 0.8, SST = 4 + 0 + 0 + 4 = 8, R² = 0.9.
    # ℓ = 0: X′X = [[4, 10], [10, 30]], det 20, (X′X)⁻¹ = [[1.5, −0.5], [−0.5, 0.2]].
    # S = ∑ e² x x′: S₀₀ = 0.8, S₀₁ = ∑ e² z = 0.04 + 0.72 + 1.08 + 0.16 = 2.0,
    #     S₁₁ = ∑ e² z² = 0.04 + 1.44 + 3.24 + 0.64 = 5.36.
    # (X′X)⁻¹S = [[0.2, 0.32], [0, 0.072]];  V = that · (X′X)⁻¹ = [[0.14, −0.036],
    #     [−0.036, 0.0144]];  se(c₀) = √0.14, se(c₁) = 0.12.
    # Wald: (c − (0, 1)) = (0, 0.2); det V = 0.002016 − 0.001296 = 0.00072;
    #     (V⁻¹)₁₁ = 0.14/0.00072; W = 0.04 · 0.14/0.00072 = 70/9.
    # p = exp(−W/2) = exp(−35/9).
    mz = g.mincer_zarnowitz([1, 3, 3, 5], [1, 2, 3, 4], form="levels", lags=0)
    assert mz.intercept == pytest.approx(0.0, abs=1e-14)
    assert mz.slope == pytest.approx(1.2, rel=1e-14)
    assert mz.r_squared == pytest.approx(0.9, rel=1e-14)
    assert mz.intercept_se == pytest.approx(math.sqrt(0.14), rel=1e-12)
    assert mz.slope_se == pytest.approx(0.12, rel=1e-12)
    assert mz.wald == pytest.approx(70 / 9, rel=1e-12)
    assert mz.p_value == pytest.approx(math.exp(-35 / 9), rel=1e-12)
    assert (mz.n, mz.lags, mz.form) == (4, 0, "levels")


def test_mincer_zarnowitz_logs_regresses_the_logarithms() -> None:
    # In logs the regression is of ln RV on ln σ̂²: RV = e^{(1,3,3,5)}, σ̂² = e^{(1,2,3,4)}
    # is the levels example above, coefficient for coefficient.
    mz = g.mincer_zarnowitz(np.exp([1, 3, 3, 5]), np.exp([1, 2, 3, 4]), form="logs", lags=0)
    assert mz.slope == pytest.approx(1.2, rel=1e-12)
    assert mz.wald == pytest.approx(70 / 9, rel=1e-10)
    with pytest.raises(ValueError, match="positive"):
        g.mincer_zarnowitz([0, 1, 2], [1, 1, 2], form="logs", lags=0)
    with pytest.raises(ValueError, match="form"):
        g.mincer_zarnowitz([1, 2, 3], [1, 2, 3], form="level", lags=0)


# --------------------------------------------------------------------------- Diebold–Mariano


def test_diebold_mariano_with_the_hln_correction() -> None:
    # d = (1, 2, 3, 4): d̄ = 2.5, Ω̂(ℓ = 1) = 1.5625 (above), √(Ω̂/T) = √0.390625 = 0.625.
    # Uncorrected DM = 2.5/0.625 = 4.
    # h = 1: HLN² = (T + 1 − 2 + 0)/T = 3/4      → DM = 4·√0.75 = 2√3.
    # h = 2: HLN² = (4 + 1 − 4 + 2/4)/4 = 0.375  → DM = 4·√0.375 = √6.
    # p from t₃.
    dm = g.diebold_mariano(X4, lags=1, horizon=1)
    assert dm.mean == 2.5
    assert dm.long_run_variance == pytest.approx(1.5625, rel=1e-15)
    assert dm.statistic == pytest.approx(2 * math.sqrt(3), rel=1e-14)
    assert dm.p_two_sided == pytest.approx(0.04051932635383402, rel=1e-9)
    # A positive mean difference is evidence that A's loss is higher: p_less near one.
    assert dm.p_less == pytest.approx(1 - 0.04051932635383402 / 2, rel=1e-9)

    dm2 = g.diebold_mariano(X4, lags=1, horizon=2)
    assert dm2.statistic == pytest.approx(math.sqrt(6), rel=1e-14)
    assert dm2.p_two_sided == pytest.approx(0.09172111331157186, rel=1e-9)


def test_diebold_mariano_refuses_a_degenerate_difference() -> None:
    with pytest.raises(ValueError, match="zero long-run variance"):
        g.diebold_mariano([0.5, 0.5, 0.5], lags=0, horizon=1)


# --------------------------------------------------------------------------- VaR backtests


def test_kupiec() -> None:
    # T = 10, N = 2, a = 0.1.
    # restricted   8 ln 0.9 + 2 ln 0.1 = −0.842884 − 4.605170 = −5.448054
    # unrestricted 8 ln 0.8 + 2 ln 0.2 = −1.785148 − 3.218876 = −5.004024
    # LR = −2(−5.448054) + 2(−5.004024) = 0.888060.
    hits = [0, 0, 1, 0, 0, 0, 0, 1, 0, 0]
    k = g.kupiec(hits, alpha=0.1)
    assert (k.n, k.hits) == (10, 2)
    assert k.statistic == pytest.approx(0.8880601517376441, rel=1e-12)
    assert k.p_value == pytest.approx(0.3460035302561749, rel=1e-9)


def test_kupiec_with_no_hits_takes_zero_log_zero_as_zero() -> None:
    # N = 0: LR = −2 · 10 ln 0.9 + 2 · 10 ln 1 = 2.107210.
    k = g.kupiec([0] * 10, alpha=0.1)
    assert k.statistic == pytest.approx(-20 * math.log(0.9), rel=1e-14)


def test_christoffersen() -> None:
    # Hits (0,0,1,1,1,0,0,0,0,0): T = 10, N = 3.
    # Pairs: 00 01 11 11 10 00 00 00 00 → n₀₀ = 5, n₀₁ = 1, n₁₀ = 1, n₁₁ = 2.
    # π = 3/9 = ⅓, π₀₁ = 1/6, π₁₁ = ⅔.
    # restricted   6 ln ⅔ + 3 ln ⅓                    = −2.432791 − 3.295837 = −5.728628
    # unrestricted 5 ln ⅚ + ln ⅙ + ln ⅓ + 2 ln ⅔      = −0.911608 − 1.791759
    #                                                   − 1.098612 − 0.810930 = −4.612909
    # LR_ind = 11.457256 − 9.225818 = 2.231438 (to the rounding above).
    # LR_POF (T = 10, N = 3, a = 0.1):
    #   −2(7 ln 0.9 + 3 ln 0.1) + 2(7 ln 0.7 + 3 ln 0.3)
    #   = −2(−0.737524 − 6.907755) + 2(−2.496741 − 3.611918) = 15.290558 − 12.217318
    #   = 3.073240.
    # LR_cc = 5.304678; p = exp(−LR_cc/2).
    c = g.christoffersen([0, 0, 1, 1, 1, 0, 0, 0, 0, 0], alpha=0.1)
    assert (c.n00, c.n01, c.n10, c.n11) == (5, 1, 1, 2)
    assert c.independence == pytest.approx(2.231435513142097, rel=1e-12)
    assert c.independence_p == pytest.approx(0.13522815768706561, rel=1e-9)
    lr_pof = 3.07327173607597
    assert c.conditional_coverage == pytest.approx(lr_pof + 2.231435513142097, rel=1e-12)
    assert c.conditional_coverage_p == pytest.approx(
        math.exp(-(lr_pof + 2.231435513142097) / 2), rel=1e-12
    )
    # LR_cc is LR_POF plus LR_ind: Kupiec on the same hits.
    assert g.kupiec([0, 0, 1, 1, 1, 0, 0, 0, 0, 0], alpha=0.1).statistic == pytest.approx(lr_pof)


def test_christoffersen_independent_hits_score_zero() -> None:
    # (0,1,1,0,0,0,1,0,0,0): n₀₀ = 4, n₀₁ = 2, n₁₀ = 2, n₁₁ = 1, so π₀₁ = π₁₁ = π = ⅓
    # and the two likelihoods are equal: LR_ind = 0.
    c = g.christoffersen([0, 1, 1, 0, 0, 0, 1, 0, 0, 0], alpha=0.1)
    assert (c.n00, c.n01, c.n10, c.n11) == (4, 2, 2, 1)
    assert c.independence == pytest.approx(0.0, abs=1e-13)


def test_hits_must_be_zero_or_one() -> None:
    with pytest.raises(ValueError, match="0 or 1"):
        g.kupiec([0, 2], alpha=0.05)
    with pytest.raises(ValueError, match="alpha"):
        g.kupiec([0, 1], alpha=1.0)


# --------------------------------------------------------------------------- ES backtest


def test_es_z2() -> None:
    # X = (−3, 1, −1, 0.5), VaR = 2 throughout, a = 0.25, T = 4: only X₁ = −3 < −2 hits.
    # ES₁ = 3:   Z2 = (−3/3)/(4 · 0.25) + 1 = −1 + 1 = 0     (the forecast's tail held).
    # ES₁ = 2.5: Z2 = (−3/2.5)/1 + 1 = −0.2                  (the tail was understated).
    x, var = [-3.0, 1.0, -1.0, 0.5], [2.0] * 4
    assert g.es_z2(x, var, [3.0, 3.0, 3.0, 3.0], alpha=0.25) == pytest.approx(0.0, abs=1e-15)
    assert g.es_z2(x, var, [2.5, 3.0, 3.0, 3.0], alpha=0.25) == pytest.approx(-0.2, rel=1e-14)


def test_es_z2_pvalue_is_the_share_of_draws_at_or_below() -> None:
    # VaR = 2, ES = (2.5, 3, 3, 3), a = 0.25. Four draws:
    #   (−5, 0, 0, 0): −5/2.5 + 1 = −1
    #   (−3, 0, 0, 0): −3/2.5 + 1 = −0.2
    #   ( 0, 0, 0, 0):           1
    #   ( 0, −6, 0, 0): −6/3 + 1 = −1
    # Observed −0.1: three of the four are at or below → p = 0.75. (Not −0.2 itself: in
    # binary floating point −3/2.5 + 1 lands a hair above it, and a tie is no test.)
    sims = [[-5, 0, 0, 0], [-3, 0, 0, 0], [0, 0, 0, 0], [0, -6, 0, 0]]
    es = [2.5, 3.0, 3.0, 3.0]
    assert g.es_z2_pvalue(-0.1, sims, [2.0] * 4, es, alpha=0.25) == 0.75


def test_es_must_be_a_loss_at_least_var() -> None:
    with pytest.raises(ValueError, match="at least VaR"):
        g.es_z2([-1.0], [2.0], [1.0], alpha=0.05)


# --------------------------------------------------------------------------- returns


def test_oos_r2() -> None:
    # y = (1, 2, 3), M̂ = (1, 2, 2), baseline 0: ∑(y − M̂)² = 1, ∑ y² = 14 → 1 − 1/14.
    assert g.oos_r2([1, 2, 3], [1, 2, 2], [0, 0, 0]) == pytest.approx(13 / 14, rel=1e-15)
    with pytest.raises(ValueError, match="zero squared error"):
        g.oos_r2([1, 2], [0, 0], [1, 2])


def test_clark_west() -> None:
    # y = (1, 2, 3, 4), M̂ = (1, 1, 3, 3), baseline 0:
    # f = y² − [(y − M̂)² − M̂²] = (1 − 0 + 1, 4 − 1 + 1, 9 − 0 + 9, 16 − 1 + 9)
    #   = (2, 4, 18, 24); f̄ = 12; u = (−10, −8, 6, 12).
    # γ̂₀ = (100 + 64 + 36 + 144)/4 = 86; γ̂₁ = (80 − 48 + 72)/4 = 26.
    # ℓ = 0: t = 12/√(86/4)  = 12/√21.5;  ℓ = 1: Ω̂ = 86 + 26 = 112, t = 12/√28.
    # One-sided p against N(0, 1).
    y, m, b = [1, 2, 3, 4], [1, 1, 3, 3], [0, 0, 0, 0]
    cw0 = g.clark_west(y, m, b, lags=0)
    assert cw0.mean == 12.0
    assert cw0.statistic == pytest.approx(12 / math.sqrt(21.5), rel=1e-14)
    assert cw0.p_value == pytest.approx(0.004826937407846361, rel=1e-9)
    cw1 = g.clark_west(y, m, b, lags=1)
    assert cw1.statistic == pytest.approx(12 / math.sqrt(28), rel=1e-14)
    assert cw1.p_value == pytest.approx(0.011671101006445408, rel=1e-9)


# --------------------------------------------------------------------------- inputs


def test_inputs_are_refused_not_coerced() -> None:
    with pytest.raises(ValueError, match="length"):
        g.mse([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="not finite"):
        g.mse([1.0, math.nan], [1.0, 1.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        g.mse([[1.0]], [[1.0]])
    with pytest.raises(ValueError, match="empty"):
        g.newey_west([], lags=0)


# --------------------------------------------------------------------------- model fit


def test_ljung_box() -> None:
    # x = (1, 2, 3, 4): u = (−1.5, −0.5, 0.5, 1.5), ∑u² = 5.
    # ρ̂₁ = (0.75 − 0.25 + 0.75)/5 = 0.25; ρ̂₂ = (−0.75 − 0.75)/5 = −0.3.
    # L = 1: Q = 4·6·(0.0625/3) = 0.5.
    # L = 2: Q = 24·(0.0625/3 + 0.09/2) = 1.58; p = exp(−Q/2).
    one = g.ljung_box(X4, lags=1)
    assert one.statistic == pytest.approx(0.5, rel=1e-14)
    two = g.ljung_box(X4, lags=2)
    assert two.statistic == pytest.approx(1.58, rel=1e-14)
    assert two.p_value == pytest.approx(math.exp(-0.79), rel=1e-12)
    with pytest.raises(ValueError, match="at least one lag"):
        g.ljung_box(X4, lags=0)


def test_arch_lm() -> None:
    # z = (1, 2, 1, 2): z² = (1, 4, 1, 4); regress (4, 1, 4) on [1, (1, 4, 1)]: an exact
    # line y = 5 − x, R² = 1, LM = T·R² = 3 against χ²(1).
    lm = g.arch_lm([1.0, 2.0, 1.0, 2.0], lags=1)
    assert lm.n == 3
    assert lm.statistic == pytest.approx(3.0, rel=1e-12)
    assert lm.p_value == pytest.approx(0.08326451666355039, rel=1e-9)


def test_engle_ng_is_the_regression_it_names() -> None:
    # Against the normal equations written out: z²_t on [1, S⁻, S⁻z_{t−1}, S⁺z_{t−1}].
    z = np.array([0.5, -1.2, 0.3, -0.7, 1.5, -2.0, 0.1, 0.9, -0.4, 1.1, -1.6, 0.2])
    y, prev = z[1:] ** 2, z[:-1]
    neg = (prev < 0).astype(float)
    x = np.column_stack([np.ones(y.size), neg, neg * prev, (1 - neg) * prev])
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    e = y - x @ beta
    se = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * (e @ e) / (y.size - 4))
    r2 = 1 - (e @ e) / ((y - y.mean()) ** 2).sum()
    en = g.engle_ng(z)
    assert en.sign_t == pytest.approx(beta[1] / se[1], rel=1e-10)
    assert en.negative_size_t == pytest.approx(beta[2] / se[2], rel=1e-10)
    assert en.positive_size_t == pytest.approx(beta[3] / se[3], rel=1e-10)
    assert en.joint == pytest.approx(y.size * r2, rel=1e-10)


def test_ks_uniform() -> None:
    # u = (0.25, 0.75): D⁺ = max(½ − ¼, 1 − ¾) = ¼, D⁻ = max(¼ − 0, ¾ − ½) = ¼ → D = ¼.
    ks = g.ks_uniform([0.25, 0.75])
    assert ks.statistic == pytest.approx(0.25)
    with pytest.raises(ValueError, match="outside"):
        g.ks_uniform([1.5])


def test_christoffersen_counts_agrees_with_the_sequence() -> None:
    hits = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    a = g.christoffersen(hits, alpha=0.1)
    b = g.christoffersen_counts(5, 1, 1, 2, n=10, hits=3, alpha=0.1)
    assert a == b
