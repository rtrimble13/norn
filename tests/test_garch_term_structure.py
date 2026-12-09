"""The term structure, the cap and blend, and VaR and ES (methodology §6.5, §6.6,
§6.11; test strategy 3).

Held to fafnir's contract example (the values ``duk`` serves, fafnir ADR 0044), to
values worked by hand, to the per-session recursion, and to a long simulation of the
GJR-skew-t process, where the exact persistence α + β + γκ is what makes them agree.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from garch_sim import Truth, two_piece_draws
from norn.model import GARCH_V1
from norn.volatility import ewma
from norn.volatility import garch as g

EXAMPLE = Path(__file__).parent / "fixtures" / "forecast-horizons.example.json"
#: fafnir's doc/schemas/examples/forecast-horizons.example.json at d8253008, byte for
#: byte (CLAUDE.md, invariant 15). Refresh: copy the file from fafnir and update this.
EXAMPLE_SHA256 = "f7afd3b9035d590ba5592e6155ab06189539cd54f0b0c2e19eb0918de419e64f"
CFG = GARCH_V1


def _cases() -> list[dict[str, object]]:
    data = json.loads(EXAMPLE.read_text())
    return [c for c in data["cases"] if c["method"] != "ewma"]


def test_the_example_is_fafnirs_unedited() -> None:
    assert hashlib.sha256(EXAMPLE.read_bytes()).hexdigest() == EXAMPLE_SHA256
    constants = json.loads(EXAMPLE.read_text())["constants"]
    assert constants == {
        "phi_cap": CFG.phi_cap,
        "blend_start_h": CFG.blend_start_h,
        "blend_delta": CFG.blend_delta,
    }


@pytest.mark.parametrize("case", _cases(), ids=lambda c: str(c["name"]))
def test_horizons_var_and_es_equal_the_contract_example(case: dict) -> None:
    """norn's closed forms and the values duk serves agree (test strategy 3)."""
    p, expected = case["params"], case["expected"]
    phi = p["alpha"] + p["beta"] + p["gamma"] * p["kappa"]
    assert math.isclose(phi, expected["phi"], rel_tol=1e-15)
    assert math.isclose(p["omega"] / (1 - phi), expected["long_run_variance"], rel_tol=1e-12)
    assert g.persistence_capped(phi, CFG) is expected["persistence_capped"]
    v1, vbar = case["var_h1"], p["long_run_var_shrunk"]
    for h, value in expected["variance"].items():
        closed = g.horizon_variance(v1, phi, p["omega"], int(h), vbar, CFG)
        summed = float(g.session_variances(v1, phi, p["omega"], int(h), vbar, CFG).sum())
        assert math.isclose(closed, value, rel_tol=1e-12)
        assert math.isclose(summed, value, rel_tol=1e-12)
    tails = g.TailConstants(
        "stated", (0.05, 0.01), (p["z_q95"], p["z_q99"]), (p["z_es95"], p["z_es99"])
    )
    rf = {int(k): v for k, v in case["rf_log_return"].items()}
    for row in g.var_es(tails, v1, phi, p["omega"], rf, CFG):
        assert math.isclose(
            row.var, expected["var"][str(row.horizon)][str(row.level)], rel_tol=1e-12
        )
        assert math.isclose(row.es, expected["es"][str(row.horizon)][str(row.level)], rel_tol=1e-12)
        assert row.approximation is (row.horizon > 1)
        assert row.limitation == ("var_10d_approximation" if row.horizon > 1 else None)


def test_the_ewma_benchmark_equals_the_contract_example() -> None:
    """The example's EWMA case (A6-1): the square-root-of-time rule at every horizon,
    never capped or blended (§6.2), and VaR and ES from the Normal constants (§6.11)."""
    (case,) = [c for c in json.loads(EXAMPLE.read_text())["cases"] if c["method"] == "ewma"]
    p, expected = case["params"], case["expected"]
    assert (expected["phi"], expected["long_run_variance"]) == (1.0, None)
    assert expected["persistence_capped"] is False
    v1 = case["var_h1"]
    for h, value in expected["variance"].items():
        assert math.isclose(ewma.horizon_variance(v1, int(h)), value, rel_tol=1e-12)
    normal = g.normal_tail_constants(CFG.var_levels)
    assert normal.contract_columns() == pytest.approx(
        {k: p[k] for k in ("z_q95", "z_q99", "z_es95", "z_es99")}, rel=1e-15
    )
    rf = {int(k): v for k, v in case["rf_log_return"].items()}
    # A row carrying the EWMA state: φ = 1, ω = 0, flat to blend_start_h
    for row in g.var_es(normal, v1, 1.0, 0.0, rf, CFG):
        h, a = str(row.horizon), str(row.level)
        assert math.isclose(row.var, expected["var"][h][a], rel_tol=1e-12)
        assert math.isclose(row.es, expected["es"][h][a], rel_tol=1e-12)


def test_cap_and_blend_against_hand_computed_values() -> None:
    """§6.6 worked by hand for a capped fit: φ = 0.998 > 0.995, V̄ = 3e-4, σ²₁ = 5e-4.

    k = 64: m = V̄ + 0.995^63·(σ²₁ − V̄) (capped, so V_{L,d} = V̄), w = 1 − 0.998,
    σ²₆₄ = (1 − w)·m + w·V̄ = V̄ + 0.998·0.995^63·2e-4. k = 63 is the fitted model
    untouched: V_L + 0.998^62·(σ²₁ − V_L) with V_L = ω/(1 − 0.998).
    """
    omega, phi, v1, vbar = 1e-6, 0.998, 5e-4, 3e-4
    s = g.session_variances(v1, phi, omega, 64, vbar, CFG)
    vl = omega / (1 - phi)
    assert math.isclose(s[62], vl + 0.998**62 * (v1 - vl), rel_tol=1e-14)
    assert math.isclose(s[63], 3e-4 + 0.998 * 0.995**63 * 2e-4, rel_tol=1e-14)
    # uncapped (φ = 0.98): V_{L,d} = V_L; σ²₆₄ = 0.998·m + 0.002·V̄
    omega2, phi2 = 6e-6, 0.98
    vl2 = omega2 / (1 - phi2)
    m = vl2 + 0.98**63 * (v1 - vl2)
    s2 = g.session_variances(v1, phi2, omega2, 64, vbar, CFG)
    assert math.isclose(s2[63], 0.998 * m + 0.002 * vbar, rel_tol=1e-14)


def test_the_cap_and_blend_leave_63_sessions_untouched_and_increase_with_h() -> None:
    """Up to 63 sessions every V_t(h) is the fitted closed form whatever V̄ is; above,
    the cumulative variance increases with h even where the cap makes the rate jump."""
    for phi, omega in ((0.98, 6e-6), (0.9972, 7e-7), (1.0, 0.0)):
        a = [g.horizon_variance(2e-4, phi, omega, h, 1e-4, CFG) for h in range(1, 64)]
        b = [g.horizon_variance(2e-4, phi, omega, h, 9e-4, CFG) for h in range(1, 64)]
        assert a == b
        path = g.session_variances(2e-4, phi, omega, 2520, 3e-4, CFG)
        assert np.all(path > 0.0)


def test_closed_form_converges_to_the_long_run_variance() -> None:
    """σ²_{t+k|t} → V_L geometrically, and V_t(h) is the sum of its sessions."""
    phi, omega, v1 = 0.97, 6e-6, 9e-4
    vl = omega / (1 - phi)
    k = np.arange(1, 64)
    s = g.session_variances(v1, phi, omega, 63, 3e-4, CFG)
    np.testing.assert_allclose(s, vl + phi ** (k - 1) * (v1 - vl), rtol=1e-14)
    assert abs(s[-1] - vl) < abs(v1 - vl) * phi**61
    # the recursion σ²_{k+1} = ω + φσ²_k, step by step
    rec = [v1]
    for _ in range(62):
        rec.append(omega + phi * rec[-1])
    np.testing.assert_allclose(s, rec, rtol=1e-13)


def test_a_row_carrying_the_ewma_state() -> None:
    """φ = 1, ω = 0: flat to 63 sessions, then the cap binds and V̄ takes over (§6.6)."""
    v1, vbar = 4e-4, 2e-4
    assert g.horizon_variance(v1, 1.0, 0.0, 63, None, CFG) == 63 * v1
    assert g.persistence_capped(1.0, CFG)
    s = g.session_variances(v1, 1.0, 0.0, 64, vbar, CFG)
    assert math.isclose(s[63], vbar + 0.998 * 0.995**63 * (v1 - vbar), rel_tol=1e-14)
    with pytest.raises(ValueError, match="EWMA"):
        g.horizon_variance(v1, 1.0, 1e-6, 5, None, CFG)


def test_long_horizons_need_the_shrunk_long_run_variance() -> None:
    with pytest.raises(ValueError, match="shrunk"):
        g.horizon_variance(2e-4, 0.98, 6e-6, 64, None, CFG)


def test_gjr_skewt_horizons_against_a_long_simulation() -> None:
    """σ²_{t+k|t} from φ = α + β + γκ against 200,000 seeded paths of 252 sessions.

    The expected squared innovation at step k, E[ε²_{t+k}], is σ²_{t+k|t}; the
    simulated mean of ∑ε² over h sessions estimates V_t(h) with standard error
    sd/√N, and the closed form is held within 4 of them at each checked h. The same
    check fails with arch's ½ in place of κ: the simulation can tell them apart.
    Draws are the two-piece construction (fast); their law is checked against arch's
    quantiles first.
    """
    truth = Truth(0.0, 2e-6, 0.03, 0.10, 0.88, 7.0, -0.3)
    probe = two_piece_draws(truth, 1_000_000, np.random.default_rng(40))
    for a in (0.01, 0.05, 0.5, 0.95):
        q = g.skewt_quantile(a, truth.nu, truth.zeta)
        assert abs(np.mean(probe <= q) - a) <= 4.0 * math.sqrt(a * (1 - a) / probe.size)
    kappa = g.skewt_kappa(truth.nu, truth.zeta, CFG.kappa_tol)
    phi = truth.alpha + truth.beta + truth.gamma * kappa
    assert phi < 1.0  # a stationary truth
    v1, n_paths, horizon = 4e-4, 200_000, 252
    rng = np.random.default_rng(41)
    s2 = np.full(n_paths, v1)
    cum = np.zeros(n_paths)
    checks = {1: None, 5: None, 21: None, 63: None, 126: None, 252: None}
    for k in range(1, horizon + 1):
        e = np.sqrt(s2) * two_piece_draws(truth, n_paths, rng)
        cum += e * e
        if k in checks:
            checks[k] = (float(cum.mean()), float(cum.std(ddof=1)) / math.sqrt(n_paths))
        s2 = truth.omega + (truth.alpha + truth.gamma * (e < 0)) * e * e + truth.beta * s2
    vl = truth.omega / (1 - phi)
    half = truth.alpha + truth.beta + truth.gamma * 0.5
    vl_half = truth.omega / (1 - half)
    for h, (mean, se) in checks.items():
        exact = h * vl + (v1 - vl) * (1 - phi**h) / (1 - phi)
        assert abs(exact - mean) <= 4.0 * se, (h, exact, mean, se)
    wrong = 252 * vl_half + (v1 - vl_half) * (1 - half**252) / (1 - half)
    mean, se = checks[252]
    assert abs(wrong - mean) > 10.0 * se
