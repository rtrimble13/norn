#!/usr/bin/env python3
"""Refit every GARCH fit of the golden fixture's run with its returns perturbed at the
rounding level, and report what moved (A4-18, norn#69; methodology §6.3, §6.7).

A fit is a function of its window's returns. Returns that differ by a few units in the
last place are the same data, so a fit that changes its outcome (accepted, or refused
with another reason) or moves a forecast materially under such a change is decided by
the optimizer's arithmetic, not by the data. This script measures that:

1. it runs ``golden_vol@1`` (``us_vol_v1@1``'s configuration, ``tests/golden.py``) over
   the fixture's origins with ``garch.fit`` wrapped, keeping each fit's inputs (or reads
   them from ``--fits``, a file an earlier run saved with ``--save-fits``);
2. it fits each window twice, as captured and with every return multiplied by
   1 + 2⁻⁵⁰·u, u uniform on (−1, 1) from a generator seeded by ``--seed`` and the fit's
   index (about four units in the last place);
3. it reports, per family: outcomes, outcome changes, and the relative moves of ν, φ,
   the log-likelihood and the forecasts: the volatilities √σ²_{t+1|t} and √V_t(21), and
   the one-session 1% VaR and ES (zero risk-free return).

It passes (exit 0) when no outcome changes and no forecast moves by more than
``FORECAST_RTOL``; otherwise it exits 1. ν, φ and the log-likelihood are reported, not
held: ν is barely identified where the likelihood is flat in it, and the forecasts are
what is served. Nothing is written but ``--json`` and ``--save-fits``, if given.

    python scripts/fit_stability.py [--seed 0] [--workers 4] [--json out.json]

It takes about two minutes on four workers. It is not part of ``make check``: the
pinned values it was run at are in methodology §6.7.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import norn  # noqa: F401  (first: it fixes NumPy's and Arrow's code paths)

# isort: split
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from golden import FIRST_ORIGIN, LAST_ORIGIN, READS_DIR, golden_model  # noqa: E402
from norn import run as RUN  # noqa: E402
from norn.volatility import garch  # noqa: E402

#: The relative perturbation: about four units in the last place of a float64.
PERTURBATION = 2.0**-50
#: The most a forecast may move under it (methodology §6.7, A4-18).
FORECAST_RTOL = 1e-3
#: The forecasts held to it, and the quantities reported beside them.
FORECASTS = ("sigma1", "sigma21", "var99", "es99")
REPORTED = ("nu", "phi", "loglik", *FORECASTS)
SECURITIES_PER_BATCH = 12

_FITS: dict[str, Any] = {}
_CONFIG = golden_model().config.garch


def capture() -> dict[str, Any]:
    """Every GARCH fit's family, returns and sessions on the golden fixture's run."""
    seen: list[tuple[str, np.ndarray, np.ndarray]] = []
    real = garch.fit
    window = _CONFIG.fit_window_max

    def spy(family: garch.Family, returns: Any, sessions: Any, config: Any) -> Any:
        seen.append((family.value, np.array(returns[-window:]), np.array(sessions[-window:])))
        return real(family, returns, sessions, config)

    os.environ.setdefault("NORN_GIT_SHA", "0" * 40)
    garch.fit = spy  # type: ignore[assignment]
    try:
        with tempfile.TemporaryDirectory() as work:
            RUN.compute(
                golden_model(),
                FIRST_ORIGIN,
                LAST_ORIGIN,
                RUN.SourceSpec(fixture=READS_DIR),
                Path(work) / "out",
                "backfill",
                state_dir=Path(work) / "state",
                workers=0,
                batch_size=SECURITIES_PER_BATCH,
            )
    finally:
        garch.fit = real  # type: ignore[assignment]
    width = max(len(x) for _, x, _ in seen)
    x = np.full((len(seen), width), np.nan)
    s = np.zeros((len(seen), width), dtype="datetime64[D]")
    n = np.zeros(len(seen), dtype=np.int64)
    for k, (_, xk, sk) in enumerate(seen):
        x[k, width - len(xk) :] = xk
        s[k, width - len(sk) :] = sk
        n[k] = len(xk)
    return {"family": np.array([f for f, _, _ in seen]), "x": x, "s": s, "n": n}


def _summary(result: garch.FitResult) -> dict[str, Any]:
    if isinstance(result, garch.AcceptedFit):
        p = result.params
        v1 = result.state
        q, e = result.tails.quantile(0.01), result.tails.shortfall(0.01)
        return {
            "accepted": True,
            "nu": p.nu,
            "phi": p.persistence,
            "loglik": result.loglik,
            "sigma1": math.sqrt(v1),
            "sigma21": math.sqrt(garch.fitted_horizon_variance(v1, p.persistence, p.omega, 21)),
            "var99": -q * math.sqrt(v1),
            "es99": e * math.sqrt(v1),
        }
    return {"accepted": False, "reason": str(result.reason), "detail": result.detail}


def _one(k: int) -> tuple[int, str, dict[str, Any], dict[str, Any]]:
    n = int(_FITS["n"][k])
    family = garch.Family(str(_FITS["family"][k]))
    x = _FITS["x"][k, -n:]
    s = _FITS["s"][k, -n:]
    rng = np.random.default_rng([_FITS["seed"], k])
    xp = x * (1.0 + PERTURBATION * rng.uniform(-1.0, 1.0, size=n))
    plain = _summary(garch.fit(family, x, s, _CONFIG))
    moved = _summary(garch.fit(family, xp, s, _CONFIG))
    return k, family.value, plain, moved


def _init(fits: dict[str, Any]) -> None:
    _FITS.update(fits)


def _outcome(r: dict[str, Any]) -> str:
    return "accepted" if r["accepted"] else str(r["reason"])


def report(results: list[tuple[int, str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {"perturbation": PERTURBATION, "forecast_rtol": FORECAST_RTOL}
    families: dict[str, Any] = {}
    passed = True
    for family in sorted({f for _, f, _, _ in results}):
        rows = [(k, a, b) for k, f, a, b in results if f == family]
        changed = [
            {"fit": k, "plain": _outcome(a), "perturbed": _outcome(b)}
            for k, a, b in rows
            if _outcome(a) != _outcome(b)
        ]
        both = [(a, b) for _, a, b in rows if a["accepted"] and b["accepted"]]
        moves: dict[str, Any] = {}
        for key in REPORTED:
            rel = np.array([abs(b[key] - a[key]) / abs(a[key]) for a, b in both])
            moves[key] = {
                "median": float(np.median(rel)) if rel.size else None,
                "p99": float(np.quantile(rel, 0.99)) if rel.size else None,
                "max": float(rel.max()) if rel.size else None,
            }
        worst = max((moves[key]["max"] or 0.0) for key in FORECASTS)
        ok = not changed and worst <= FORECAST_RTOL
        passed = passed and ok
        families[family] = {
            "fits": len(rows),
            "outcomes": dict(sorted(Counter(_outcome(a) for _, a, _ in rows).items())),
            "outcome_changes": changed,
            "relative_moves": moves,
            "worst_forecast_move": worst,
            "passed": ok,
        }
    out["families"] = families
    out["passed"] = passed
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fits", type=Path, help="captured fits (.npz) to read")
    parser.add_argument("--save-fits", type=Path, help="write the captured fits (.npz)")
    parser.add_argument("--json", type=Path, help="write the report here too")
    args = parser.parse_args()

    if args.fits:
        with np.load(args.fits) as f:  # eagerly: the workers are forked or forkserved
            fits = {key: f[key] for key in f.files}
    else:
        fits = capture()
    if args.save_fits:
        np.savez_compressed(args.save_fits, **fits)
    fits["seed"] = args.seed

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(fits,)) as pool:
        results = list(pool.map(_one, range(len(fits["n"])), chunksize=8))
    result = report(results)
    result["seed"] = args.seed
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
