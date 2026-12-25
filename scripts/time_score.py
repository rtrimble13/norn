#!/usr/bin/env python3
"""Time a score run and measure its memory at production size (A8-6, norn#88).

A nightly score run reads the months of origin whose targets can have matured in the
last sessions: up to five, with every security of the version. This builds a synthetic
artifact of ``us_vol_v1@1``'s three series over 5,300 securities (``time_run.py``'s
universe and prices), a state row per security and session with plausible values, one
refit per month, and runs :func:`norn.scoring.score` over it. Nothing is estimated, so
the figures are the score run's alone; the synthetic source's own time is reported
apart, because on the host ``duk``'s takes its place.

    python scripts/time_score.py --out DIR
    python scripts/time_score.py --securities 500 --months 2 --out DIR   # a quick look

Synthetic data only. The figures go to ``docs/performance-budgets.md``.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path
from typing import Any

import norn  # noqa: F401  (first: it fixes NumPy's and Arrow's code paths)

# isort: split
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

import time_run as T  # noqa: E402
from norn import scoring as S  # noqa: E402
from norn.data import Read  # noqa: E402
from norn.model import US_VOL_V1_1  # noqa: E402

AS_OF = date(2024, 1, 31)
FAMILIES = ("sec_vol_garch_t", "sec_vol_gjr_skewt")


class CachedSource(T.SyntheticSource):
    """The synthetic source, its price rows of the sessions read made once, and the time
    it takes counted."""

    def __init__(self, n: int, start: date) -> None:
        super().__init__(n)
        t = time.monotonic()
        self._start = start
        whole = super()._panel("prices", start, AS_OF, None)
        self._prices = whole
        self.made = time.monotonic() - t
        self.spent = 0.0

    def prices(self, start: date, end: date, security_ids: Sequence[int] | None = None) -> Read:
        import pyarrow.compute as pc

        t = time.monotonic()
        if start < self._start:
            raise RuntimeError(f"prices before {self._start} were not made: {start}")
        days = self._prices["trade_date"]
        mask = pc.and_(pc.greater_equal(days, start), pc.less_equal(days, end))
        if security_ids is not None:
            wanted = pa.array([int(s) for s in security_ids], pa.int64())
            mask = pc.and_(mask, pc.is_in(self._prices["security_id"], value_set=wanted))
        out = Read(self._prices.filter(mask), self._lineage("panel_prices", start, end))
        self.spent += time.monotonic() - t
        return out


def artifact(out: Path, n: int, origins: Sequence[date]) -> S.ScoredRun:
    """A run of ``us_vol_v1@1``'s files at ``origins``, as :class:`S.ScoredRun` reads
    them; its manifest holds only what a score run takes from it."""
    # The synthetic calendar starts later than us_vol_v1's first origin.
    config = replace(US_VOL_V1_1.config, forecast_origin_start=origins[0])
    model = replace(US_VOL_V1_1, config=config)
    ids = np.array([s.sid for s in T.universe_spec(n)], dtype=np.int64)
    rng = np.random.default_rng([T.SEED, 1])
    base = 10 ** rng.uniform(-4.5, -3.0, n)
    months = sorted({o.replace(day=1) for o in origins})
    refit = {m: max(d for d in T.SESSIONS if d < m) for m in months}
    out.mkdir(parents=True, exist_ok=True)
    state = []
    for o in origins:
        level = base * np.exp(rng.normal(0.0, 0.2, n))
        cols: dict[str, Any] = {
            "security_id": ids,
            "origin_date": pa.array([o] * n, pa.date32()),
            "input_dq": rng.random(n) < 0.01,
        }
        for s in model.series:
            v = level * np.exp(rng.normal(0.0, 0.1, n))
            fell = rng.random(n) < 0.05 if s.code in FAMILIES else np.zeros(n, dtype=bool)
            cols[f"{s.code}__var_h1"] = v
            cols[f"{s.code}__fallback"] = fell
            cols[f"{s.code}__refit"] = pa.array(
                [refit[o.replace(day=1)]] * n,
                pa.date32(),
                mask=fell if s.code in FAMILIES else np.ones(n, dtype=bool),
            )
            for h in (5, 21):
                cols[f"{s.code}__var_h{h}"] = v * h
        state.append(pa.table(cols))
    pq.write_table(pa.concat_tables(state), out / "state.parquet")
    params = []
    for m in months:
        for code in FAMILIES:
            alpha, beta = rng.uniform(0.03, 0.1, n), rng.uniform(0.85, 0.89, n)
            params.append(
                pa.table(
                    {
                        "security_id": ids,
                        "series_code": [code] * n,
                        "refit_date": pa.array([refit[m]] * n, pa.date32()),
                        "training_end": pa.array([refit[m]] * n, pa.date32()),
                        "horizon_sessions": pa.nulls(n, pa.int32()),
                        "omega": base * (1 - alpha - beta),
                        "alpha": alpha,
                        "beta": beta,
                        "gamma": np.zeros(n),
                        "kappa": np.full(n, 0.5),
                        "nu": rng.uniform(3.0, 12.0, n),
                        "skew_lambda": rng.uniform(-0.2, 0.2, n),
                        "long_run_var_shrunk": base,
                        "z_q95": np.full(n, -1.6),
                        "z_q99": np.full(n, -2.5),
                        "z_es95": np.full(n, 2.2),
                        "z_es99": np.full(n, 3.2),
                    }
                )
            )
    pq.write_table(pa.concat_tables(params), out / "param.parquet")
    span = {"date_from": origins[0].isoformat(), "date_to": origins[-1].isoformat()}
    manifest = {
        "run_id": "00000000-0000-4000-8000-000000000000",
        "model": {
            "name": model.name,
            "version": model.version,
            "model_family": model.model_family,
            "config_hash": model.computed_hash(),
        },
        "origins": {"dates": [o.isoformat() for o in origins]},
        "outputs": [
            {"dataset": "security_state", "path": "state.parquet", **span},
            {"dataset": "security_param", "path": "param.parquet", **span},
        ],
    }
    return S.ScoredRun(out, manifest, model, "backfilled", "0" * 64)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--securities", type=int, default=5_300)
    ap.add_argument("--months", type=int, default=5, help="months of origin scored")
    ap.add_argument("--batch-size", type=int, default=S.READ_BATCH_SIZE)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    last = len(T.SESSIONS) - 1
    while T.SESSIONS[last] > AS_OF:
        last -= 1
    months = sorted({d.replace(day=1) for d in T.SESSIONS[:last]})[-args.months :]
    origins = [d for d in T.SESSIONS if months[0] <= d < AS_OF]
    run = artifact(args.out / "run", args.securities, origins)
    source = CachedSource(args.securities, T.SESSIONS[last - 21 * args.months - 360])
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    read_run = S.read_run
    S.read_run = lambda *a, **k: run  # the artifact's own checks are not what is timed
    t = time.monotonic()
    try:
        result = S.score(
            [run.path], AS_OF, partial(lambda s: s, source), args.out / "scored", "research",
            git_sha="0" * 40, batch_size=args.batch_size,
        )  # fmt: skip
    finally:
        S.read_run = read_run
    wall = time.monotonic() - t
    report = {
        "securities": args.securities,
        "origins": len(origins),
        "months": len(months),
        "wall_s": round(wall, 1),
        "source_s": round(source.spent, 1),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "rss_mib_before_the_run": round(base),
        "outputs": {
            "targets": (result.targets or {}).get("outputs"),
            "models": [m["outputs"] for m in result.models],
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
