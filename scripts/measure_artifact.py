#!/usr/bin/env python3
"""Measure an artifact's bytes per security-date (A6-2, norn#25).

The synthetic universe of ``scripts/time_run.py`` (GARCH(1,1)-t returns from 2012, so
every refit fits the full 2,520-session window), at a sample's size, walked over
the backfill chunk's origins (2023) with every Phase A volatility model, and the
realized estimators beside them; the engine's tables assembled into the artifact's
datasets (``norn.artifacts.assemble``) and written by the production writer, in the
encoding of fafnir ADR 0038 §4. Bytes per security-date is a dataset's file bytes over
the security-dates of the run (the rows of ``security_state``; for the realized set,
its own rows): a property of a row, so a sample measures it.

The series codes are the library's (``norn.library``, A6-6): ``us_vol_v1@1``'s four
volatility series and :func:`norn.library.realized_code` for the realized estimates.
The figures of 2026-12-10 were measured with placeholders for some of them; a code
changes a file's bytes only by its length in the footer.

    python scripts/measure_artifact.py --out DIR                  # 300 securities
    python scripts/measure_artifact.py --securities 50 --out DIR  # a quick look

Synthetic data only. The figures go to ``docs/performance-budgets.md``.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import norn  # noqa: F401  (first: it fixes NumPy's and Arrow's code paths)

# isort: split
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))

from norn import library as L  # noqa: E402
from norn import realized as R  # noqa: E402
from norn import walkforward as W  # noqa: E402
from norn.artifacts import assemble as A  # noqa: E402
from norn.artifacts import writer as WR  # noqa: E402
from norn.artifacts.manifest import Counts, ModelRef, RunInfo, code_block  # noqa: E402
from time_run import CHUNK, SyntheticSource  # noqa: E402

RUN_ID = "00000000-0000-5000-8000-000000000a62"
REALIZED_RUN_ID = "00000000-0000-5000-8000-000000000a63"
MODEL = ModelRef(
    "us_vol_v1",
    "1",
    "volatility",
    "51edf18948be4ad0aa821539b6920dca95e7f78781581a9697425138a5924c77",
)
METHODS = [
    A.SeriesMethod("sec_vol_ewma", W.Model.EWMA),
    A.SeriesMethod("sec_vol_garch_t", W.Model.GARCH_T),
    A.SeriesMethod("sec_vol_gjr_skewt", W.Model.GJR_SKEWT),
    A.SeriesMethod("sec_vol_har_rv", W.Model.HAR),
]
NO_DQ = pa.table({"origin": pa.array([], pa.date32()), "security_id": pa.array([], pa.int64())})


def _counts(tables: dict[str, pa.Table], origins: Sequence[Any]) -> Counts:
    rows = WR.derive_counts(tables, origins)
    universe = rows["universe"]
    return Counts(
        universe=universe,
        fallback=rows["fallback"],
        pending=rows["pending"],
        nonconverged=rows["nonconverged"],
        input_dq_rows=rows["input_dq_rows"],
        fits=rows["fits"],
    )


def _run(run_id: str, model: ModelRef | None, origins: tuple[Any, ...], lineage: Any) -> RunInfo:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    return RunInfo(
        run_id=run_id,
        run_type="backfill",
        model=model,
        origins=origins,
        code=code_block("0" * 40),
        diagnostics={},
        started_at=now,
        finished_at=now,
        host="measure",
        inputs=list(lineage),
        flag_bits=A.FLAG_BITS,
    )


def _sizes(art: WR.Artifact) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for o in art.manifest["outputs"]:
        d = out.setdefault(o["dataset"], {"bytes": 0, "rows": 0, "files": 0})
        d["bytes"] += (art.path / o["path"]).stat().st_size
        d["rows"] += o["row_count"]
        d["files"] += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--securities", type=int, default=300)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True)
    source = SyntheticSource(args.securities)
    start, end = CHUNK
    ids = [s.sid for s in source._traded(start, end, None)]
    t0 = time.perf_counter()
    walked = W.run(source, start, end)
    est = R.realized(source, start, end)
    t1 = time.perf_counter()
    model_tables = {
        "security_state": A.security_state(walked, METHODS, NO_DQ, RUN_ID),
        "security_monthend": A.security_monthend(walked, METHODS, NO_DQ, RUN_ID),
        "security_param": A.security_param(walked, METHODS, RUN_ID),
    }
    model_tables = {k: v for k, v in model_tables.items() if v is not None}
    codes = {name: L.realized_code(name) for name in R.estimates()}
    realized = A.security_realized(est, codes, REALIZED_RUN_ID)
    t2 = time.perf_counter()
    origins = walked.origins.daily
    art = WR.write_artifact(
        args.out,
        _run(RUN_ID, MODEL, origins, walked.lineage),
        model_tables,
        _counts(model_tables, origins),
    )
    real = WR.write_artifact(
        args.out,
        _run(REALIZED_RUN_ID, None, origins, est.lineage),
        {"security_realized": realized},
        _counts({"security_realized": realized}, origins),
    )
    t3 = time.perf_counter()
    security_dates = model_tables["security_state"].num_rows
    report: dict[str, Any] = {
        "machine": {"python": platform.python_version(), "pyarrow": pa.__version__},
        "securities": len(ids),
        "origins": len(origins),
        "security_dates": security_dates,
        "realized_security_dates": realized.num_rows,
        "seconds": {
            "compute": round(t1 - t0, 1),
            "assemble": round(t2 - t1, 2),
            "write": round(t3 - t2, 2),
        },
        "datasets": {},
    }
    for name, d in sorted({**_sizes(art), **_sizes(real)}.items()):
        per = realized.num_rows if name == "security_realized" else security_dates
        report["datasets"][name] = {
            **d,
            "bytes_per_row": round(d["bytes"] / d["rows"], 2),
            "bytes_per_security_date": round(d["bytes"] / per, 2),
        }
    model_bytes = sum(d["bytes"] for k, d in report["datasets"].items() if k != "security_realized")
    report["model_bytes_per_security_date"] = round(model_bytes / security_dates, 2)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
