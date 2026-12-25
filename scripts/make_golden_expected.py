#!/usr/bin/env python3
"""Write the golden fixture's expected outputs with ``norn compute`` (test strategy,
test 9; A6-3, norn#26).

The fixture's model version is ``golden_vol@1``: ``us_vol_v1@1``'s configuration and
series with the fixture's first origin, 2024-01-02, so the fixture's run is a model's
first run and starts cold, as any model's first run does. Its model file is written
beside the outputs, and the outputs are made from it, by the command fafnir's nightly
runs:

- ``golden_vol-1.json``: the fixture's model file (``norn model new``'s format);
- ``realized/``: the realized set over the fixture's origins, 2024-01-02 to 2025-01-31;
- ``golden_vol.1/``: ``golden_vol@1``'s run over the same origins;
- ``golden_cma-1.json`` and ``golden_cma.1/``: the fixture's CMA model version,
  ``golden_cma@1`` (``us_cma_v1@1``'s configuration on the fixture's history, first
  origin and proxies, ``tests/golden.py``), and its run over the month-ends of the same
  origins (it keeps no state);
- ``golden_ret-1.json`` and ``golden_ret.1/``: the fixture's return model version,
  ``golden_ret@1`` (``us_ret_v1@1``'s configuration on the same history and first origin,
  reading the two versions above), and its run over the same month-ends, on the two runs
  above (it keeps no state either);
- ``SHA256SUMS``: every file's sha256.

Every run is a ``backfill`` run, and needs a clean checkout: the manifests name the
commit that made them. fafnir copies the directory byte for byte (its loader's checks
and its ``duk forecast`` tests); norn's CI recomputes the runs and holds them to these
files: identical flags, counts, codes and identifiers, floats within 1e-9 relative, the
run id, code block, times and host aside (``tests/test_golden_expected.py``).

    python scripts/make_golden_expected.py        # writes tests/fixtures/golden/expected/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

from golden import (  # noqa: E402
    EXPECTED_DIR,
    READS_DIR,
    golden_cma_model,
    golden_model,
    golden_ret_model,
)
from golden import FIRST_ORIGIN as FIRST  # noqa: E402
from golden import LAST_ORIGIN as LAST  # noqa: E402
from norn.library import model_file_text  # noqa: E402

MODEL_FILE = "golden_vol-1.json"
CMA_MODEL_FILE = "golden_cma-1.json"
RET_MODEL_FILE = "golden_ret-1.json"
#: The runs the return run reads, by their directory here.
INPUT_RUNS = ("golden_vol.1", "golden_cma.1")
WORKERS = 4
#: The securities per batch: a manifest lists each batch's reads, so the test that holds
#: a fresh run to these files uses the same.
BATCH_SIZE = 12


def _compute(args: list[str], out: Path) -> dict[str, object]:
    cmd = [sys.executable, "-m", "norn.cli", "--format", "json", "compute", *args]
    cmd += ["--from", FIRST.isoformat(), "--to", LAST.isoformat(), "--fixture", str(READS_DIR)]
    cmd += ["--out", str(out), "--run-type", "backfill", "--workers", str(WORKERS)]
    cmd += ["--batch-size", str(BATCH_SIZE)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    result = json.loads(done.stdout)
    if done.returncode != 0:
        raise SystemExit(f"norn compute failed ({done.returncode}): {result['error']}")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=EXPECTED_DIR)
    args = ap.parse_args(argv)
    out: Path = args.out
    # Everything is made in a scratch directory and moved into place at the end: the
    # runs refuse a checkout with changes, and removing the old outputs first is one.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        made = work / "expected"
        made.mkdir()
        model_file = made / MODEL_FILE
        model_file.write_text(model_file_text(golden_model()), encoding="utf-8")
        cma_file = made / CMA_MODEL_FILE
        cma_file.write_text(model_file_text(golden_cma_model()), encoding="utf-8")
        runs = {
            "realized": _compute(["--realized"], work / "realized"),
            "golden_vol.1": _compute(
                ["--model-file", str(model_file), "--state-dir", str(work / "state")],
                work / "model",
            ),
            "golden_cma.1": _compute(["--model-file", str(cma_file)], work / "cma"),
        }
        ret_file = made / RET_MODEL_FILE
        ret_file.write_text(model_file_text(golden_ret_model()), encoding="utf-8")
        reads = [a for n in INPUT_RUNS for a in ("--artifact", str(runs[n]["artifact"]))]
        reads += [a for f in (model_file, cma_file) for a in ("--input-model-file", str(f))]
        runs["golden_ret.1"] = _compute(["--model-file", str(ret_file), *reads], work / "ret")
        for name, result in runs.items():
            shutil.move(str(result["artifact"]), made / name)
        if out.exists():
            shutil.rmtree(out)
        shutil.move(str(made), out)
    sums = sorted(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}"
        for p in out.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS"
    )
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    for name, result in runs.items():
        print(f"{name}: run {result['run_id']}, {result['files']} files, {result['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
