"""The run state on disk (ADR 0006 decision 12 and its A6-3 amendment; A6-3, norn#26).

What can silently go wrong: a state that reads back as a different state (a float
rounded, a NaN lost, an enum or a key of the wrong type), so the next run starts from
something the last did not leave; a state another model version or configuration left,
or one for another session, taken as this run's; a state rewritten in place.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import pytest

from golden import READS_DIR, golden_model
from norn import state as S
from norn import walkforward as W
from norn.data import FixtureSource
from norn.errors import ExitCode, InputError, NornError, OutputInvariantError

RUN_A = "11111111-1111-5111-8111-111111111111"
RUN_B = "22222222-2222-5222-8222-222222222222"
#: Plain stock, the planted failure, a short history, the NAV fund: every regime.
IDS = (1001, 1009, 1010, 1044)


@pytest.fixture(scope="module")
def walked() -> W.WalkForwardState:
    model = golden_model()
    return W.run(
        FixtureSource(READS_DIR), date(2024, 1, 2), date(2024, 2, 29), model.config, None, IDS
    ).state


def test_a_state_reads_back_bit_for_bit(walked: W.WalkForwardState) -> None:
    model = golden_model()
    data = S.encode(walked, model, RUN_A)
    back = S.decode(data, model, walked.as_of, "test")
    assert back.state == walked
    assert back.run_id == RUN_A
    assert S.encode(back.state, model, RUN_A) == data  # the same state is the same file
    regimes = {g.regime for s in walked.series.values() for g in s.garch.values()}
    assert {W.Regime.FITTED, W.Regime.EWMA} <= regimes, "the test exercises fallback states"


@dataclass(frozen=True)
class _Floats:
    values: tuple[float, ...]
    maybe: float | None


def test_floats_and_non_finite_values_survive_exactly() -> None:
    """The codec itself: shortest round-trip floats, non-finite values as strings."""
    odd = (math.nan, math.inf, -math.inf, 5e-324, 0.1 + 0.2, -0.0, 1e308)
    plain = S._plain(_Floats(odd, None))
    text = json.dumps(plain, allow_nan=False)  # what the file holds: valid JSON
    got = S._read(_Floats, json.loads(text), "test")
    assert math.isnan(got.values[0]) and got.values[1:3] == (math.inf, -math.inf)
    assert [x.hex() for x in got.values[3:]] == [x.hex() for x in odd[3:]]  # -0.0 kept
    assert got.maybe is None
    with pytest.raises(InputError, match="is not a number"):
        S._read(_Floats, {"values": ["1.5"], "maybe": None}, "test")


def test_the_file_is_deterministic_and_says_what_wrote_it(
    walked: W.WalkForwardState,
) -> None:
    model = golden_model()
    data = S.encode(walked, model, RUN_A)
    assert data[4:8] == b"\0\0\0\0", "no timestamp in the gzip header"
    body = json.loads(gzip.decompress(data))
    assert body["model"] == {
        "name": "golden_vol",
        "version": "1",
        "config_hash": model.computed_hash(),
    }
    assert body["session"] == walked.as_of.isoformat() and body["run_id"] == RUN_A


@pytest.mark.parametrize("change", ["version", "config", "session", "garbage", "key"])
def test_a_state_that_is_not_this_runs_is_refused(walked: W.WalkForwardState, change: str) -> None:
    model = golden_model()
    data = S.encode(walked, model, RUN_A)
    session = walked.as_of
    if change == "version":
        model = replace(model, version="2")
    elif change == "config":
        model = replace(model, config=replace(model.config, fallback_max_age_months=7))
    elif change == "session":
        session = date(2024, 2, 28)
    elif change == "garbage":
        data = data[:-9]
    else:
        body = json.loads(gzip.decompress(data))
        sid = next(iter(body["series"]))
        body["series"][sid]["ewma"]["extra"] = 1
        data = gzip.compress(json.dumps(body).encode(), mtime=0)
    with pytest.raises(InputError) as caught:
        S.decode(data, model, session, "test")
    assert caught.value.exit_code == ExitCode.INPUT


def test_a_missing_state_refuses_with_exit_3(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="no run state for golden_vol@1 as of 2024-02-29"):
        S.load_state(tmp_path, golden_model(), date(2024, 2, 29))


def test_staging_checks_publishes_and_never_rewrites(
    tmp_path: Path, walked: W.WalkForwardState
) -> None:
    model = golden_model()
    staged = S.stage_state(tmp_path, model, walked, RUN_A)
    final = tmp_path / "golden_vol.1" / walked.as_of.isoformat()
    assert not final.exists() and staged.staging.name.startswith(".")
    S.publish_state(staged)
    loaded = S.load_state(tmp_path, model, walked.as_of)
    assert loaded.state == walked and loaded.sha256 == staged.sha256
    assert loaded.input_block() == {
        "read": "norn_state",
        "session": walked.as_of.isoformat(),
        "sha256": staged.sha256,
        "run_id": RUN_A,
    }
    again = S.stage_state(tmp_path, model, walked, RUN_A)  # the same run, made again
    assert again.exists and S.publish_state(again) == final
    with pytest.raises(OutputInvariantError, match="never rewritten") as caught:
        S.stage_state(tmp_path, model, walked, RUN_B)  # another state for the session
    assert caught.value.exit_code == ExitCode.OUTPUT_INVALID
    assert S.load_state(tmp_path, model, walked.as_of).run_id == RUN_A


def test_a_discarded_staging_leaves_nothing(tmp_path: Path, walked: W.WalkForwardState) -> None:
    model = golden_model()
    staged = S.stage_state(tmp_path, model, walked, RUN_A)
    S.discard_state(staged)
    assert list((tmp_path / "golden_vol.1").iterdir()) == []
    with pytest.raises(NornError):
        S.load_state(tmp_path, model, walked.as_of)


def test_an_encoding_staged_under_another_run_id_is_refused(
    tmp_path: Path, walked: W.WalkForwardState
) -> None:
    # stage_encoded takes the bytes and the run id apart (A6-4): bytes that name another
    # run would publish a state whose run_id is not the run that left it.
    model = golden_model()
    data = S.encode(walked, model, RUN_B)
    with pytest.raises(OutputInvariantError, match="does not read back") as caught:
        S.stage_encoded(tmp_path, model, walked.as_of, data, RUN_A)
    assert caught.value.exit_code == ExitCode.OUTPUT_INVALID
    assert not (tmp_path / "golden_vol.1" / walked.as_of.isoformat()).exists()
    staged = S.stage_encoded(tmp_path, model, walked.as_of, S.encode(walked, model, RUN_A), RUN_A)
    assert staged.sha256 == S.stage_state(tmp_path, model, walked, RUN_A).sha256
