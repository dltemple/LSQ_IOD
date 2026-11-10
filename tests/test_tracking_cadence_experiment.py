from pathlib import Path

import numpy as np
import pytest

from lsq_iod.tracking import BlindTracker, CadenceScheduler
from lsq_iod.tracking.cadence import EARLY_ACTIONS, FIXED, stations
from lsq_iod.tracking.cadence_experiment import measure
from lsq_iod.tracking.cadence_sim import EARLY_TIME_S, simulate_cadence


def test_all_six_cached_schedules_match_buying_one_physical_reading():
    ep = simulate_cadence("train", 1, 5213)[2]
    tape = measure([ep])
    prefix = tuple(s for s in ep.base.history if s.look.time_s < EARLY_TIME_S)
    order = stations(prefix)
    for i, arm in enumerate(FIXED):
        paid = (ep.early if i < 3 else ep.base.outcomes)[order[i % 3]]
        tracker = BlindTracker(ep.base.nominal_state)
        probabilities = []
        for s in sorted((*ep.base.history, paid), key=lambda s: s.look.time_s):
            tracker.observe(s)
            probabilities.append(tracker.probabilities[2])
        row = tape.arms[arm][0]
        np.testing.assert_array_equal(row["burn_p"], probabilities)
        forecast, _ = tracker.forecast(ep.base.horizon_s)
        assert row["error_m"] == np.linalg.norm(forecast - ep.base.truth)


def test_loaded_scheduler_buys_the_same_look_as_its_scored_action():
    pytest.importorskip("torch")
    from lsq_iod.tracking.cadence_policy import load_policies

    example = simulate_cadence("val", 1, 9021, no_routine_radar=True)[-1]
    root = Path(__file__).resolve().parents[1] / "docs/tracking/cadence/reference"
    tape = measure([example])
    rows, _ = tape.policies(load_policies(root))
    ep = example.base
    early, late = tuple(x.look for x in example.early), tuple(x.look for x in ep.outcomes)
    prefix = tuple(s for s in ep.history if s.look.time_s < EARLY_TIME_S)
    for policy in ("ordinary", *EARLY_ACTIONS, "trigger-other", "trigger-range", "gru", "transformer"):
        chosen = CadenceScheduler(root, policy).choose(ep.nominal_state, prefix, early, late, ep.choice)
        row = rows[policy][0]
        assert (chosen.station, chosen.time_s) == (row["paid_station"], row["paid_s"])
