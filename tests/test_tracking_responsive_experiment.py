import numpy as np

from lsq_iod.tracking import BlindTracker, RadarRequest
from lsq_iod.tracking.responsive import simulate_responsive
from lsq_iod.tracking.responsive_experiment import evaluate


def test_scored_range_request_matches_online_purchase_and_keeps_every_routine_reading(tmp_path):
    ep = simulate_responsive("train", 1, 432)[2]
    rows = evaluate([ep], tmp_path, 432, clock={"-1": 1})
    request = RadarRequest(ep.base.nominal_state, odds_ratio=3)
    slot = None
    for i, sight in enumerate(ep.base.history):
        time = request.observe(sight)
        if time is not None:
            slot = i
            assert time == ep.slots[i].look.time_s
    assert slot is not None
    for name, paid in (("odds-3", ep.slots[slot]), ("clock-matched", ep.base.outcomes[2])):
        row = rows[name][0]
        tracker = BlindTracker(ep.base.nominal_state)
        path = []
        for sight in sorted((*ep.base.history, paid), key=lambda s: s.look.time_s):
            tracker.observe(sight)
            path.append(tracker.probabilities[2])
        np.testing.assert_array_equal(row["burn_p"], path)
        mean, _ = tracker.forecast(ep.base.horizon_s)
        assert row["error_m"] == np.linalg.norm(mean - ep.base.truth)
