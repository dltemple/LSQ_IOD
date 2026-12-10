from dataclasses import replace

import numpy as np

from lsq_iod.tracking.blind_experiment import track_pass
from lsq_iod.tracking.blind_sim import simulate_blind


def test_hidden_cause_and_unpurchased_readings_cannot_change_the_blind_forecast():
    ep = simulate_blind("train", 1, seed=81)[2]
    alternatives = tuple(
        s if i == ep.choice else replace(s, residual=np.full_like(s.residual, 100))
        for i, s in enumerate(ep.outcomes)
    )
    changed = replace(
        ep,
        onset_s=0,
        bias_station=1 - ep.bias_station,
        drift_rate=1e-3,
        mode=3,
        truth=ep.truth + 1e5,
        outcomes=alternatives,
    )
    actual, perturbed = (track_pass(e, "fixed-fast", trace=True) for e in (ep, changed))
    assert actual["error_m"] != perturbed["error_m"]  # Changing truth does affect the evaluator.
    for key in ("burn_p", "loglik", "radius90_m", "choice", "observation_digest"):
        assert actual[key] == perturbed[key]
    for a, b in zip(actual["frames"], perturbed["frames"], strict=True):
        assert a["innovation_sd"] == b["innovation_sd"]
        assert a["probabilities"] == b["probabilities"]
