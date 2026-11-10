from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from lsq_iod.tracking import PersistentBiasTracker
from lsq_iod.tracking.bias_experiment import evaluate, spread_evaluate, training_data
from lsq_iod.tracking.bias_metrics import decision
from lsq_iod.tracking.sim import simulate_bias


def test_streaming_tracker_matches_logged_paid_look_and_nonlinear_forecast():
    ep = simulate_bias("val", 1, seed=12)[3]
    tracker = PersistentBiasTracker()
    for i, sighting in enumerate(ep.history):
        tracker.observe(sighting, surprise=i == ep.surprise)
    a = tracker.choose(ep.offers, ep.forecast_map)
    tracker.observe(ep.outcomes[a])
    pos, cov = tracker.forecast(ep.nominal_state, ep.horizon_s)
    row = spread_evaluate([ep])[0]
    assert row["choice"] == a
    assert_allclose(np.linalg.norm(pos - ep.truth), row["scores"]["nonlinear"]["error_m"])
    np.linalg.cholesky(cov)
    assert_allclose(evaluate([ep], {})[0]["scores"]["bank"]["weights"], tracker.probabilities)


def test_anomalous_gate_prefixes_are_identical_through_alert_and_contain_only_one_paid_look():
    eps = simulate_bias("val", 2, seed=103)
    x, y = training_data(eps)
    assert x.shape[:2] == (len(eps) * 3, len(eps[0].history) + 1)
    for g in range(2):
        k = g * 12
        assert y[k : k + 12].tolist() == [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3
        for j in (6, 9):
            np.testing.assert_array_equal(x[k + 3, : eps[0].surprise + 1], x[k + j, : eps[0].surprise + 1])


def test_frozen_four_cause_gate_scores_the_same_reading_as_the_bank():
    pytest.importorskip("torch")
    from lsq_iod.tracking.learned import load_gate

    reference = Path(__file__).resolve().parents[1] / "docs/tracking/persistent-bias/reference"
    ep = simulate_bias("val", 1, seed=37)[2]
    row = evaluate([ep], {"gru": load_gate(reference / "gru.npz")})[0]
    assert row["choice"] == evaluate([ep], {})[0]["choice"]
    assert np.shape(row["scores"]["gru"]["weights"]) == (4,)
    assert_allclose(sum(row["scores"]["gru"]["weights"]), 1, atol=1e-6)


def test_promotion_uses_validation_candidate_and_rejects_extra_false_alarms():
    rows = []
    for group in range(4):
        for mode in range(4):
            truth = np.eye(4)[mode].tolist()
            bad = [0.0, 0.0, 1.0, 0.0] if mode == 3 else truth
            rows.append(
                {
                    "mode": mode,
                    "orbit": group,
                    "choice": 0,
                    "scores": {
                        k: {"weights": w, "error_m": err}
                        for k, w, err in [
                            ("bank", truth, 100.0),
                            ("gru", bad, 80.0),
                            ("transformer", truth, 90.0),
                        ]
                    },
                }
            )
    gru = decision(rows, "gru")
    assert_allclose(gru["vs_bank"]["gru"]["paired95_pct"], [20, 20])
    assert gru["criteria"] == {
        "rmse_gain_at_least_10pct": True,
        "interval_above_zero": True,
        "no_extra_false_alarms": False,
    }
    assert not gru["passed"]
    assert decision(rows, "transformer")["passed"]  # Exactly 10% lower RMSE qualifies.
