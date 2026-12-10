from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from lsq_iod.tracking.benchmark import calibrate, evaluate, per_case, report
from lsq_iod.tracking.sim import OFFER_NAMES, simulate


def test_hidden_truth_and_unused_readings_cannot_change_the_policy_or_selected_forecast():
    cases = simulate("test", 1, seed=73)
    first = evaluate(cases, {})
    fault = cases[1]
    # Fault/burn twins have identical allowed inputs when deciding where to look.
    assert first[1]["choices"] == first[2]["choices"]
    assert_allclose(first[1]["path"]["bank"], first[2]["path"]["bank"], rtol=0, atol=0)
    chosen = first[1]["choices"]["bank"]
    altered_outcomes = tuple(
        o if i == chosen else replace(o, residual=-5 * o.residual) for i, o in enumerate(fault.outcomes)
    )
    replay = evaluate([replace(fault, outcomes=altered_outcomes, mode=0)], {})[0]
    assert replay["choices"] == first[1]["choices"]
    assert per_case(replay, "bank", "adaptive") == per_case(first[1], "bank", "adaptive")
    altered_truth = evaluate([replace(fault, truth=fault.truth + 1e7)], {})[0]
    assert altered_truth["choices"] == first[1]["choices"]
    assert (
        per_case(altered_truth, "bank", "adaptive")["weights"]
        == per_case(first[1], "bank", "adaptive")["weights"]
    )
    assert (
        per_case(altered_truth, "bank", "adaptive")["error_m"]
        != per_case(first[1], "bank", "adaptive")["error_m"]
    )


def test_balanced_twins_cannot_be_classified_before_the_extra_look():
    methods = ("robust", "bank")
    cal = calibrate(evaluate(simulate("val", 4, seed=23), {}), methods)
    rows = evaluate(simulate("test", 4, seed=22), {})
    result = report(rows, dict.fromkeys(methods, OFFER_NAMES[1]), cal)
    policies = result["methods"]["bank"]["policies"]
    assert policies["no-look"]["fault_vs_burn_auc"] == 0.5
    assert sum(policies["adaptive"]["choices"].values()) == len(rows)
    paired_errors = [per_case(row, "bank", "adaptive")["error_m"] for row in rows]
    assert_allclose(policies["adaptive"]["position_rmse_m"], np.sqrt(np.mean(np.square(paired_errors))))


def test_online_api_matches_a_single_selected_replay():
    from lsq_iod.tracking import OrbitTracker

    ep = simulate("test", 1, seed=17)[1]
    tracker = OrbitTracker()
    for i, sighting in enumerate(ep.history):
        tracker.observe(sighting, surprise=(i == ep.surprise))
    i = tracker.choose(ep.offers, ep.forecast_map)
    tracker.observe(ep.outcomes[i])
    position, covariance = tracker.forecast(ep.forecast_map)
    replay = evaluate([ep], {})[0]
    assert i == replay["choices"]["bank"]
    result = per_case(replay, "bank", "adaptive")
    assert_allclose(np.linalg.norm(position - ep.truth), result["error_m"])
    assert_allclose(tracker.probabilities, result["weights"])
    np.linalg.cholesky(covariance)
