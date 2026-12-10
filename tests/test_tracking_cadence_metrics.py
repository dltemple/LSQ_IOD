import numpy as np
import pytest

from lsq_iod.tracking.cadence_metrics import pair, pass_cost, summarize

CAL = {"threshold": 0.8, "radius_scale": 1.0}


def row(orbit, mode, *, alarm=None, error=100.0):
    times = sorted({0.0, 160.0, *(() if alarm is None else (float(alarm),))})
    return {
        "orbit": orbit,
        "mode": mode,
        "onset_s": 10.0,
        "times": times,
        "burn_p": [0.9 if alarm is not None and t >= alarm else 0.01 for t in times],
        "error_m": error,
        "mahalanobis2": 1.0,
        "radius90_m": 5.0,
        "loglik": [-2.0] * len(times),
        "free_digest": f"{orbit}:{mode}",
    }


def test_capped_elapsed_time_counts_every_burn_and_only_the_first_alarm():
    burns = [row(i, 2, alarm=t) for i, t in enumerate([10, None, 22, 70, 130, 155])]
    nonburns = [row(0, 0, alarm=20), row(0, 3)]
    assert [pass_cost(r, 0.8) for r in burns + nonburns] == [120, 120, 12, 60, 120, 120, 120, 0]
    s = summarize(burns + nonburns, CAL)
    assert s["burn_n"] == 6 and s["capped_mean_s"] == 92
    assert (s["early_burn_alarms"], s["missed_burns"]) == (1, 1)
    assert (s["detected_by_30s"], s["detected_by_60s"], s["detected_within_120s"]) == (1, 2, 3)
    assert s["detected_after_120s"] == 1 and s["median_detection_delay_s"] == 90
    assert (s["false_alarms"], s["nonburn_n"]) == (1, 2)


def test_policies_can_buy_different_readings_and_match_the_inclusive_switch_rule():
    a = [row(i, m, alarm=20 if (m == 2 or (i, m) == (0, 1)) else None) for i in range(2) for m in range(4)]
    b = [
        row(i, m, alarm=17 if (m == 2 or (i, m) == (1, 3)) else None, error=105)
        for i in range(2)
        for m in range(4)
    ]
    v = pair(a, list(reversed(b)), CAL, CAL)
    assert v["saving_s"] == 3 and v["paired95_s"] == [3, 3]
    assert (v["false_alarms_gained"], v["false_alarms_lost"]) == (1, 1)
    assert v["passed"] and v["rmse_ratio"] == 1.05
    less_gain = [dict(r, times=[0, 18, 160]) if r["mode"] == 2 else r for r in b]
    small = pair(a, less_gain, CAL, CAL)
    assert small["saving_s"] == 2 and small["beats_simple"] and not small["passed"]
    too_many = [dict(r, burn_p=[1] * len(r["times"])) if r["mode"] == 0 else r for r in b]
    assert not pair(a, too_many, CAL, CAL)["beats_simple"]
    high_error = [dict(r, error_m=106) for r in b]
    assert not pair(a, high_error, CAL, CAL)["criteria"]["rmse_within_5pct"]


def test_interval_resamples_parent_orbits_and_rejects_mismatched_free_evidence():
    a = [row(i, m, alarm=40 if m == 2 else None) for i in range(2) for m in range(4)]
    b = [row(i, m, alarm=(20 if i == 0 else 50) if m == 2 else None) for i in range(2) for m in range(4)]
    v = pair(a, b, CAL, CAL)
    np.testing.assert_allclose(v["paired95_s"], [-10, 20])
    assert v["saving_s"] == 5 and not v["passed"]
    for broken in (b[:-1], b + [b[0]]):
        with pytest.raises(ValueError, match="four-world"):
            pair(a, broken, CAL, CAL)
    with pytest.raises(ValueError, match="free readings"):
        pair(a, [dict(b[0], free_digest="changed"), *b[1:]], CAL, CAL)
    with pytest.raises(ValueError, match="onset"):
        pair(a, [dict(b[0], onset_s=11), *b[1:]], CAL, CAL)


def test_threshold_only_saving_disappears_at_common_operating_point():
    rows = [
        dict(row(0, 2, alarm=40), times=[0, 40, 80], burn_p=[0.0, 0.85, 0.99]) if m == 2 else row(0, m)
        for m in range(4)
    ]
    strict = dict(CAL, threshold=0.95)
    assert pair(rows, rows, strict, CAL)["saving_s"] == 40
    assert pair(rows, rows, strict, strict)["saving_s"] == 0
