import numpy as np
import pytest

from lsq_iod.tracking.bias_metrics import Q90
from lsq_iod.tracking.blind_metrics import calibrate, compare, summarize


def row(orbit, mode, *, burn_p=(0, 0, 0, 0, 0), error=100.0):
    return {
        "orbit": orbit,
        "mode": mode,
        "onset_s": 15.0,
        "times": [0.0, 10.0, 20.0, 30.0, 40.0],
        "choice": 1,
        "burn_p": burn_p,
        "error_m": error,
        "mahalanobis2": Q90,
        "radius90_m": 50.0,
        "loglik": [-1.0] * 5,
    }


def test_calibration_enforces_the_budget_per_pass_even_with_ties_and_saturated_scores():
    rows = [
        dict(row(i, 0, burn_p=[p] * 5), mahalanobis2=Q90 * (4 if i < 90 else 9))
        for i, p in enumerate([1.0, 0.8, 0.8] + [0.0] * 97)
    ]
    calibration = calibrate(rows)
    result = summarize(rows, calibration)
    assert result["false_alarms"] == 1
    assert result["nonburn_n"] == 100
    assert result["raw_hits"] == 0
    assert result["calibrated_hits"] == 90
    assert result["calibrated_median_radius_m"] == 100
    rows[1]["burn_p"] = [1.0] * 5
    assert calibrate(rows)["threshold"] > 1
    assert summarize(rows, calibrate(rows))["false_alarms"] == 0


def test_first_alarm_classifies_burn_passes_without_counting_early_alarms_as_detections():
    rows = [row(i, 2, burn_p=[int(start <= j) for j in range(5)]) for i, start in enumerate([1, 2, 3, 4, 5])]
    rows.append(row(0, 3, burn_p=[0, 1, 1, 1, 1]))
    stats = summarize(rows, {"threshold": 0.7, "radius_scale": 1.0})
    assert (stats["nonburn_n"], stats["false_alarms"], stats["burn_n"]) == (1, 1, 5)
    assert (stats["early_burn_alarms"], stats["timely_detections"]) == (1, 2)
    assert (stats["late_detections"], stats["missed_burns"], stats["median_detection_delay_s"]) == (1, 1, 15)
    assert stats["by_mode"]["burn"]["alarmed_passes"] == 4
    assert stats["mean_nll_per_sighting"] == 1.0


def test_promotion_pairs_by_orbit_accepts_exact_gain_and_holds_timely_detections():
    a = [row(i, m, burn_p=[0, 0, int(m == 2), 0, 0]) for i in range(2) for m in range(4)]
    b = [dict(r, error_m=90.0) for r in reversed(a)]
    c = {"threshold": 0.7, "radius_scale": 1.0}
    assert compare(a, b, c, c)["passed"]
    for r in b:
        if r["orbit"] == 1 and r["mode"] == 2:
            r["burn_p"] = [0, 0, 0, 0, 1]
    result = compare(a, b, c, c)
    assert not result["passed"] and not result["criteria"]["no_fewer_timely_detections"]
    b[0]["choice"] = 2
    with pytest.raises(ValueError, match="paired passes differ in choice"):
        compare(a, b, c, c)
    with pytest.raises(ValueError, match="four-world orbits"):
        compare(a[:-1], b, c, c)


def test_paired_interval_resamples_each_orbit_with_its_four_possible_worlds():
    a = [row(i, m) for i in range(2) for m in range(4)]
    b = [dict(r, error_m=(50.0 if r["orbit"] == 0 else 150.0)) for r in a]
    c = {"threshold": 0.7, "radius_scale": 1.0}
    # Both single-orbit extremes recur in a two-orbit bootstrap.
    result = compare(a, b, c, c)
    np.testing.assert_allclose(result["paired95_pct"], [-50.0, 50.0])
