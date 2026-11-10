import json
from pathlib import Path

import numpy as np

from lsq_iod.tracking.coast import _cases, _load_year, _paired_months, forecast

ROOT = Path(__file__).resolve().parents[1] / "docs/tracking/transfer/coast"


def test_missing_a_gauge_hour_excludes_one_target_and_all_prefixes_that_need_it():
    t = np.arange(np.datetime64("2019-01-01T00"), np.datetime64("2019-01-05T00"), np.timedelta64(1, "h"))
    tide = np.cos(np.arange(len(t)) * np.pi / 6)
    measured = tide + 0.01 * np.arange(len(t))
    full = _cases(t, measured, tide)
    measured[40] = np.nan
    sparse = _cases(t, measured, tide)
    np.testing.assert_array_equal(np.setdiff1d(full.origin, sparse.origin), t[np.r_[34, 40:64]])
    assert (
        sparse.counts["missing_prefix"] == 24 and sparse.counts["missing_target_after_complete_prefix"] == 1
    )
    # A missing intermediate hour is harmless for the unupdated forecast that starts at hour 39.
    idx = int(np.where(sparse.origin == t[39])[0][0])
    np.testing.assert_allclose(sparse.history[idx], 0.01 * np.arange(16, 40))
    assert sparse.target[idx] == t[45]


def test_changing_future_measurements_changes_the_grade_but_cannot_change_the_prediction():
    lock = json.loads((ROOT / "reference/coast-lock.json").read_text())
    t = np.arange(np.datetime64("2019-01-01T00"), np.datetime64("2019-01-04T00"), np.timedelta64(1, "h"))
    tide = np.cos(np.arange(len(t)) * np.pi / 6)
    measured = tide + np.sin(np.arange(len(t))) / 10
    a = _cases(t, measured, tide)
    measured[37:] += 5.0
    b = _cases(t, measured, tide)
    i = np.where(a.origin == t[36])[0]
    assert b.observed[i] - a.observed[i] == 5.0
    first, second = (forecast(c.history[i], c.tide[i], lock) for c in (a, b))
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])


def test_2019_lock_reproduces_with_augmented_least_squares_and_disjoint_calibration():
    lock = json.loads((ROOT / "reference/coast-lock.json").read_text())
    hours, measured, tide = _load_year(ROOT / "data", "9414290", 2019)
    # Enumerate literal clock hours and fit a separate least-squares system, including its free intercept.
    residual = dict(zip(hours, measured - tide, strict=True))

    def examples(start, end):
        x, y = [], []
        for t in hours:
            history = t - np.arange(23, -1, -1) * np.timedelta64(1, "h")
            future = t + np.timedelta64(6, "h")
            if history[0] >= np.datetime64(start) and future < np.datetime64(end):
                row = [residual[h] for h in history]
                if np.isfinite(row).all() and np.isfinite(residual[future]):
                    x.append(row)
                    y.append(residual[future])
        return np.array(x), np.array(y)

    x, y = examples("2019-01-01", "2019-11-01")
    scaled = (x - x.mean(0)) / x.std(0)
    design = np.column_stack((np.ones(len(x)), scaled))
    penalty_rows = np.column_stack((np.zeros(24), np.eye(24) * np.sqrt(len(y) * lock["penalty"])))
    fit = np.linalg.lstsq(np.vstack((design, penalty_rows)), np.r_[y, np.zeros(24)], rcond=None)[0]
    np.testing.assert_allclose(fit, [lock["intercept_m"], *lock["ridge_m"]], atol=1e-12)
    cal_x, cal_y = examples("2019-12-01", "2020-01-01")
    cal_pred = fit[0] + (cal_x - x.mean(0)) / x.std(0) @ fit[1:]
    rank = int(np.ceil((len(cal_y) + 1) * 0.90))
    np.testing.assert_allclose(np.sort(abs(cal_pred - cal_y))[rank - 1], lock["radius90_m"]["ridge"])


def test_month_resampling_preserves_pairing_with_unequal_numbers_of_origins():
    month = np.repeat([1, 2, 3], [1, 5, 11])
    baseline = np.linspace(-5, 7, len(month))
    result = _paired_months(0.75 * baseline, baseline, month)
    np.testing.assert_allclose([result["gain_percent"], *result["month_cluster_95_percent"]], 25)
