"""Score blind forecasts and burn alarms on matched passes.

An alarm is the first sighting whose burn probability reaches the calibrated
threshold. Every pass counts once, however long the probability stays high.
"""

import numpy as np

from .bias_metrics import Q90, gain

MODES = ("coast", "outlier", "burn", "drift")


def _trace(row):
    times = np.asarray(row["times"], dtype=float)
    p = np.asarray(row["burn_p"], dtype=float)
    if times.ndim != 1 or not times.size or p.shape != times.shape or np.any(np.diff(times) <= 0):
        raise ValueError("alarm probabilities need one value per chronological sighting")
    if not np.isfinite(times).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("sighting times must be finite and burn probabilities must be in [0, 1]")
    return times, p


def calibrate(rows):
    """Fit the 1% nonburn-pass alarm budget and the pooled 90% position region."""
    nonburn = sorted((float(_trace(r)[1].max()) for r in rows if r["mode"] != 2), reverse=True)
    if not nonburn:
        raise ValueError("alarm calibration requires nonburn passes")
    # At most floor(n / 100) maxima can exceed this order statistic, even with ties.
    threshold = float(np.nextafter(nonburn[len(nonburn) // 100], np.inf))
    distances = np.asarray([r["mahalanobis2"] for r in rows], dtype=float)
    if not np.isfinite(distances).all() or np.any(distances < 0):
        raise ValueError("squared Mahalanobis distances must be finite and nonnegative")
    scale = np.quantile(np.sqrt(distances / Q90), 0.90, method="inverted_cdf")
    return {"threshold": threshold, "radius_scale": float(scale)}


def _forecast_scores(rows, scale):
    values = np.array([(r["error_m"], r["mahalanobis2"], r["radius90_m"]) for r in rows], dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(
            "forecast errors, squared Mahalanobis distances and radii must be finite and nonnegative"
        )
    errors, distances, radii = values.T
    ll = np.concatenate([r["loglik"] for r in rows])
    if ll.ndim != 1 or not np.isfinite(ll).all() or any(len(r["loglik"]) != len(r["times"]) for r in rows):
        raise ValueError("each sighting needs its own finite predictive log likelihood")
    raw = int(np.count_nonzero(distances <= Q90))
    calibrated = int(np.count_nonzero(np.sqrt(distances / Q90) <= scale))
    radius = float(np.median(radii))
    return {
        "passes": len(rows),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "sightings": int(ll.size),
        "mean_nll_per_sighting": -float(np.mean(ll)),
        "raw_hits": raw,
        "raw_coverage": raw / len(rows),
        "raw_median_radius_m": radius,
        "calibrated_hits": calibrated,
        "calibrated_coverage": calibrated / len(rows),
        "calibrated_median_radius_m": radius * scale,
    }


def summarize(rows, calibration):
    """Separate early, timely, late and absent first alarms on true burn passes."""
    if not rows:
        raise ValueError("at least one scored pass is required")
    threshold, scale = calibration["threshold"], calibration["radius_scale"]
    if not np.isfinite([threshold, scale]).all() or threshold < 0 or scale < 0:
        raise ValueError("calibrated threshold and radius scale must be finite and nonnegative")
    by_mode = {}
    missed = early = timely = late = false_alarms = burn_n = 0
    delays = []
    for mode, name in enumerate(MODES):
        subset = [r for r in rows if r["mode"] == mode]
        if not subset:
            continue
        scores = by_mode[name] = _forecast_scores(subset, scale)
        alarms = 0
        for row in subset:
            times, p = _trace(row)
            hits = np.flatnonzero(p >= threshold)
            alarms += int(hits.size > 0)
            if mode != 2:
                false_alarms += int(hits.size > 0)
                continue
            burn_n += 1
            if not np.isfinite(row["onset_s"]):
                raise ValueError("a simulated burn needs a finite onset time for scoring")
            if not hits.size:
                missed += 1
                continue
            first = hits[0]
            first_eligible = np.searchsorted(times, row["onset_s"], side="right")
            if first < first_eligible:
                early += 1
                continue
            delays.append(times[first] - row["onset_s"])
            if first < first_eligible + 2:
                timely += 1
            else:
                late += 1
        scores["alarmed_passes"] = alarms
    if sum(v["passes"] for v in by_mode.values()) != len(rows):
        raise ValueError("unrecognized blind pass mode")
    return {
        **_forecast_scores(rows, scale),
        "orbits": len({r["orbit"] for r in rows}),
        "nonburn_n": len(rows) - burn_n,
        "false_alarms": false_alarms,
        "burn_n": burn_n,
        "timely_detections": timely,
        "early_burn_alarms": early,
        "late_detections": late,
        "missed_burns": missed,
        "median_detection_delay_s": float(np.median(delays)) if delays else None,
        "by_mode": by_mode,
    }


def compare(baseline_rows, candidate_rows, baseline_cal, candidate_cal):
    """Apply the promotion rule on one draw, resampling complete four-world orbits."""
    baseline = {(r["orbit"], r["mode"]): r for r in baseline_rows}
    candidate = {(r["orbit"], r["mode"]): r for r in candidate_rows}
    orbits = {orbit for orbit, _ in baseline}
    if (
        not orbits
        or baseline.keys() != candidate.keys()
        or len(baseline) != len(baseline_rows)
        or len(candidate) != len(candidate_rows)
        or baseline.keys() != {(orbit, mode) for orbit in orbits for mode in range(len(MODES))}
    ):
        raise ValueError("comparison requires the same complete four-world orbits once per estimator")
    paired = []
    for key in sorted(baseline):
        a, b = baseline[key], candidate[key]
        for field in ("onset_s", "times", "choice", "stations", "observation_digest"):
            if (field in a) != (field in b) or not np.array_equal(a.get(field), b.get(field)):
                raise ValueError(f"paired passes differ in {field} at orbit/mode {key}")
        paired.append({"orbit": key[0], "scores": {"baseline": a, "candidate": b}})
    a = summarize(baseline_rows, baseline_cal)
    b = summarize(candidate_rows, candidate_cal)
    if a["rmse_m"] == 0:
        raise ValueError("relative RMSE reduction is undefined for a perfect baseline")
    change = gain(paired, "baseline", "candidate")
    criteria = {
        "rmse_gain_at_least_10pct": b["rmse_m"] <= 0.9 * a["rmse_m"],
        "interval_above_zero": change["paired95_pct"][0] > 0,
        "no_extra_false_alarms": b["false_alarms"] <= a["false_alarms"],
        "no_fewer_timely_detections": b["timely_detections"] >= a["timely_detections"],
    }
    return {
        "scores": {"baseline": a, "candidate": b},
        "gain_pct": change["pct"],
        "paired95_pct": change["paired95_pct"],
        "criteria": criteria,
        "passed": all(criteria.values()),
    }
