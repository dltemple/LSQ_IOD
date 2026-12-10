"""Elapsed-time scoring for policies that change when their single paid sighting occurs."""

import numpy as np

from .blind_metrics import MODES, _forecast_scores, _trace

CAP_S = 120.0


def _first_alarm(row, threshold):
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("alarm threshold must be finite and nonnegative")
    times, p = _trace(row)
    hits = np.flatnonzero(p >= threshold)
    return float(times[hits[0]]) if hits.size else None


def _burn_delay(row, first):
    onset = row["onset_s"]
    if not np.isfinite(onset):
        raise ValueError("a burn requires a finite onset time")
    return None if first is None else first - onset


def pass_cost(row, threshold):
    """Training loss in seconds: elapsed time on a burn or the penalty for a false alarm."""
    if row["mode"] not in range(len(MODES)):
        raise ValueError("unknown pass mode")
    first = _first_alarm(row, threshold)
    if row["mode"] != 2:
        return 0.0 if first is None else CAP_S
    delay = _burn_delay(row, first)
    return CAP_S if delay is None or delay <= 0 else min(delay, CAP_S)


def summarize(rows, calibration):
    """Score every burn; early, missing and beyond-horizon alarms count at the cap."""
    if not rows:
        raise ValueError("at least one pass is required")
    threshold, scale = calibration["threshold"], calibration["radius_scale"]
    if not np.isfinite(scale) or scale < 0:
        raise ValueError("region scale must be finite and nonnegative")
    by_mode = {}
    false_alarms = early = missed = 0
    delays = []
    for mode, name in enumerate(MODES):
        subset = [r for r in rows if r["mode"] == mode]
        if not subset:
            continue
        first = [_first_alarm(r, threshold) for r in subset]
        n_alarms = sum(t is not None for t in first)
        by_mode[name] = {**_forecast_scores(subset, scale), "alarmed_passes": n_alarms}
        if mode != 2:
            false_alarms += n_alarms
            continue
        for r, t in zip(subset, first, strict=True):
            dt = _burn_delay(r, t)
            if dt is None:
                missed += 1
            elif dt <= 0:
                early += 1
            else:
                delays.append(dt)
    if sum(v["passes"] for v in by_mode.values()) != len(rows):
        raise ValueError("unknown pass mode")
    burn_n = early + missed + len(delays)
    delay = np.asarray(delays, dtype=float)
    total = CAP_S * (early + missed) + np.minimum(delay, CAP_S).sum()
    return {
        **_forecast_scores(rows, scale),
        "by_mode": by_mode,
        "orbits": len({r["orbit"] for r in rows}),
        "burn_n": burn_n,
        "nonburn_n": len(rows) - burn_n,
        "false_alarms": false_alarms,
        "capped_mean_s": float(total / burn_n) if burn_n else None,
        "detected_by_30s": int((delay <= 30).sum()),
        "detected_by_60s": int((delay <= 60).sum()),
        "early_burn_alarms": early,
        "detected_within_120s": int((delay <= CAP_S).sum()),
        "detected_after_120s": int((delay > CAP_S).sum()),
        "missed_burns": missed,
        "median_detection_delay_s": float(np.median(delay)) if delays else None,
    }


def pair(baseline, candidate, baseline_cal, candidate_cal):
    """Compare matched policies on one draw. Positive savings favor the candidate."""
    lhs = {(r["orbit"], r["mode"]): r for r in baseline}
    rhs = {(r["orbit"], r["mode"]): r for r in candidate}
    orbits = sorted({i for i, _ in lhs})
    if (
        not orbits
        or len(lhs) != len(baseline)
        or len(rhs) != len(candidate)
        or lhs.keys() != rhs.keys()
        or lhs.keys() != {(i, m) for i in orbits for m in range(len(MODES))}
    ):
        raise ValueError("pair requires the same complete four-world orbit groups once per policy")

    savings = []
    gained = lost = 0
    for key in sorted(lhs):
        a, b = lhs[key], rhs[key]
        if not a.get("free_digest") or a["free_digest"] != b.get("free_digest"):
            raise ValueError(f"free readings differ at orbit/mode {key}")
        if (
            not np.isfinite(a["onset_s"])
            or a["onset_s"] != b["onset_s"]
            or a["onset_s"] != lhs[key[0], 2]["onset_s"]
        ):
            raise ValueError(f"unmatched onset at orbit/mode {key}")
        ac = pass_cost(a, baseline_cal["threshold"])
        bc = pass_cost(b, candidate_cal["threshold"])
        if key[1] == 2:
            savings.append(ac - bc)
        else:
            gained += bc > ac
            lost += bc < ac

    # With one burn in every quartet, each paired difference represents one entire parent orbit.
    delta = np.asarray(savings)
    rng = np.random.default_rng(511093)
    draws = rng.integers(0, len(delta), size=(2000, len(delta)))
    ci = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist()
    rmse = []
    for rows in (baseline, candidate):
        errs = np.asarray([r["error_m"] for r in rows], dtype=float)
        if not np.isfinite(errs).all() or np.any(errs < 0):
            raise ValueError("position errors must be finite and nonnegative")
        rmse.append(float(np.sqrt(np.mean(errs**2))))
    saving = float(np.mean(delta))
    controls = {
        "interval_above_zero": ci[0] > 0,
        "no_extra_false_alarms": gained <= lost,
        "rmse_within_5pct": rmse[1] <= 1.05 * rmse[0],
    }
    beats_simple = all(controls.values())
    enough = saving >= 3.0
    return {
        "orbits": len(orbits),
        "saving_s": saving,
        "paired95_s": ci,
        "false_alarms_gained": gained,
        "false_alarms_lost": lost,
        "rmse_ratio": rmse[1] / rmse[0] if rmse[0] > 0 else None,
        "criteria": {"saving_at_least_3s": enough, **controls},
        "beats_simple": beats_simple,
        "passed": enough and beats_simple,
    }
