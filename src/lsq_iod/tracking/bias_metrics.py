"""Paired orbit-level scores and conditional uncertainty checks for the bias experiment."""

import numpy as np
from scipy.stats import chi2

CAUSES = ("coast", "one-off", "burn", "persistent")
Q90 = float(chi2.ppf(0.90, 3))


def orbit_pairs(rows, baseline, candidate, *, mode=None):
    """Squared errors by orbit, retaining entire counterfactual groups in a resample."""
    groups: dict[int, list] = {}
    for row in rows:
        if mode is None or row["mode"] == mode:
            groups.setdefault(row["orbit"], []).append(
                [row["scores"][name]["error_m"] ** 2 for name in (baseline, candidate)]
            )
    return np.array([np.mean(pairs, axis=0) for pairs in groups.values()])


def gain(rows, baseline, candidate):
    """Percent reduction in position RMSE; positive favors candidate."""
    mse = orbit_pairs(rows, baseline, candidate)

    def percent(m):
        return 100 * (1 - np.sqrt(m[..., 1] / m[..., 0]))

    rng = np.random.default_rng(732913)
    samples = rng.integers(len(mse), size=(2000, len(mse)))
    return {
        "pct": float(percent(mse.mean(axis=0))),
        "paired95_pct": np.percentile(percent(mse[samples].mean(axis=1)), [2.5, 97.5]).tolist(),
    }


def model_scores(rows, name):
    labels = np.array([r["mode"] for r in rows])
    predictions = [r["scores"][name] for r in rows]
    errors = np.array([p["error_m"] for p in predictions])
    weights = np.array([p["weights"] for p in predictions])
    alarm = weights[:, 2] >= 0.5
    nonburn = labels != 2
    return {
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "brier": float(np.mean(np.sum((weights - np.eye(4)[labels]) ** 2, axis=1))),
        "false_alarms": int(alarm[nonburn].sum()),
        "nonburn_n": int(nonburn.sum()),
        "burn_detected": int(alarm[~nonburn].sum()),
        "burn_n": int((~nonburn).sum()),
        "by_cause": {
            label: {
                "rmse_m": float(np.sqrt(np.mean(errors[labels == i] ** 2))),
                "burn_alarms": int(alarm[labels == i].sum()),
                "n": int((labels == i).sum()),
            }
            for i, label in enumerate(CAUSES)
        },
    }


def decision(rows, selected):
    scores = {name: model_scores(rows, name) for name in rows[0]["scores"]}
    comparisons = {name: gain(rows, "bank", name) for name in scores if name != "bank"}
    selected_gain = comparisons[selected]
    tests = {
        "rmse_gain_at_least_10pct": scores[selected]["rmse_m"] <= 0.9 * scores["bank"]["rmse_m"],
        "interval_above_zero": selected_gain["paired95_pct"][0] > 0.0,
        "no_extra_false_alarms": scores[selected]["false_alarms"] <= scores["bank"]["false_alarms"],
    }
    return {
        "orbits": len({r["orbit"] for r in rows}),
        "episodes": len(rows),
        "selected": selected,
        "scores": scores,
        "vs_bank": comparisons,
        "criteria": tests,
        "passed": all(tests.values()),
        "shared_offer_counts": np.bincount([r["choice"] for r in rows], minlength=3).tolist(),
    }


def radius_scales(rows):
    """Fit each direction-independent multiplier on calibration episodes only."""
    return {
        name: float(np.sqrt(np.quantile([r["scores"][name]["mahalanobis2"] for r in rows], 0.90) / Q90))
        for name in ("linear", "nonlinear")
    }


def spread_scores(rows, scales):
    modes = np.array([r["mode"] for r in rows])
    result = {}
    for name, scale in scales.items():
        predictions = [r["scores"][name] for r in rows]
        d = np.array([p["mahalanobis2"] for p in predictions])
        rad = np.array([p["radius90_m"] for p in predictions])
        result[name] = {
            "rmse_m": float(np.sqrt(np.mean([p["error_m"] ** 2 for p in predictions]))),
            "raw_coverage": float(np.mean(d <= Q90)),
            "pooled_coverage": float(np.mean(d <= Q90 * scale**2)),
            "pooled_scale": scale,
            "raw_median_radius_m": float(np.median(rad)),
            "pooled_median_radius_m": float(scale * np.median(rad)),
            "coverage": {
                label: {
                    "n": int((modes == i).sum()),
                    "raw_hits": int(np.sum(d[modes == i] <= Q90)),
                    "pooled_hits": int(np.sum(d[modes == i] <= Q90 * scale**2)),
                    "raw_median_radius_m": float(np.median(rad[modes == i])),
                }
                for i, label in enumerate(CAUSES[: modes.max() + 1])
            },
        }
    burns = [r["scores"] for r in rows if r["mode"] == 2]
    changes = np.array(
        [int(r["nonlinear"]["mahalanobis2"] <= Q90) - int(r["linear"]["mahalanobis2"] <= Q90) for r in burns]
    )
    rng = np.random.default_rng(23821)
    samples = rng.integers(len(burns), size=(2000, len(burns)))
    criteria = {
        "raw_burn_coverage_improved": bool(changes.mean() > 0),
        "overall_rmse_within_1pct": result["nonlinear"]["rmse_m"] <= 1.01 * result["linear"]["rmse_m"],
    }
    return {
        "orbits": len(burns),
        "methods": result,
        "rmse_gain": gain(rows, "linear", "nonlinear"),
        "burn_coverage_gain_pp": float(100 * changes.mean()),
        "paired95_burn_coverage_gain_pp": (
            100 * np.percentile(changes[samples].mean(axis=1), [2.5, 97.5])
        ).tolist(),
        "criteria": criteria,
        "passed": all(criteria.values()),
    }
