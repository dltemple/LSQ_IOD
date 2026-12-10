"""A new calendar test of a one-axis correction, using the unchanged 2019 learners."""

import json
from pathlib import Path

import numpy as np

from .blind_experiment import write_json
from .transfer_experiment import CALIBRATION, _digest, _xy, corrections_for, evaluate_arcs, read_lock
from .transfer_orbit import extract

TEST = tuple(f"{sat}/2020-{m:02}-01" for sat in ("s3a", "s3b") for m in (2, 6, 10))


def calibrate(output, data, models, *, cache=None):
    output, data, models = map(Path, (output, data, models))
    lock = read_lock(models)
    digest = _digest(data / (CALIBRATION + ".npz"))
    if digest != lock["fixture_sha256"][CALIBRATION]:
        raise ValueError("radial calibration must reuse the sealed August 2019 spacecraft and observations")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "radial-lock.json").exists():
        raise ValueError("the radial calibration is already sealed in this directory")
    cache = output / "prefixes" if cache is None else Path(cache)
    extract(data, cache, [CALIBRATION], 1)
    x, y = _xy(cache, [CALIBRATION])
    rank = min(len(x), int(np.ceil(0.9 * (len(x) + 1))))
    radius, radial_radius = {}, {}
    for name, pred in corrections_for(x, models, radial_only=True).items():
        error = pred - y
        radius[name] = float(np.sort(np.linalg.norm(error, axis=1))[rank - 1])
        radial_radius[name] = float(np.sort(np.abs(error[:, 0]))[rank - 1])
    result = {
        "version": 1,
        "training_lock_sha256": _digest(models / "lock.json"),
        "calibration": CALIBRATION,
        "calibration_sha256": digest,
        "origins": len(x),
        "quantile_rank": rank,
        "test": list(TEST),
        "radius_m": radius,
        "radial_radius_m": radial_radius,
        "fixture_sha256": {k: _digest(data / (k + ".npz")) for k in TEST},
    }
    write_json(output / "radial-lock.json", result)
    return result


def decision(ships, blocks):
    checks: dict[str, dict[str, dict[str, bool]]] = {}
    for method in ("ridge", "gru"):
        checks[method] = {}
        for sat, g in ships.items():
            model, base = g["models"][method], g["models"]["physics"]
            periods = [v["models"] for k, v in blocks.items() if k.startswith(sat + "/")]
            checks[method][sat] = {
                "radial_gain_at_least_30pct": g["radial_gain_pct"][method] >= 30,
                "positive_paired_lower_bound": g["radial_paired95_pct"][method][0] > 0,
                "lower_radial_rmse_each_block": all(
                    d[method]["radial_rmse_m"] < d["physics"]["radial_rmse_m"] for d in periods
                ),
                "position_within_two_percent": model["rmse_m"] <= 1.02 * base["rmse_m"],
                "independent_laser_each_block": all(d[method]["laser_n"] > 0 for d in periods),
                "laser_within_five_percent": model["laser_n"] > 0
                and model["laser_rmse_m"] <= 1.05 * base["laser_rmse_m"],
                "radial_coverage_at_least_85pct": model["radial_hits"] >= 0.85 * model["n"],
                "sphere_coverage_at_least_85pct": model["hits"] >= 0.85 * model["n"],
                "radial_radius_within_ten_percent": model["radial_radius_m"] <= 1.1 * base["radial_radius_m"],
                "sphere_radius_within_ten_percent": model["radius_m"] <= 1.1 * base["radius_m"],
            }
    qualifies = {m: all(all(v.values()) for v in per_ship.values()) for m, per_ship in checks.items()}
    neural = qualifies["gru"] and all(
        g["models"]["gru"]["radial_rmse_m"] <= 0.95 * g["models"]["ridge"]["radial_rmse_m"]
        for g in ships.values()
    )
    recommended = (
        "gru"
        if neural or (qualifies["gru"] and not qualifies["ridge"])
        else "ridge"
        if qualifies["ridge"]
        else "physics"
    )
    return {
        "recommended": recommended,
        "qualifies": qualifies,
        "neural_win": neural,
        "per_spacecraft": checks,
    }


def score_locked(output, data, models, settings, *, workers=1):
    output, data, models, settings = map(Path, (output, data, models, settings))
    read_lock(models)
    lock = json.loads((settings / "radial-lock.json").read_text())
    if lock["test"] != list(TEST) or _digest(models / "lock.json") != lock["training_lock_sha256"]:
        raise ValueError("the dates or fitted learners differ from the radial protocol")
    for key in TEST:
        meta = json.loads((data / (key + ".metadata.json")).read_text())
        if (
            _digest(data / (key + ".npz")) != meta["sha256"]
            or meta["sha256"] != lock["fixture_sha256"][key]
            or meta["satellite"] != key.split("/")[0]
        ):
            raise ValueError(f"source metadata does not identify {key}")
    ships, blocks = evaluate_arcs(
        output, data, models, TEST, lock["radius_m"], workers, radial_radius=lock["radial_radius_m"]
    )
    result = {
        "version": 1,
        "lock_sha256": _digest(settings / "radial-lock.json"),
        "models": ["physics", "ridge", "gru"],
        "radius_m": lock["radius_m"],
        "radial_radius_m": lock["radial_radius_m"],
        "spacecraft": ships,
        "blocks": blocks,
        "gate": decision(ships, blocks),
    }
    write_json(output / "results.json", result)
    print("Radial decision:", result["gate"]["recommended"], result["gate"]["qualifies"], flush=True)
    return result


def run(output, data, models, *, settings=None, workers=1, calibrate_only=False):
    output = Path(output)
    if workers not in (1, 2, 3, 4) or (settings and calibrate_only):
        raise ValueError("choose 1–4 workers; --calibrate-only cannot be combined with --settings")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if settings is None:
        calibrate(output, data, models)
    if not calibrate_only:
        return score_locked(output, data, models, settings or output, workers=workers)
    return None
