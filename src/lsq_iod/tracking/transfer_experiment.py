"""Train on one spacecraft, seal it, then compare paired historical forecasts on two."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import transfer_models
from .blind_experiment import write_json
from .sentinel import DAY, Archive, _utc
from .sentinel_laser import predict_ranges
from .sentinel_physics import propagate
from .transfer_orbit import FEATURES, MODEL, corrected_trajectory, extract

TRAIN = tuple(f"s3a/2019-{m:02}-01" for m in range(1, 7))
VALIDATION, CALIBRATION = "s3a/2019-07-01", "s3a/2019-08-01"
TEST = tuple(f"{sat}/2019-{m:02}-01" for sat in ("s3a", "s3b") for m in (9, 11))
MODELS = ("physics", "mean", "ridge", "gru")


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def _xy(prefixes, keys):
    x, y = [], []
    for k in keys:
        d = _read(prefixes / (k + ".npz"))
        good = np.isfinite(d["y"]).all(1)
        x.append(d["x"][good])
        y.append(d["y"][good])
    return np.concatenate(x), np.concatenate(y)


def fit_and_lock(output, data, *, workers=1, cache=None):
    output, data = Path(output), Path(data)
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(cache) if cache is not None else output / "prefixes"
    extract(data, cache, (*TRAIN, VALIDATION, CALIBRATION), workers)
    x, y = _xy(cache, TRAIN)
    vx, vy = _xy(cache, [VALIDATION])
    learner = transfer_models.fit(x, y, vx, vy, output)
    cx, cy = _xy(cache, [CALIBRATION])
    n = len(cx)
    rank = min(n, int(np.ceil(0.9 * (n + 1))))
    radii = {
        m: float(np.sort(np.linalg.norm(pred - cy, axis=1))[rank - 1])
        for m, pred in transfer_models.predict(cx, output).items()
    }
    lock = {
        "version": 1,
        "models": list(MODELS),
        "selected": learner["selected"],
        "features": list(FEATURES),
        "training": list(TRAIN),
        "training_origins": len(x),
        "validation": VALIDATION,
        "validation_origins": len(vx),
        "validation_rmse_m": learner["validation_rmse_m"],
        "calibration": CALIBRATION,
        "calibration_origins": n,
        "calibration_rank": rank,
        "radius_m": radii,
        "file_sha256": {name: _digest(output / name) for name in ("transfer-weights.npz", "learners.json")},
        "fixture_sha256": {k: _digest(data / (k + ".npz")) for k in (*TRAIN, VALIDATION, CALIBRATION, *TEST)},
    }
    write_json(output / "lock.json", lock)
    print(
        f"Locked {lock['selected']} from {len(x)} training, {len(vx)} validation and {n} calibration forecasts.",
        flush=True,
    )
    return lock


def _laser_rows(arc, key, cutoff, state, period, corrections):
    sat, block = key.split("/")
    idx = np.flatnonzero(
        (arc.laser_times >= cutoff + 3600) & (arc.laser_times < cutoff + 7200) & (arc.laser_times < 3 * DAY)
    )
    if not len(idx):
        return []
    base = propagate(state, cutoff, 7201, arc.env, MODEL)
    predictions = {
        m: predict_ranges(
            corrected_trajectory(base, delta, cutoff, period), arc.data, idx, start_mjd=arc.start_mjd
        )["predicted_m"]
        for m, delta in corrections.items()
    }
    rows = []
    for j, i in enumerate(idx):
        observed = float(arc.data["slr_range_m"][i])
        rows.append(
            {
                "sat": sat,
                "block": block,
                "index": int(i),
                "station": str(arc.data["slr_station"][i]),
                "session": int(arc.data["slr_session"][i]),
                "origin_utc": _utc(cutoff, arc.start_mjd),
                "tx_utc": _utc(arc.laser_times[i], arc.start_mjd),
                "tx_s": float(arc.laser_times[i]),
                "lead_s": float(arc.laser_times[i] - cutoff),
                "observed_m": observed,
                "predicted_m": {m: float(pred[j]) for m, pred in predictions.items()},
                "errors_m": {m: float(pred[j] - observed) for m, pred in predictions.items()},
            }
        )
    return rows


def _geometry(arc):
    idx = []
    for i, t in enumerate(arc.laser_times):
        if not 0 <= t < 3 * DAY:
            continue
        try:
            arc.reference([t, t + 0.1])
        except ValueError:
            continue
        idx.append(i)
    if not idx:
        return {"n": 0, "rms_m": None}
    indices = np.array(idx)
    pred = predict_ranges(arc.reference, arc.data, indices, start_mjd=arc.start_mjd)["predicted_m"]
    errors = pred - arc.data["slr_range_m"][indices]
    return {"n": len(idx), "rms_m": float(np.sqrt(np.mean(errors**2))), "bias_m": float(np.mean(errors))}


def corrections_for(x, settings, *, radial_only):
    corrections = transfer_models.predict(x, settings)
    if not radial_only:
        return corrections
    return {m: corrections[m] * [1.0, 0.0, 0.0] for m in ("physics", "ridge", "gru")}


def _score_block(job):
    key, fixture, features, settings, radial_only = job
    sat, block = key.split("/")
    arc = Archive(fixture)
    d = _read(features)
    if d["fixture_sha256"].item() != arc.digest or _utc(0, arc.start_mjd)[:10] != block:
        raise ValueError(f"features do not match the dated arc {key}")
    corrections = corrections_for(d["x"], settings, radial_only=radial_only)
    origins, laser = [], []
    for i, t in enumerate(d["origin_s"]):
        values = {m: a[i] for m, a in corrections.items()}
        p = d["period_s"][i]
        if np.isfinite(d["y"][i]).all():
            origins.append(
                {
                    "sat": sat,
                    "block": block,
                    "origin_utc": _utc(t, arc.start_mjd),
                    "target_utc": _utc(t + p, arc.start_mjd),
                    "origin_s": float(t),
                    "period_s": float(p),
                    "prefix_n": int(d["fix_n"][i]),
                    "last_fix_s": float(d["last_fix_s"][i]),
                    "cutoff_state": d["cutoff_state"][i].tolist(),
                    "physics_terminal": d["base_terminal"][i].tolist(),
                    "reference_m": d["target_m"][i].tolist(),
                    "corrections_rtn_m": {m: v.tolist() for m, v in values.items()},
                    "errors_rtn_m": {m: (v - d["y"][i]).tolist() for m, v in values.items()},
                }
            )
        laser.extend(_laser_rows(arc, key, t, d["cutoff_state"][i], p, values))
    ids = {r["index"] for r in laser}
    assert len(ids) == len(laser)
    available = np.flatnonzero((arc.laser_times >= 0) & (arc.laser_times < 3 * DAY))
    support = {
        "fixture_sha256": arc.digest,
        "eligible_origins": len(origins),
        "archived_laser_n": len(available),
        "excluded_laser_indices": sorted(set(map(int, available)) - ids),
        "excluded_hours": dict(zip(map(str, d["excluded_hour"]), d["excluded_reason"].tolist(), strict=True)),
        "reference_only_geometry": _geometry(arc),
        "stations_used": sorted({r["station"] for r in laser}),
        "sessions_used": len({r["session"] for r in laser}),
    }
    print(f"{key}: {len(origins)} forecast positions; {len(laser)} independent laser ranges.", flush=True)
    return origins, laser, support


def _paired_gains(loss, dates, methods, seed):
    unique = np.unique(dates)
    daily = np.stack([loss[dates == d].sum(0) for d in unique])
    draws = np.random.default_rng(seed).integers(len(unique), size=(4000, len(unique)))
    resampled = daily[draws].sum(1)
    rms = np.sqrt(loss.mean(0))
    gains = 100 * (1 - rms / rms[0])
    ci = np.percentile(100 * (1 - np.sqrt(resampled / resampled[:, :1])), [2.5, 97.5], axis=0)
    return dict(zip(methods, gains.tolist(), strict=True)), dict(zip(methods, ci.T.tolist(), strict=True))


def summarize(origins, laser, radius, radial_radius=None):
    if not origins:
        raise ValueError("no supported position labels")
    methods = [m for m in MODELS if m in radius]
    e = np.asarray([[r["errors_rtn_m"][m] for m in methods] for r in origins])
    loss = np.sum(e * e, axis=2)
    rms = np.sqrt(loss.mean(0))
    dates = np.array([r["target_utc"][:10] for r in origins])
    gains, ci = _paired_gains(loss, dates, methods, 202002 if radial_radius is not None else 190911)
    models = {}
    for j, m in enumerate(methods):
        ranges = np.asarray([r["errors_m"][m] for r in laser])
        models[m] = {
            "n": len(origins),
            "rmse_m": float(rms[j]),
            "radial_rmse_m": float(np.sqrt(np.mean(e[:, j, 0] ** 2))),
            "rtn_rmse_m": np.sqrt(np.mean(e[:, j, :] ** 2, axis=0)).tolist(),
            "hits": int((loss[:, j] <= radius[m] ** 2).sum()),
            "radius_m": radius[m],
            "laser_n": len(laser),
            "laser_rmse_m": float(np.sqrt(np.mean(ranges**2))) if len(laser) else None,
            "laser_bias_m": float(ranges.mean()) if len(laser) else None,
        }
        if radial_radius is not None:
            models[m].update(
                radial_radius_m=radial_radius[m],
                radial_hits=int((np.abs(e[:, j, 0]) <= radial_radius[m]).sum()),
            )
    result = {
        "models": models,
        "date_clusters": np.unique(dates).tolist(),
        "gain_pct": gains,
        "paired95_pct": ci,
    }
    if radial_radius is not None:
        result["radial_gain_pct"], result["radial_paired95_pct"] = _paired_gains(
            e[:, :, 0] ** 2, dates, methods, 202002
        )
    return result


def decision(selected, ships, blocks):
    checks = {}
    for sat, group in ships.items():
        m, base = (group["models"][name] for name in (selected, "physics"))
        each = [v["models"] for k, v in blocks.items() if k.startswith(sat + "/")]
        checks[sat] = {
            "ten_percent_position_gain": m["rmse_m"] <= 0.9 * base["rmse_m"],
            "lower_error_in_both_blocks": all(b[selected]["rmse_m"] < b["physics"]["rmse_m"] for b in each),
            "independent_ranges_each_block": all(b[selected]["laser_n"] > 0 for b in each),
            "laser_within_five_percent": m["laser_n"] > 0
            and m["laser_rmse_m"] <= 1.05 * base["laser_rmse_m"],
            "coverage_at_least_85pct": m["hits"] >= 0.85 * m["n"],
            "radius_within_ten_percent": m["radius_m"] <= 1.1 * base["radius_m"],
        }
    passed = selected != "physics" and all(all(v.values()) for v in checks.values())
    neural = (
        passed
        and selected == "gru"
        and all(g["models"]["gru"]["rmse_m"] < g["models"]["ridge"]["rmse_m"] for g in ships.values())
    )
    return {
        "pass": passed,
        "neural_win": neural,
        "per_spacecraft": checks,
        "recommended": selected if passed else "physics",
    }


def read_lock(settings):
    lock = json.loads((settings / "lock.json").read_text())
    if lock["features"] != list(FEATURES) or any(
        _digest(settings / f) != h for f, h in lock["file_sha256"].items()
    ):
        raise ValueError("feature definition or learned artifact differs from the lock")
    return lock


def evaluate_arcs(output, data, settings, keys, radius, workers, *, radial_radius=None):
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "prefixes"
    extract(data, cache, keys, workers)
    jobs = [(k, data / (k + ".npz"), cache / (k + ".npz"), settings, radial_radius is not None) for k in keys]
    if workers == 1:
        rows = list(map(_score_block, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_score_block, jobs))
    origins = [item for oo, _, _ in rows for item in oo]
    laser = [item for _, ll, _ in rows for item in ll]
    blocks = {
        key: {**summarize(positions, ranges, radius, radial_radius), **support}
        for key, (positions, ranges, support) in zip(keys, rows, strict=True)
    }
    ships = {
        sat: summarize(
            [r for r in origins if r["sat"] == sat],
            [r for r in laser if r["sat"] == sat],
            radius,
            radial_radius,
        )
        for sat in ("s3a", "s3b")
    }
    write_json(output / "records.json", {"origins": origins, "laser": laser})
    return ships, blocks


def score_locked(output, data, settings, *, workers=1):
    output, data, settings = map(Path, (output, data, settings))
    lock = read_lock(settings)
    if any(_digest(data / (k + ".npz")) != lock["fixture_sha256"][k] for k in TEST):
        raise ValueError("test fixture differs from the locked source")
    radius = lock["radius_m"]
    ships, blocks = evaluate_arcs(output, data, settings, TEST, radius, workers)
    selected = lock["selected"]
    result = {
        "version": 1,
        "lock_sha256": _digest(settings / "lock.json"),
        "selected": selected,
        "models": list(MODELS),
        "radius_m": radius,
        "spacecraft": ships,
        "blocks": blocks,
        "gate": decision(selected, ships, blocks),
    }
    write_json(output / "results.json", result)
    print("Historical transfer decision:", result["gate"], flush=True)
    return result


def run(output, data, *, settings=None, workers=1, fit_only=False):
    output = Path(output)
    if workers not in (1, 2, 3, 4) or (settings and fit_only):
        raise ValueError("choose 1–4 workers; --fit-only cannot be combined with --settings")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if settings is None:
        fit_and_lock(output, data, workers=workers)
    if not fit_only:
        return score_locked(output, data, settings or output, workers=workers)
    return None
