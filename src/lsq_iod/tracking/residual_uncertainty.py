"""One orbit-confidence region for ordinary and unannounced disturbance futures."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .residual_experiment import _load, _predict, _rms, _write
from .residual_sim import simulate

SHAPE = {"ordinary": 870101, "changed": 870107}
QUANTILE = {"ordinary": 870119, "changed": 870131}
TEST = (870151, 870173)


def _errors(arcs, predictors):
    lock, ridge, net = predictors
    positions, _, frame = _predict(arcs.fixes, arcs.periods, ridge, net, (lock["selected_classical"], "gru"))
    return {k: np.einsum("nij,nj->ni", frame, pos - arcs.target_position) for k, pos in positions.items()}


def _draw_errors(count, seeds, predictors):
    return {
        k: _errors(
            simulate("test", count, seed, stress="blackout-change" if k == "changed" else None), predictors
        )
        for k, seed in seeds.items()
    }


def _q(shape, errors):
    d2 = np.einsum("ni,ij,nj->n", errors, np.linalg.inv(shape), errors)
    rank = min(len(d2), int(np.ceil(0.9 * (len(d2) + 1))))
    return float(np.sort(d2)[rank - 1])


def _both_worlds(shape, ordinary, changed):
    cuts = {"ordinary": _q(shape, ordinary), "changed": _q(shape, changed)}
    return {
        "rtn_second_moment_m2": np.asarray(shape).tolist(),
        "mahalanobis2_cut": max(cuts.values()),
        "per_world_cut": cuts,
    }


def fit_envelopes(output, models):
    output, models = Path(output), Path(models)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"select an empty envelope fit directory: {output}")
    predictors = _load(models)
    main = predictors[0]
    shape_errors = _draw_errors(192, SHAPE, predictors)
    quantile_errors = _draw_errors(256, QUANTILE, predictors)
    regions = {}
    for name in (main["selected_classical"], "gru"):
        nominal = main["calibration"][name]
        uncentered = sum(
            shape_errors[k][name].T @ shape_errors[k][name] / (2 * len(shape_errors[k][name])) for k in SHAPE
        )
        rot = 0.98 * uncentered + 0.02 * np.diag(np.diag(uncentered))
        a, b = quantile_errors["ordinary"][name], quantile_errors["changed"][name]
        regions[name] = {
            "nominal": nominal,
            "uniform": _both_worlds(np.array(nominal["rtn_second_moment_m2"]), a, b),
            "directional": _both_worlds(rot, a, b),
        }
    lock = {
        "point_lock_sha256": hashlib.sha256((models / "lock.json").read_bytes()).hexdigest(),
        "shape_seeds": SHAPE,
        "shape_n_each": 192,
        "quantile_seeds": QUANTILE,
        "quantile_n_each": 256,
        "regions": regions,
    }
    _write(output / "envelope-lock.json", lock)
    np.savez_compressed(
        output / "envelope-calibration.npz",
        **{
            f"{stage}_{k}_{m}": by_model[m]
            for stage, draw in (("shape", shape_errors), ("quantile", quantile_errors))
            for k, by_model in draw.items()
            for m in by_model
        },
    )
    return lock


def _region(cal, errors):
    shape = np.array(cal["rtn_second_moment_m2"]) * cal["mahalanobis2_cut"]
    semi = np.sqrt(np.linalg.eigvalsh(shape))[::-1]
    inside = np.einsum("ni,ij,nj->n", errors, np.linalg.inv(shape), errors) <= 1
    return {
        "n": len(errors),
        "covered": int(inside.sum()),
        "coverage90": float(inside.mean()),
        "radius90_m": float(np.exp(np.mean(np.log(semi)))),
        "major_axis_m": float(semi[0]),
        "principal_semiaxes_m": semi.tolist(),
        "rtn_extents_m": np.sqrt(np.diag(shape)).tolist(),
    }


def score_envelopes(output, models, settings):
    output, models, settings = Path(output), Path(models), Path(settings)
    path = settings / "envelope-lock.json"
    lock = json.loads(path.read_text())
    if hashlib.sha256((models / "lock.json").read_bytes()).hexdigest() != lock["point_lock_sha256"]:
        raise ValueError("envelope and point forecaster belong to different model locks")
    main, ridge, net = _load(models)
    methods = (main["selected_classical"], "gru")
    result = {
        "point_lock_sha256": lock["point_lock_sha256"],
        "envelope_lock_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "tests": {},
    }
    decisions: dict[str, list[tuple[bool, bool]]] = {m: [] for m in methods}
    for seed in TEST:
        ordinary = simulate("test", 384, seed)
        changed = simulate("test", 384, seed, stress="blackout-change")
        if not np.array_equal(ordinary.fixes, changed.fixes) or not np.array_equal(
            ordinary.periods, changed.periods
        ):
            raise RuntimeError("paired futures must share every observed fix and the forecast horizon")
        positions, _, frame = _predict(ordinary.fixes, ordinary.periods, ridge, net, methods)
        study = {}
        raw = {
            "orbit_id": ordinary.orbit_id,
            "fixes": ordinary.fixes,
            "period_s": ordinary.periods,
            "truth_ordinary": ordinary.target_position,
            "truth_changed": changed.target_position,
            "rtn": frame,
        }
        for name in methods:
            pos = positions[name]
            raw[name] = pos
            worlds = {}
            for world, arcs in (("ordinary", ordinary), ("changed", changed)):
                e = np.einsum("nij,nj->ni", frame, pos - arcs.target_position)
                worlds[world] = {
                    "rmse_m": _rms(e),
                    "regions": {k: _region(cal, e) for k, cal in lock["regions"][name].items()},
                }
            a, b = worlds["ordinary"]["regions"], worlds["changed"]["regions"]
            checks = {
                "at_least_85pct_in_both": min(a["directional"]["coverage90"], b["directional"]["coverage90"])
                >= 0.85,
                "ten_pct_smaller_radius": a["directional"]["radius90_m"] <= 0.9 * a["uniform"]["radius90_m"],
                "changed_coverage_within_five_points": b["directional"]["coverage90"] + 0.05
                >= b["uniform"]["coverage90"],
            }
            decisions[name].append(
                (all(checks.values()), min(a["uniform"]["coverage90"], b["uniform"]["coverage90"]) >= 0.85)
            )
            study[name] = {"worlds": worlds, "criteria": checks, "passed": all(checks.values())}
        result["tests"][str(seed)] = study
        np.savez_compressed(output / f"envelope-orbits-{seed}.npz", **raw)
        print(
            f"Blackout envelope test {seed}: {len(ordinary.fixes)} observed prefixes, two possible futures each",
            flush=True,
        )
    result["preferred_when_disturbances_plausible"] = {
        m: ("directional" if all(x[0] for x in z) else "uniform" if all(x[1] for x in z) else None)
        for m, z in decisions.items()
    }
    _write(output / "envelope-results.json", result)
    return result


def run_disturbance(output, *, models, settings=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"select an empty output directory: {output}")
    if settings is None:
        fit_envelopes(output, models)
    return score_envelopes(output, models, output if settings is None else settings)
