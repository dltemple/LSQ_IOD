"""Local comparison of tracking filters without an event flag or a known burn epoch."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark import Prediction, score
from .bias_metrics import gain
from .blind_bank import BlindTracker
from .blind_metrics import calibrate, summarize
from .blind_sim import DRIFT_RATES, simulate_blind
from .filters import _sensor

VALIDATION, CALIBRATION, PILOT, STRESS = 731117, 731129, 731093, 731171
_SLOW, _FAST = DRIFT_RATES
CLASSICAL = {
    "fixed-middle": (float(np.sqrt(_SLOW * _FAST)),),
    "adaptive": (_SLOW, _FAST),
    "fixed-slow": (_SLOW,),
    "fixed-fast": (_FAST,),
}


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_rows(path: Path, rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")


def rmse(rows, mode=None):
    errors = [row["error_m"] for row in rows if mode is None or row["mode"] == mode]
    return float(np.sqrt(np.mean(np.square(errors))))


def track_pass(ep, model, *, oracle=None, choice=None, trace=False):
    """Step through acquired readings; consult evaluation labels only for scoring or a named diagnostic."""
    rates = CLASSICAL[model]
    onset = ep.onset_s if oracle in ("onset", "joint") else None
    if oracle in ("rate", "joint"):
        rates = (ep.drift_rate,)
    bank = BlindTracker(ep.nominal_state, rates=rates, known_onset=onset)
    history = ep.sightings(choice)
    loglik, alarms, frames = [], [], []
    for obs in history:
        look = obs.look
        if trace:
            predicted, cov = bank.predict_measurement(look)
            innovation = obs.residual - predicted
        loglik.append(float(bank.observe(obs)))
        weights = bank.probabilities
        alarms.append(float(weights[2]))
        if trace:
            mean, _ = bank.forecast(ep.horizon_s)
            frames.append(
                {
                    "time_s": float(look.time_s),
                    "station": int(look.station),
                    "kind": look.kind,
                    "channels": list(_sensor(look)),
                    "residual": obs.residual.tolist(),
                    "innovation_sd": (innovation / np.sqrt(np.diag(cov))).tolist(),
                    "probabilities": weights.tolist(),
                    "forecast_error_m": float(np.linalg.norm(mean - ep.truth)),
                }
            )
    mean, cov = bank.forecast(ep.horizon_s)
    record = score(Prediction(mean, cov, None), ep.truth)
    observations = hashlib.sha256()
    for sight in history:
        for value in (sight.look.H, sight.look.sigma, sight.residual):
            observations.update(np.asarray(value, dtype="<f8").tobytes())
    return {
        **{k: record[k] for k in ("error_m", "mahalanobis2", "radius90_m")},
        "orbit": int(ep.orbit_id),
        "mode": int(ep.mode),
        "choice": int(ep.choice if choice is None else choice),
        "times": [float(s.look.time_s) for s in history],
        "stations": [int(s.look.station) for s in history],
        "observation_digest": observations.hexdigest(),
        "onset_s": float(ep.onset_s),
        "burn_p": alarms,
        "loglik": loglik,
        **({"frames": frames} if trace else {}),
    }


def _select_classical(validation):
    scores = {}
    for name in CLASSICAL:
        rows = [track_pass(ep, name) for ep in validation]
        scores[name] = rmse(rows)
    return min(scores, key=scores.__getitem__), scores


def pilot(output: Path):
    print("Selecting the blind classical filter on 128 validation orbit groups.", flush=True)
    validation = simulate_blind("val", 128, VALIDATION)
    selected, val_scores = _select_classical(validation)
    pilot_eps = simulate_blind("val", 32, PILOT)
    diagnostics = {}
    examples = []
    blind_rows = []
    for name in ("blind", "rate", "onset", "joint"):
        rows = [
            track_pass(
                ep, selected, oracle=None if name == "blind" else name, trace=name == "blind" and i < 4
            )
            for i, ep in enumerate(pilot_eps)
        ]
        if name == "blind":
            blind_rows = rows
            examples = [
                {"mode": r["mode"], "onset_s": r["onset_s"], "frames": r.pop("frames")} for r in rows[:4]
            ]
        diagnostics[name] = {
            "rmse_m": rmse(rows),
            "rmse_by_mode_m": [rmse(rows, m) for m in range(4)],
        }
        if name != "blind":
            pairs = [
                {"orbit": a["orbit"], "scores": {"blind": a, name: b}}
                for a, b in zip(blind_rows, rows, strict=True)
            ]
            diagnostics[name]["paired_gain"] = gain(pairs, "blind", name)
        write_rows(output / f"pilot-{name}.jsonl", rows)
    revisits = [
        sum(
            s.look.kind == "optical" and s.look.station == ep.bias_station and s.look.time_s > ep.onset_s
            for s in ep.sightings()
        )
        for ep in pilot_eps
        if ep.mode == 3
    ]
    b, j = (diagnostics[k]["rmse_m"] for k in ("blind", "joint"))
    enough_revisits = sum(x >= 3 for x in revisits)
    decision = {
        "orbits": len(revisits),
        "validation_seed": VALIDATION,
        "pilot_seed": PILOT,
        "validation_rmse_m": val_scores,
        "validation_orbit_ids": sorted({int(ep.orbit_id) for ep in validation}),
        "pilot_orbit_ids": sorted({int(ep.orbit_id) for ep in pilot_eps}),
        "selected_classical": selected,
        "diagnostics": diagnostics,
        "joint_gain_pct": 100 * (1 - j / b),
        "drift_passes_with_three_revisits": int(enough_revisits),
        "revisits": [int(x) for x in revisits],
        "proceed": bool(j <= 0.95 * b and enough_revisits >= 24),
    }
    write_json(output / "pilot.json", decision)
    write_json(output / "passes.json", examples)
    print(
        f"Pilot: {selected}; joint diagnostic gain {decision['joint_gain_pct']:.2f}%, "
        f"three revisits in {enough_revisits}/32; proceed to training: {decision['proceed']}",
        flush=True,
    )
    return decision


def development_checks(output, selected):
    """Separate calibration and stress orbits; no main test data are used here."""
    cal = simulate_blind("val", 128, CALIBRATION)
    rows = [track_pass(ep, selected) for ep in cal]
    write_rows(output / "calibration.jsonl", rows)
    calibration = calibrate(rows)
    fixed_cal = calibration
    if selected != "fixed-middle":
        fixed_cal = calibrate([track_pass(ep, "fixed-middle") for ep in cal])
    cases = simulate_blind("val", 32, STRESS)
    controls = {}
    for label, stress, choice, fixed in (
        ("ordinary", None, None, False),
        ("no-radar", "no-radar", None, False),
        ("long-gaps", "long-gaps", None, False),
        ("unseen-drift", "unseen-drift", None, False),
        ("constant-offset", "constant", None, False),
        ("telescope-0", None, 0, False),
        ("telescope-1", None, 1, False),
        ("range", None, 2, False),
        ("constant-rate-control", None, None, True),
    ):
        episodes = cases if stress is None else simulate_blind("val", 32, STRESS, stress=stress)
        model = "fixed-middle" if fixed else selected
        rows = [track_pass(ep, model, choice=choice) for ep in episodes]
        settings = fixed_cal if fixed else calibration
        controls[label] = {**summarize(rows, settings), "calibration": settings}
        write_rows(output / f"control-{label}.jsonl", rows)
    return {
        "calibration": calibration,
        "seed": STRESS,
        "orbits": 32,
        "controls": controls,
    }


def published(models):
    """Score a sighting from a published pass before updating any filter with it."""
    from dataclasses import replace

    from ..examples import load_example
    from ..fit import fit_orbit
    from .replay import _errors, linearize_sightings

    result = {}
    for case in ("radar", "optical"):
        times, observed, site, sigma, aux = load_example(case)
        cut = int(0.85 * len(times))
        params = replace(aux, Mjd_UTC=times[cut - 1])
        fit = fit_orbit(times[:cut], observed[:cut], params=params, site=site, sigma=sigma, max_iterations=30)
        if not fit.converged:
            raise RuntimeError(f"{case} prefix fit failed: {fit.message}")
        tail = linearize_sightings(
            times[cut:],
            observed[cut:],
            reference_state=fit.state,
            params=params,
            site=site,
            sigma=sigma,
            station=2 if case == "radar" else 0,
        )
        predictions = {"prefix-fit": _errors(observed[cut:], np.array([s.residual for s in tail]))}
        for classical in models:
            bank = BlindTracker(fit.state, rates=CLASSICAL[classical])
            errors = []
            for obs in tail:
                mu, _ = bank.predict_measurement(obs.look)
                e = obs.residual - mu
                e[0] = (e[0] + np.pi) % (2 * np.pi) - np.pi
                errors.append(e)
                bank.observe(obs)
            predictions[classical] = _errors(observed[cut:], np.asarray(errors))
        result[case] = {
            "prefix_n": cut,
            "tail_n": len(tail),
            "tail_times_s": [s.look.time_s for s in tail],
            "scores": predictions,
        }
    return result


def run(output: Path):
    """Reproduce the frozen local pilot, its development controls and published-pass replay."""
    from .blind_demo import write_demo

    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    decision = pilot(output)
    selected = decision["selected_classical"]
    checks = development_checks(output, selected)
    write_json(output / "controls.json", checks)
    write_json(output / "published.json", published(dict.fromkeys((selected, "adaptive", "fixed-middle"))))
    write_demo(output / "demo.html", json.loads((output / "passes.json").read_text()))
    write_json(
        output / "run.json",
        {
            "selected_classical": selected,
            "pilot_eligible_for_training": decision["proceed"],
            "neural_models_trained": 0,
            "test_draws_scored": 0,
            "validation_orbits": 128,
            "pilot_orbits": 32,
            "calibration_orbits": 128,
            "stress_orbits": 32,
            "numpy": np.__version__,
        },
    )
    print(f"Blind pilot, controls and replay: {output.resolve()}")
