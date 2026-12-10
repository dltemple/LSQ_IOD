"""One-revolution blackout: learn residual forcing, integrate the orbit, then score it."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .residual_models import (
    CLASSICAL,
    SEEDS,
    classical_profiles,
    fit_recurrent,
    fit_ridges,
    gru_profiles,
    load_recurrent,
)
from .residual_sim import BINS, REGIMES, forecast, simulate, tokens

TRAIN, VAL, CAL, TESTS, STRESS = 860101, 860123, 860137, (860173, 860189), 860229
METHODS = (*CLASSICAL, "gru")


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _frame(states):
    r, v = states[:, :3], states[:, 3:]
    radial = r / np.linalg.norm(r, axis=1, keepdims=True)
    normal = np.cross(r, v)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.stack((radial, np.cross(normal, radial), normal), axis=1)


def _predict(fixes, periods, ridge, networks, methods):
    x = tokens(fixes, periods)
    origins = fixes[:, -1]
    profiles = {}
    positions = {}
    gravity_terminal = forecast(origins, periods, np.zeros((len(origins), BINS)))
    frame = _frame(gravity_terminal)
    for name in methods:
        profile = gru_profiles(x, networks) if name == "gru" else classical_profiles(x, name, ridge)
        predicted = gravity_terminal if name == "gravity" else forecast(origins, periods, profile)
        profiles[name] = profile
        positions[name] = predicted[:, :3]
    return positions, profiles, frame


def _runs(arcs, ridge, networks, *, methods=METHODS):
    positions, profiles, frame = _predict(arcs.fixes, arcs.periods, ridge, networks, methods)
    errors = {k: np.einsum("nij,nj->ni", frame, v - arcs.target_position) for k, v in positions.items()}
    return positions, profiles, errors


def _rms(errors):
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))


def _calibrate(errors):
    cut = len(errors) // 2
    fit, scores = errors[:cut], errors[cut:]
    shape = fit.T @ fit / len(fit)
    shape = 0.98 * shape + 0.02 * np.diag(np.diag(shape))
    distances = np.einsum("ni,ij,nj->n", scores, np.linalg.inv(shape), scores)
    rank = min(len(scores), int(np.ceil(0.9 * (len(scores) + 1))))
    return {
        "rtn_second_moment_m2": shape.tolist(),
        "mahalanobis2_cut": float(np.sort(distances)[rank - 1]),
        "shape_n": len(fit),
        "quantile_n": len(scores),
        "quantile_rank": rank,
    }


def _scores(errors, cal, regime):
    shape = np.asarray(cal["rtn_second_moment_m2"])
    q = cal["mahalanobis2_cut"]
    inside = np.einsum("ni,ij,nj->n", errors, np.linalg.inv(shape), errors) <= q
    radius = float(np.sqrt(q) * np.exp(np.linalg.slogdet(shape)[1] / 6))

    def scope(mask):
        return {
            "n": int(mask.sum()),
            "rmse_m": _rms(errors[mask]),
            "covered": int(inside[mask].sum()),
            "coverage90": float(inside[mask].mean()),
            "radius90_m": radius,
        }

    result = scope(np.full(len(errors), True))
    if regime is not None:
        return {**result, "by_regime": {k: scope(regime == i) for i, k in enumerate(REGIMES)}}
    return result


def _compare(a, b, score_a, score_b):
    loss_a = np.sum(a * a, axis=1)
    loss_b = np.sum(b * b, axis=1)
    take = np.random.default_rng(860211).integers(0, len(a), (2000, len(a)))
    boot = 100 * (1 - np.sqrt(loss_b[take].mean(1) / loss_a[take].mean(1)))
    gain = 100 * (1 - np.sqrt(loss_b.mean() / loss_a.mean()))
    ci = np.percentile(boot, [2.5, 97.5]).tolist()
    checks = {
        "ten_percent_rmse": score_b["rmse_m"] <= 0.9 * score_a["rmse_m"],
        "positive_paired_interval": ci[0] > 0,
        "coverage_at_least_85pct": score_b["coverage90"] >= 0.85,
        "radius_within_10pct": score_b["radius90_m"] <= 1.1 * score_a["radius90_m"],
    }
    return {"gain_pct": float(gain), "paired95_pct": ci, "criteria": checks, "passed": all(checks.values())}


def _raw(path, arcs, positions, profiles, errors, stress=None):
    methods = list(positions)
    np.savez_compressed(
        path,
        orbit_id=arcs.orbit_id,
        regime=arcs.regime,
        generating_family=np.asarray(REGIMES)[arcs.regime]
        if stress is None
        else np.full(len(arcs.regime), stress),
        period_s=arcs.periods,
        observed_fixes=arcs.fixes,
        true_terminal=arcs.target_position,
        true_mean_forces=arcs.force_targets,
        methods=np.array(methods),
        forecast_m=np.stack([positions[k] for k in methods], axis=1),
        forecast_forces=np.stack([profiles[k] for k in methods], axis=1),
        rtn_error_m=np.stack([errors[k] for k in methods], axis=1),
    )


def fit_and_lock(output: Path):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"select an empty fit directory: {output}")
    print("Fitting residual dynamics on 768 complete synthetic navigation arcs.", flush=True)
    train = simulate("train", 768, TRAIN)
    np.savez_compressed(
        output / "training.npz",
        orbit_id=train.orbit_id,
        observed_fixes=train.fixes,
        period_s=train.periods,
        targets=train.force_targets,
    )
    ridge = fit_ridges(train, output)
    models = fit_recurrent(train, output)
    val = simulate("val", 192, VAL)
    positions, profiles, errors = _runs(val, ridge, models)
    _raw(output / "validation.npz", val, positions, profiles, errors)
    val_rmse = {k: _rms(e) for k, e in errors.items()}
    selected = min(CLASSICAL, key=val_rmse.__getitem__)
    cal = simulate("val", 256, CAL)
    positions, profiles, errors = _runs(cal, ridge, models)
    _raw(output / "calibration.npz", cal, positions, profiles, errors)
    calibration = {k: _calibrate(v) for k, v in errors.items()}
    lock = {
        "selected_classical": selected,
        "validation_rmse_m": val_rmse,
        "calibration": calibration,
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [output / "linear.npz", *[output / f"force-gru-{s}.npz" for s in SEEDS]]
        },
        "training": {"orbits": 768, "seed": TRAIN, "fit_seeds": list(SEEDS), "epochs": 40},
        "validation": {"orbits": 192, "seed": VAL},
        "calibration_draw": {"orbits": 256, "seed": CAL},
    }
    _write(output / "lock.json", lock)
    print(
        f"Frozen comparator: {selected} ({val_rmse[selected]:.2f} m); GRU {val_rmse['gru']:.2f} m on validation.",
        flush=True,
    )
    return lock


def _load(folder, *, neural=True):
    folder = Path(folder)
    lock = json.loads((folder / "lock.json").read_text())
    for name, digest in lock["files"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} does not match the locked training artifact")
    with np.load(folder / "linear.npz", allow_pickle=False) as values:
        ridge = {k: values[k].copy() for k in values}
    return lock, ridge, load_recurrent(folder) if neural else []


def predict_from_fixes(fixes, period_s, reference):
    """Forecast a batch using gravity, the locked classical estimator and the GRU.

    Each row has 49 past inertial position/velocity fixes (m, m/s) at period/24
    spacing, ending at cutoff. Returns a model-name -> (batch, 3) position
    in the same inertial frame one period later. No future data is accepted.
    """
    obs = np.asarray(fixes, dtype=float)
    periods = np.asarray(period_s, dtype=float)
    if obs.ndim != 3 or obs.shape[1:] != (49, 6) or periods.shape != (len(obs),):
        raise ValueError("provide (batch,49,6) fixes and a period in seconds per orbit")
    if not np.isfinite(obs).all() or not np.isfinite(periods).all() or np.any(periods <= 0):
        raise ValueError("fixes and periods must be finite; periods must be positive")
    lock, ridge, networks = _load(reference)
    methods = tuple(dict.fromkeys(("gravity", lock["selected_classical"], "gru")))
    positions, _, _ = _predict(obs, periods, ridge, networks, methods)
    return positions


def mechanism(output, models):
    """Post-primary development check: shuffle orbit profiles, flatten them, or supply true bin means."""
    a = simulate("val", 96, 860241)
    _, _, nets = _load(models)
    learned = gru_profiles(tokens(a.fixes, a.periods), nets)
    profiles = {
        "own_profile": learned,
        "own_mean": np.repeat(learned.mean(axis=1, keepdims=True), BINS, axis=1),
        "other_orbit": np.roll(learned, 1, axis=0),
        "true_bin_means": a.force_targets,
    }
    out = {}
    for key, profile in profiles.items():
        position = forecast(a.fixes[:, -1], a.periods, profile)[:, :3]
        error = position - a.target_position
        out[key] = {
            "rmse_m": _rms(error),
            "by_regime_rmse_m": {name: _rms(error[a.regime == i]) for i, name in enumerate(REGIMES)},
        }
    result = {"development_seed": 860241, "orbits": 96, "diagnostics": out}
    _write(Path(output) / "mechanism.json", result)
    return result


def score_locked(output: Path, models: Path):
    output, models = Path(output), Path(models)
    lock, ridge, nets = _load(models)
    selected = lock["selected_classical"]
    result = {
        "selected_classical": selected,
        "lock_sha256": hashlib.sha256((models / "lock.json").read_bytes()).hexdigest(),
        "tests": {},
    }

    def evaluate(arcs, tag, methods, stress=None):
        pos, p, errs = _runs(arcs, ridge, nets, methods=methods)
        _raw(output / f"orbits-{tag}.npz", arcs, pos, p, errs, stress)
        scores = {
            k: _scores(v, lock["calibration"][k], arcs.regime if stress is None else None)
            for k, v in errs.items()
        }
        return {
            "scores": scores,
            "comparison": _compare(errs[selected], errs["gru"], scores[selected], scores["gru"]),
        }

    for seed in TESTS:
        study = evaluate(simulate("test", 384, seed), seed, METHODS)
        result["tests"][str(seed)] = study
        print(
            f"Residual test {seed}: GRU {study['scores']['gru']['rmse_m']:.2f} m, "
            f"{selected} {study['scores'][selected]['rmse_m']:.2f} m",
            flush=True,
        )
    promoted = all(row["comparison"]["passed"] for row in result["tests"].values())
    result.update(promoted=promoted, default_model="gru" if promoted else selected)
    _write(output / "results.json", result)
    stress = {}
    for name in ("zero", "constant", "unexpected"):
        stress[name] = evaluate(
            simulate("val", 96, STRESS, stress=name),
            f"stress-{name}",
            list(dict.fromkeys(("gravity", "constant-2", selected, "gru"))),
            stress=name,
        )
    _write(output / "stress.json", stress)
    mechanism(output, models)
    return result


@dataclass(frozen=True)
class ResidualForecast:
    position_m: np.ndarray
    drag_profile_um_s2: np.ndarray
    region90_m2: np.ndarray


class ResidualForecaster:
    """One-revolution prediction from 49 Cartesian fixes with no state reset to truth."""

    def __init__(self, reference, model=None, *, disturbance=None):
        reference = Path(reference)
        self.model = model or json.loads((reference / "results.json").read_text())["default_model"]
        if self.model not in METHODS:
            raise ValueError("unrecognized residual forecast model")
        self.lock, self.ridge, self.nets = _load(reference, neural=self.model == "gru")
        self.calibration = self.lock["calibration"][self.model]
        if disturbance is not None:
            folder = Path(disturbance)
            settings = folder / "envelope-lock.json"
            lock = json.loads(settings.read_text())
            verdict = json.loads((folder / "envelope-results.json").read_text())
            if lock["point_lock_sha256"] != hashlib.sha256(
                (reference / "lock.json").read_bytes()
            ).hexdigest() or (
                verdict["envelope_lock_sha256"] != hashlib.sha256(settings.read_bytes()).hexdigest()
            ):
                raise ValueError("the disturbance settings do not match these point models and results")
            choice = verdict["preferred_when_disturbances_plausible"].get(self.model)
            if choice is None:
                raise ValueError(f"no tested disturbance envelope qualified for {self.model}")
            self.calibration = lock["regions"][self.model][choice]

    def forecast(self, fixes, period_s):
        obs = np.asarray(fixes, dtype=float)[None]
        period = np.asarray([period_s], dtype=float)
        positions, profiles, frames = _predict(obs, period, self.ridge, self.nets, [self.model])
        frame = frames[0]
        cal = self.calibration
        region = frame.T @ np.asarray(cal["rtn_second_moment_m2"]) @ frame * cal["mahalanobis2_cut"]
        return ResidualForecast(positions[self.model][0], profiles[self.model][0], region)


def run(output: Path, *, models=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"select an empty output directory: {output}")
    if models is None:
        fit_and_lock(output)
    return score_locked(output, output if models is None else models)
