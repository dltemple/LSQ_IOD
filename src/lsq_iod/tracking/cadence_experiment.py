"""Paired experiment on moving a single paid observation earlier in a blind pass."""

import copy
import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .benchmark import Prediction, score
from .blind_bank import BlindTracker
from .blind_experiment import write_json
from .blind_metrics import calibrate
from .blind_sim import DRIFT_RATES
from .cadence import CHALLENGERS, EARLY_ACTIONS, FIXED, HISTORICAL_ALARM, SIMPLE, simple_action, stations
from .cadence_metrics import pair, pass_cost, summarize
from .cadence_sim import EARLY_TIME_S, simulate_cadence

TRAIN, VALIDATION, CALIBRATION = 810301, 810317, 810329
TESTS, STRESS = (810361, 810379), 810391
HISTORICAL = {"threshold": HISTORICAL_ALARM, "radius_scale": 0.9832452705105241}


@dataclass
class Tape:
    features: np.ndarray
    prefix_burn: np.ndarray
    ordinary_arms: list[str]
    arms: dict[str, list]

    def ordinary(self):
        return [self.arms[arm][i] for i, arm in enumerate(self.ordinary_arms)]

    def labels(self):
        wait = self.ordinary()
        return np.array(
            [
                [
                    pass_cost(row, HISTORICAL["threshold"])
                    - pass_cost(self.arms[arm][i], HISTORICAL["threshold"])
                    for arm in EARLY_ACTIONS
                ]
                for i, row in enumerate(wait)
            ],
            dtype=np.float32,
        )

    def policies(self, models):
        from .cadence_policy import predict_actions

        ordinary = self.ordinary()
        policies = {"ordinary": ordinary, **self.arms}
        decisions = predict_actions(models, self.features)
        for name in ("trigger-other", "trigger-range"):
            decisions[name] = np.array([simple_action(name, p) for p in self.prefix_burn])
        for name, actions in decisions.items():
            policies[name] = [
                ordinary[i] if a == 0 else self.arms[EARLY_ACTIONS[a - 1]][i] for i, a in enumerate(actions)
            ]
        return policies, decisions


def _observe(bank, s):
    ll = bank.observe(s)
    return float(s.look.time_s), float(bank.probabilities[2]), float(ll)


def _free_digest(history):
    h = hashlib.sha256()
    for sight in history:
        for value in (
            (sight.look.time_s, sight.look.station),
            sight.look.H,
            sight.look.sigma,
            sight.residual,
        ):
            h.update(np.asarray(value, dtype="<f8").tobytes())
    return h.hexdigest()


def score_exposure(base, prefix_bank, prefix_events, suffix, paid, digest):
    """Purchase only this reading, observe the routine tail and score the common forecast."""
    bank = copy.deepcopy(prefix_bank)
    events = prefix_events + [_observe(bank, paid)] + [_observe(bank, s) for s in suffix]
    mean, cov = bank.forecast(base.horizon_s)
    scored = score(Prediction(mean, cov, None), base.truth)
    t, p, ll = zip(*events, strict=True)
    return {
        "orbit": int(base.orbit_id),
        "mode": int(base.mode),
        "onset_s": float(base.onset_s),
        "free_digest": digest,
        "times": t,
        "burn_p": p,
        "loglik": ll,
        "paid_s": float(paid.look.time_s),
        "paid_station": int(paid.look.station),
        **{k: scored[k] for k in ("error_m", "mahalanobis2", "radius90_m")},
    }


def measure(episodes):
    """Replay the six physical schedules. All policies share every free measurement."""
    from .cadence_policy import prefix_tokens

    features, prefix_burn, ordinary_arms = [], [], []
    arms: dict[str, list] = {k: [] for k in FIXED}
    for ep in episodes:
        base = ep.base
        prefix = tuple(s for s in base.history if s.look.time_s < EARLY_TIME_S)
        suffix = base.history[len(prefix) :]
        ids = stations(prefix)
        ordinary_arms.append(FIXED[3 + ids.index(base.choice)])
        features.append(
            prefix_tokens(
                base.nominal_state,
                prefix,
                tuple(s.look for s in ep.early),
                tuple(s.look for s in base.outcomes),
                base.choice,
            )
        )
        before = BlindTracker(base.nominal_state, rates=(DRIFT_RATES[1],))
        before_events = [_observe(before, s) for s in prefix]
        prefix_burn.append(before_events[-1][1])
        after = copy.deepcopy(before)
        after_events = before_events + [_observe(after, s) for s in suffix]
        digest = _free_digest(base.history)
        for i, arm in enumerate(FIXED):
            site = ids[i % 3]
            if i < 3:
                row = score_exposure(base, before, before_events, suffix, ep.early[site], digest)
            else:
                row = score_exposure(base, after, after_events, (), base.outcomes[site], digest)
            arms[arm].append(row)
    return Tape(np.stack(features), np.asarray(prefix_burn), ordinary_arms, arms)


def _draw(split, count, seed, *, no_routine_radar=False):
    print(f"Replaying six schedules on {split} draw {seed}: {count} paired orbit groups", flush=True)
    return measure(simulate_cadence(split, count, seed, no_routine_radar=no_routine_radar))


def _log(output, seed, tape, decisions=None, *, suffix=""):
    np.savez_compressed(
        output / f"prefixes-{seed}{suffix}.npz",
        features=tape.features,
        burn_probability=tape.prefix_burn,
        orbit=[row["orbit"] for row in tape.arms["early-other"]],
        mode=[row["mode"] for row in tape.arms["early-other"]],
    )
    path = output / f"orbits-{seed}{suffix}.jsonl.gz"
    with (
        path.open("wb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0, compresslevel=3) as gz,
    ):
        for i, ordinary in enumerate(tape.ordinary_arms):
            payload = {"ordinary": ordinary, "arms": {k: v[i] for k, v in tape.arms.items()}}
            if decisions is not None:
                payload["actions"] = {k: int(v[i]) for k, v in decisions.items()}
            gz.write((json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode())


def _select(scores, candidates):
    base = scores["ordinary"]
    ok = [
        k
        for k in candidates
        if scores[k]["false_alarms"] <= base["false_alarms"] and scores[k]["rmse_m"] <= 1.05 * base["rmse_m"]
    ]
    return min(ok or candidates, key=lambda k: scores[k]["capped_mean_s"]), bool(ok)


def fit_and_lock(output: Path):
    from .cadence_policy import train_policies

    tape = _draw("train", 512, TRAIN)
    _log(output, TRAIN, tape)
    models = train_policies(tape.features, tape.labels(), output)
    del tape
    tape = _draw("val", 256, CALIBRATION)
    rows, decisions = tape.policies(models)
    calibration = {k: calibrate(r) for k, r in rows.items()}
    _log(output, CALIBRATION, tape, decisions)
    del rows, tape
    tape = _draw("val", 128, VALIDATION)
    rows, decisions = tape.policies(models)
    scores = {k: summarize(r, calibration[k]) for k, r in rows.items()}
    _log(output, VALIDATION, tape, decisions)
    winner, qualified = _select(scores, CHALLENGERS)
    simple, simple_qualified = _select(scores, SIMPLE)
    files = sorted(output.glob("*.npz")) + [output / "policy-models.json"]
    lock = {
        "selected": winner,
        "best_simple": simple,
        "validation_qualified": qualified,
        "simple_qualified": simple_qualified,
        "calibration": calibration,
        "validation": scores,
        "train_seed": TRAIN,
        "calibration_seed": CALIBRATION,
        "validation_seed": VALIDATION,
        "train_orbits": 512,
        "calibration_orbits": 256,
        "validation_orbits": 128,
        "model_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    write_json(output / "lock.json", lock)
    print(f"Locked before test: {winner}; best simple challenger {simple}.", flush=True)
    return lock


def _report(tape, lock, models):
    rows, decisions = tape.policies(models)
    cals = lock["calibration"]
    scores = {k: summarize(r, cals[k]) for k, r in rows.items()}

    def contrast(left, right, common=False):
        return pair(
            rows[left],
            rows[right],
            HISTORICAL if common else cals[left],
            HISTORICAL if common else cals[right],
        )

    vs_ordinary = {k: contrast("ordinary", k) for k in rows if k != "ordinary"}
    factors = (
        ("late-repeat", "early-repeat"),
        ("late-other", "early-other"),
        ("late-range", "early-range"),
        ("early-repeat", "early-other"),
        ("late-repeat", "late-other"),
    )
    attribution = {}
    for name in dict.fromkeys(("early-other", lock["selected"], lock["best_simple"])):
        at_ordinary = pair(rows["ordinary"], rows[name], cals["ordinary"], cals["ordinary"])
        attribution[name] = {
            "at_ordinary_threshold": at_ordinary,
            "threshold_contribution_s": vs_ordinary[name]["saving_s"] - at_ordinary["saving_s"],
        }
    return {
        "scores": scores,
        "vs_ordinary": vs_ordinary,
        "factorial": {f"{a}_to_{b}": contrast(a, b) for a, b in factors},
        "common_threshold_factorial": {f"{a}_to_{b}": contrast(a, b, True) for a, b in factors},
        "threshold_attribution": attribution,
        "vs_best_simple": {k: contrast(lock["best_simple"], k) for k in ("gru", "transformer")},
        "common_threshold": {k: contrast("ordinary", k, True) for k in rows if k != "ordinary"},
        "action_counts": {k: np.bincount(v, minlength=4).tolist() for k, v in decisions.items()},
    }, decisions


def score_locked(output: Path, model_dir: Path):
    from .cadence_policy import load_policies

    lock_path = model_dir / "lock.json"
    lock = json.loads(lock_path.read_text())
    for name, digest in lock["model_sha256"].items():
        if hashlib.sha256((model_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"checkpoint does not match the validation lock: {name}")
    models = load_policies(model_dir)
    selected = lock["selected"]
    result = {
        "lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "selected": selected,
        "best_simple": lock["best_simple"],
        "tests": {},
    }
    for seed in TESTS:
        tape = _draw("test", 512, seed)
        study, actions = _report(tape, lock, models)
        result["tests"][str(seed)] = study
        _log(output, seed, tape, actions)
        print(f"Test {seed}: {selected} saved {study['vs_ordinary'][selected]['saving_s']:.2f} s", flush=True)
    confirmed = lock["validation_qualified"] and all(
        study["vs_ordinary"][selected]["passed"]
        and (selected not in ("gru", "transformer") or study["vs_best_simple"][selected]["beats_simple"])
        for study in result["tests"].values()
    )
    result.update(promoted=confirmed, default_policy=selected if confirmed else "ordinary")
    write_json(output / "results.json", result)
    stress = {}
    for missing in (False, True):
        tape = _draw("val", 64, STRESS, no_routine_radar=missing)
        study, actions = _report(tape, lock, models)
        name = "without-routine-radar" if missing else "all-routine"
        stress[name] = study
        _log(output, STRESS, tape, actions, suffix="-" + name)
        if not missing:
            # The first development burn is chosen by construction, irrespective of its outcome.
            ordinary = tape.ordinary()[2]
            example = {
                "orbit": ordinary["orbit"],
                "mode": ordinary["mode"],
                "onset_s": ordinary["onset_s"],
                "historical_threshold": HISTORICAL["threshold"],
                "thresholds": {k: lock["calibration"][k]["threshold"] for k in ("ordinary", "early-other")},
                "ordinary": ordinary,
                "early_other": tape.arms["early-other"][2],
            }
            write_json(output / "example.json", example)
    write_json(output / "stress.json", stress)
    return result


def run(output: Path, *, models=None):
    from .cadence_demo import write_demo

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if models is None:
        fit_and_lock(output)
    result = score_locked(output, output if models is None else models)
    write_demo(output / "demo.html", json.loads((output / "example.json").read_text()))
    print(f"Cadence default: {result['default_policy']}. Results: {output.resolve()}")
    return result
