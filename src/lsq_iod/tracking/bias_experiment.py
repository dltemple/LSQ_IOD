"""Run the station-bias experiment with common observations and frozen decision rules."""

import json
from pathlib import Path

import numpy as np

from . import bias_bank
from .benchmark import Prediction, _learned_probabilities, score
from .bias_metrics import decision, model_scores, radius_scales, spread_scores
from .filters import linear_forecast
from .sim import simulate_bias


def _prefix(ep):
    bank = bias_bank.start()
    tokens = []
    for i, s in enumerate(ep.history):
        alerted = i == ep.surprise
        tokens.append(bias_bank.token(bank, s, surprise=alerted))
        bank = bias_bank.step(bank, s, surprise=alerted)
    return bank, tokens


def training_data(episodes):
    seq, labels = [], []
    for ep in episodes:
        bank, tokens = _prefix(ep)
        for obs in ep.outcomes:
            seq.append(np.stack([*tokens, bias_bank.token(bank, obs)]))
            labels.append(ep.mode)
    return np.stack(seq), np.asarray(labels)


def evaluate(episodes, gates):
    records = []
    for ep in episodes:
        bank, tokens = _prefix(ep)
        # Select a look using only public geometry and past readings. Every method
        # receives precisely the same realized observation.
        action = bias_bank.choose(bank, ep.offers, ep.forecast_map)
        obs = ep.outcomes[action]
        x = np.asarray([*tokens, bias_bank.token(bank, obs)])[None]
        bank = bias_bank.step(bank, obs)
        probabilities = {
            "bank": bias_bank.class_weights(bank),
            **{k: v[0, -1] for k, v in _learned_probabilities(gates, x).items()},
        }
        scores = {}
        for name, w in probabilities.items():
            mean, cov = linear_forecast(ep.forecast_map, *bias_bank.components(bank, w))
            scores[name] = score(Prediction(mean, cov, w), ep.truth)
        records.append({"orbit": ep.orbit_id, "mode": ep.mode, "choice": action, "scores": scores})
    return records


def spread_evaluate(episodes, *, original=False):
    """Change only forecast propagation. The filter, probabilities and look stay fixed."""
    from .filters import advance_bank, start_bank
    from .nonlinear import nonlinear_forecast
    from .planner import choose_look

    records = []
    for ep in episodes:
        if original:
            b = start_bank()
            for i, obs in enumerate(ep.history):
                b = advance_bank(b, obs, surprise=i == ep.surprise)
            a = choose_look(b.means, b.covs, b.weights, ep.offers, ep.forecast_map)
            b = advance_bank(b, ep.outcomes[a])
            mixture = b.weights, b.means, b.covs
        else:
            tracker = bias_bank.PersistentBiasTracker()
            for i, sighting in enumerate(ep.history):
                tracker.observe(sighting, surprise=i == ep.surprise)
            a = tracker.choose(ep.offers, ep.forecast_map)
            tracker.observe(ep.outcomes[a])
            mixture = bias_bank.components(tracker.bank)
        forward = {
            "linear": linear_forecast(ep.forecast_map, *mixture),
            "nonlinear": nonlinear_forecast(ep.nominal_state, ep.horizon_s, *mixture),
        }
        scores = {name: score(Prediction(mean, cov, None), ep.truth) for name, (mean, cov) in forward.items()}
        records.append({"orbit": ep.orbit_id, "mode": ep.mode, "choice": a, "scores": scores})
    return records


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _episodes(path, rows):
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, allow_nan=False) + "\n")


def run(
    output: Path, *, models: Path | None = None, train_orbits=512, val_orbits=128, test_orbits=256, epochs=24
):
    import torch

    from .learned import load_gate, save_gate, train_gate
    from .sim import simulate

    torch.set_num_threads(1)
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    train_seed = 48217
    if models is None:
        val = simulate_bias("val", val_orbits, train_seed)
        x, y = training_data(simulate_bias("train", train_orbits, train_seed))
        vx, vy = training_data(val)
        gates = {}
        for name in ("gru", "transformer"):
            print(f"Training {name} on {train_orbits} orbits", flush=True)
            g = train_gate(name, x, y, vx, vy, seed=train_seed, epochs=epochs, classes=4)
            save_gate(g, output / f"{name}.npz")
            gates[name] = g
        validation = evaluate(val, gates)
        validation_scores = {k: model_scores(validation, k) for k in ("bank", *gates)}
        selected = min(gates, key=lambda k: validation_scores[k]["rmse_m"])
        setup = {
            "train_seed": train_seed,
            "train_orbits": train_orbits,
            "validation_orbits": val_orbits,
            "epochs": epochs,
            "numpy": np.__version__,
            "torch": str(torch.__version__),
            "selected": selected,
            "validation_scores": validation_scores,
            "gates": {
                k: {"best_epoch": g.best_epoch, "validation_prefix_nll": g.val_nll} for k, g in gates.items()
            },
        }
        _json(output / "run.json", setup)
    else:
        setup = json.loads((models / "run.json").read_text())
        val_orbits = setup["validation_orbits"]  # Replay the frozen calibration size.
        selected = setup["selected"]
        gates = {k: load_gate(models / f"{k}.npz") for k in ("gru", "transformer")}
    studies = {}
    for seed in (83017, 94031):
        rows = evaluate(simulate_bias("test", test_orbits, seed), gates)
        studies[str(seed)] = decision(rows, selected)
        _episodes(output / f"comparison-{seed}.jsonl", rows)
    promoted = all(study["passed"] for study in studies.values())
    result = {
        "setup": setup,
        "test_orbits_per_draw": test_orbits,
        "comparison": studies,
        "promoted": promoted,
    }
    _json(output / "results.json", result)
    print(f"Validation-selected {selected}; promotion criteria met on both draws: {promoted}", flush=True)
    if not promoted:
        result["uncertainty"] = {}
        for family, simulate_fn in (("persistent", simulate_bias), ("original", simulate)):
            original = family == "original"
            calibration = spread_evaluate(simulate_fn("val", val_orbits, 48218), original=original)
            scales = radius_scales(calibration)
            family_results = {}
            for seed in (218903, 318907):
                rows = spread_evaluate(simulate_fn("test", test_orbits, seed), original=original)
                family_results[str(seed)] = spread_scores(rows, scales)
                _episodes(output / f"uncertainty-{family}-{seed}.jsonl", rows)
            result["uncertainty"][family] = {
                "calibration_orbits": val_orbits,
                "calibration_seed": 48218,
                "draws": family_results,
            }
        _json(output / "results.json", result)
    return result
