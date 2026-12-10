"""Secondary fixed-sensor audit. Reproduce with the checked-in checkpoints; no fitting."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from lsq_iod.tracking import bias_bank
from lsq_iod.tracking.bias_experiment import _prefix
from lsq_iod.tracking.filters import advance_bank, forecast, linear_forecast, start_bank
from lsq_iod.tracking.learned import gate_weights, load_gate
from lsq_iod.tracking.sim import OFFER_NAMES, simulate_bias

REFERENCE = Path(__file__).resolve().parent / "reference"


def run():
    torch.set_num_threads(1)
    gates = {k: load_gate(REFERENCE / f"{k}.npz") for k in ("gru", "transformer")}
    rows = {}
    for ep in simulate_bias("test", 256, 475211):
        bank, tokens = _prefix(ep)
        # Fold persistent-bias mass into the transient branch. The legacy model
        # then has the same total nonburn and burn priors as the upgraded bank.
        legacy = replace(start_bank(), log_weights=np.log([0.25, 0.50, 0.25]))
        for i, s in enumerate(ep.history):
            legacy = advance_bank(legacy, s, surprise=i == ep.surprise)
        for name, obs in zip(OFFER_NAMES, ep.outcomes, strict=True):
            x = np.asarray([*tokens, bias_bank.token(bank, obs)])[None]
            final = bias_bank.step(bank, obs)
            weights = {
                "bank": bias_bank.class_weights(final),
                **{k: gate_weights(g, x)[0, -1] for k, g in gates.items()},
            }
            predictions = {
                k: (linear_forecast(ep.forecast_map, *bias_bank.components(final, w))[0], w[2])
                for k, w in weights.items()
            }
            old = advance_bank(legacy, obs)
            predictions["transient_only"] = (forecast(old, ep.forecast_map)[0], old.weights[2])
            for k, (pos, burn) in predictions.items():
                rows.setdefault((name, k), []).append((ep.mode, np.linalg.norm(pos - ep.truth), float(burn)))
    scores = {}
    for (name, k), values in rows.items():
        mode, err, burn = np.array(values).T
        p = mode == 3
        scores.setdefault(name, {})[k] = {
            "rmse_m": float(np.sqrt(np.mean(err**2))),
            "false_alarms": int(((burn >= 0.5) & (mode != 2)).sum()),
            "persistent_rmse_m": float(np.sqrt(np.mean(err[p] ** 2))),
            "persistent_as_burn": int((burn[p] >= 0.5).sum()),
        }
    return {"seed": 475211, "independent_orbits": 256, "episodes": 1024, "scores": scores}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
