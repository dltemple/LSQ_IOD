"""Out-of-domain check of frozen synthetic force models on historical navigation fixes."""

import json
from pathlib import Path

import numpy as np

from .blind_experiment import write_json
from .residual_experiment import predict_from_fixes
from .sentinel import Archive
from .sentinel_physics import initial_state


def _previous_fix(archive, t):
    selection = (archive.times <= t) & (archive.times >= t - 300.0001)
    times = archive.times[selection]
    if times.size < 6 or t - times[-1] > 60 or np.max(np.diff(times)) > 90:
        raise ValueError("insufficient one-sided local support")
    # Fit at the requested timestamp using the preceding fixes only.
    return initial_state(times, archive.positions[selection], t)


def transfer(output: Path, data_dir: Path, models: Path):
    archive = Archive(data_dir)
    origins = json.loads((output / "test-origins.json").read_text())
    fixes, periods, targets, ids, excluded = [], [], [], [], []
    for origin in origins:
        if "models" not in origin or "revolution" not in next(iter(origin["models"].values()))["errors"]:
            continue
        t, p = origin["origin_s"], origin["period_s"]
        try:
            past = np.array([_previous_fix(archive, u) for u in np.linspace(t - 2 * p, t, 49)])
        except ValueError:
            excluded.append(t)
            continue
        ids.append(t)
        periods.append(p)
        fixes.append(past)
        targets.append(archive.reference([t + p])[0, :3])
    positions = predict_from_fixes(np.stack(fixes), np.asarray(periods), models)
    errors = {k: np.linalg.norm(v - np.asarray(targets), axis=1) for k, v in positions.items()}
    result = {
        "origins": len(ids),
        "excluded_origin_s": excluded,
        "rmse_m": {k: float(np.sqrt(np.mean(v * v))) for k, v in errors.items()},
        "per_origin": [
            {"origin_s": t, "errors_m": {k: float(v[i]) for k, v in errors.items()}}
            for i, t in enumerate(ids)
        ],
    }
    write_json(output / "transfer.json", result)
    print("Frozen force models on historical navigation fixes:", result["rmse_m"], flush=True)
    return result
