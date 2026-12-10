"""One-period RTN corrections to the same fitted physical forecast."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .blind_experiment import write_json
from .residual_models import _cpu_thread

SEEDS = (20191, 20192, 20193)
PENALTIES = (1.0, 0.1, 0.01, 0.001)
BINS = 12
WEIGHTS = "transfer-weights.npz"


def _features(x, channels=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or x.shape[1] != BINS or not x.shape[2] or channels not in (None, x.shape[2]):
        raise ValueError("features must have shape (origins, 12, features) with the fitted channel count")
    if not np.isfinite(x).all():
        raise ValueError("features must be finite")
    return x


def _targets(y, n):
    y = np.asarray(y, dtype=float)
    if n == 0 or y.shape != (n, 3) or not np.isfinite(y).all():
        raise ValueError("each training or validation origin needs a finite three-component RTN target")
    return y


def _standardize(x, weights):
    return np.clip((x - weights["center"]) / weights["scale"], -6, 6)


def _flatten(x):
    return x.reshape(len(x), BINS * x.shape[-1]) / np.sqrt(BINS)


def _cap(v, limit):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v * np.divide(limit, norm, out=np.ones_like(norm), where=norm > limit)


def _rms(predicted, actual):
    return float(np.sqrt(np.sum((predicted - actual) ** 2, axis=1).mean()))


@_cpu_thread()
def _train_grus(x, y):
    import torch
    from torch import nn

    tape = torch.as_tensor(x, dtype=torch.float32, device="cpu")
    target = torch.as_tensor(y, dtype=torch.float32, device="cpu")
    networks = []
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            encoder = nn.GRU(x.shape[-1], 16, batch_first=True, device="cpu", dtype=torch.float32)
            head = nn.Linear(16 + x.shape[-1], 3, device="cpu", dtype=torch.float32)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            params = [*encoder.parameters(), *head.parameters()]
            optimizer = torch.optim.AdamW(params, lr=0.003, weight_decay=0.01)
            order = torch.Generator().manual_seed(seed)
            for _ in range(48):
                for i in torch.randperm(len(x), generator=order).split(48):
                    optimizer.zero_grad(set_to_none=True)
                    batch = tape[i]
                    _, h = encoder(batch)
                    prediction = head(torch.cat((h[0], batch.mean(1)), 1))
                    (prediction - target[i]).square().mean().backward()
                    nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
            networks.append({**encoder.state_dict(), **head.state_dict()})
    return {k: np.stack([model[k].numpy() for model in networks]) for k in networks[0]}


def _gru(x, weights):
    """PyTorch GRU gate order is reset, update, new; the reset gate follows the hidden affine."""
    tape = x.astype(np.float32)
    avg = tape.mean(1)
    predictions = []
    for i in range(len(SEEDS)):
        input_gates = tape @ weights["weight_ih_l0"][i].T + weights["bias_ih_l0"][i]
        hidden = np.zeros((len(x), weights["weight_hh_l0"].shape[-1]), dtype=np.float32)
        for step in input_gates.transpose(1, 0, 2):
            ir, iz, inn = np.split(step, 3, axis=1)
            hr, hz, hn = np.split(hidden @ weights["weight_hh_l0"][i].T + weights["bias_hh_l0"][i], 3, axis=1)
            new = np.tanh(inn + expit(ir + hr) * hn)
            hidden = new + expit(iz + hz) * (hidden - new)
        readout = np.concatenate((hidden, avg), axis=1) @ weights["weight"][i].T + weights["bias"][i]
        predictions.append(readout)
    return weights["target_mean"] + weights["target_scale"] * np.mean(predictions, axis=0, dtype=float)


def _corrections(x, weights):
    return {
        "physics": np.zeros((len(x), 3)),
        "mean": np.broadcast_to(weights["target_mean"], (len(x), 3)).copy(),
        "ridge": _cap(
            weights["target_mean"] + (_flatten(x) - weights["design_mean"]) @ weights["ridge"],
            weights["limit_m"],
        ),
        "gru": _cap(_gru(x, weights), weights["limit_m"]),
    }


def fit(x, y, val_x, val_y, output: Path) -> dict:
    """Fit on training orbits; use validation only for ridge penalty and model selection."""
    x = _features(x)
    val_x = _features(val_x, x.shape[2])
    y, val_y = _targets(y, len(x)), _targets(val_y, len(val_x))
    output = Path(output)
    weight_path, record_path = output / WEIGHTS, output / "learners.json"
    if weight_path.exists() or record_path.exists():
        raise ValueError("choose an output without an existing learner lock")
    mean = y.mean(0)
    weights = {
        "center": x.mean((0, 1)),
        "scale": np.maximum(x.std((0, 1)), 1e-8),
        "target_mean": mean,
        "target_scale": np.maximum(np.sqrt(np.mean((y - mean) ** 2)), 1e-8),
        "limit_m": np.quantile(np.linalg.norm(y, axis=1), 0.95),
    }
    train, validation = _standardize(x, weights), _standardize(val_x, weights)
    design = _flatten(train)
    weights["design_mean"] = design.mean(0)
    design -= weights["design_mean"]
    vd = _flatten(validation) - weights["design_mean"]
    gram, cross = design.T @ design, design.T @ (y - mean)
    coefficients, scores = {}, {}
    for penalty in PENALTIES:
        beta = np.linalg.solve(gram + len(y) * penalty * np.eye(len(gram)), cross)
        coefficients[penalty] = beta
        scores[penalty] = _rms(_cap(mean + vd @ beta, weights["limit_m"]), val_y)
    best = min(PENALTIES, key=lambda p: scores[p])
    weights["ridge"] = coefficients[best]
    weights.update(_train_grus(train, (y - mean) / weights["target_scale"]))
    rms = {k: _rms(v, val_y) for k, v in _corrections(validation, weights).items()}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(weight_path, **weights)
    lock = {
        "selected": min(rms, key=lambda name: rms[name]),
        "validation_rmse_m": rms,
        "ridge_penalty": best,
        "ridge_validation_rmse_m": {str(k): v for k, v in scores.items()},
        "correction_cap_m": float(weights["limit_m"]),
        "training_origins": len(y),
        "validation_origins": len(val_y),
        "channels": x.shape[2],
        "gru_seeds": list(SEEDS),
        "weights_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
    }
    write_json(record_path, lock)
    return lock


def predict(x, lock_dir: Path) -> dict[str, np.ndarray]:
    """Return every model's RTN displacement in metres without importing PyTorch."""
    folder = Path(lock_dir)
    lock = json.loads((folder / "learners.json").read_text())
    x = _features(x, lock["channels"])
    path = folder / WEIGHTS
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock["weights_sha256"]:
        raise ValueError("transfer weights do not match the learner lock")
    with np.load(path, allow_pickle=False) as f:
        weights = dict(f)
    return _corrections(_standardize(x, weights), weights)
