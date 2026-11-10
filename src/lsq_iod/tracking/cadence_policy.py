"""Choose one observation from public sightings and offered geometry."""

import json
from pathlib import Path

import numpy as np

from .blind_bank import BlindTracker
from .cadence import validate_offers
from .filters import _sensor

ACTION_NAMES = ("wait", "early-repeat", "early-other", "early-range")
SEEDS = (173, 317, 563)
ARCHITECTURES = ("gru", "transformer")
_EPOCHS = 24
_COST_SCALE = 120.0


def _offer_features(tracker, look):
    """Public precision and predicted dispersion within and between the possible causes."""
    weights, means, covs = tracker.measurement_components(look)
    means = means / look.sigma
    delta = means - weights @ means
    within = np.einsum("k,kij->ij", weights, covs) / np.outer(look.sigma, look.sigma)
    between = (delta.T * weights) @ delta
    return [
        np.log(look.sigma).mean(),
        np.log(np.trace(within) / len(look.sigma)),
        np.log1p(max(0.0, np.trace(np.linalg.solve(within, between)))),
    ]


def prefix_tokens(nominal_state, history_prefix, early_looks, late_looks, ordinary_choice) -> np.ndarray:
    """Encode acquired readings and a final appointment token; no candidate residual is an input.

    Offers are in physical station order 0, 1, 2. Batch histories of equal length together.
    A pass without routine radar has fewer tokens; neither encoder needs padding across separate batches.
    """
    history = tuple(history_prefix)
    early, late = tuple(early_looks), tuple(late_looks)
    repeat, _, _ = validate_offers(history, early, late, ordinary_choice)
    appointment = early[0].time_s
    anchor = next(s.look.station for s in history if s.look.kind == "optical")
    fallback = late[ordinary_choice]
    tracker = BlindTracker(nominal_state)
    tokens = []
    last = 0.0
    for obs in history:
        look = obs.look
        channels = list(_sensor(look))
        prior, cov = tracker.predict_measurement(look)
        innovation = np.zeros(3)
        scale = np.zeros(3)
        sd = np.sqrt(np.diag(cov))
        innovation[channels] = np.arcsinh((obs.residual - prior) / sd)
        scale[channels] = np.log(sd / look.sigma)
        tracker.observe(obs)
        tokens.append(
            np.r_[
                look.time_s / 90,
                (look.time_s - last) / 24,
                0,
                look.station == anchor,
                look.station == 1 - anchor,
                look.kind == "radar",
                innovation,
                scale,
                tracker.probabilities,
                np.zeros(15),
            ]
        )
        last = look.time_s
    ordered = (fallback, early[repeat], early[1 - repeat], early[2])
    tokens.append(
        np.r_[
            appointment / 90,
            (appointment - last) / 24,
            1,
            repeat == anchor,
            repeat != anchor,
            0,
            np.zeros(6),
            tracker.probabilities,
            [fallback.station == site for site in (repeat, 1 - repeat, 2)],
            np.concatenate([_offer_features(tracker, look) for look in ordered]),
        ]
    )
    return np.asarray(tokens, dtype=np.float32)


def train_policies(x, y, output: Path):
    """Fit action advantages in units of 120 s; waiting has fixed zero advantage."""
    import torch

    from .learned import Gate, _observations

    x = _observations(x)
    y = np.asarray(y, dtype=np.float32)
    if y.shape != (len(x), 3) or not np.isfinite(y).all():
        raise ValueError("expected three finite counterfactual time savings per prefix")
    targets = torch.from_numpy(y / _COST_SCALE)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    models = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for arch in ARCHITECTURES:
            ensemble = []
            for seed in SEEDS:
                with torch.random.fork_rng(devices=[]):
                    torch.default_generator.manual_seed(seed)
                    model = Gate(arch, x.shape[-1], classes=3)
                    model.center.copy_(x.mean((0, 1)))
                    std = x.std((0, 1), unbiased=False)
                    model.scale.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))
                    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
                    order = torch.Generator().manual_seed(seed)
                    for _ in range(_EPOCHS):
                        for idx in torch.randperm(len(x), generator=order).split(64):
                            optimizer.zero_grad(set_to_none=True)
                            prediction = model(x[idx])[:, -1]
                            torch.nn.functional.mse_loss(prediction, targets[idx]).backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            optimizer.step()
                    model.eval()
                np.savez_compressed(
                    output / f"cadence-{arch}-{seed}.npz",
                    version=1,
                    arch=arch,
                    seed=seed,
                    **{k: v.detach().numpy() for k, v in model.state_dict().items()},
                )
                ensemble.append(model)
            models[arch] = tuple(ensemble)
    finally:
        torch.set_num_threads(threads)
    manifest = {
        "version": 1,
        "actions": ACTION_NAMES,
        "seeds": SEEDS,
        "architectures": ARCHITECTURES,
        "epochs": _EPOCHS,
        "batch_size": 64,
        "scale_seconds": _COST_SCALE,
        "features": x.shape[-1],
        "training_passes": len(x),
        "parameters": {key: sum(p.numel() for p in gates[0].parameters()) for key, gates in models.items()},
    }
    (output / "policy-models.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return models


def load_policies(output: Path):
    """Restore the six frozen inference checkpoints, including training-set normalization."""
    import torch

    from .learned import Gate

    output = Path(output)
    manifest = json.loads((output / "policy-models.json").read_text())
    if (
        manifest["version"] != 1
        or tuple(manifest["actions"]) != ACTION_NAMES
        or tuple(manifest["seeds"]) != SEEDS
        or tuple(manifest["architectures"]) != ARCHITECTURES
        or manifest["scale_seconds"] != _COST_SCALE
    ):
        raise ValueError("unsupported cadence checkpoint manifest")
    models = {}
    with torch.random.fork_rng(devices=[]):
        for arch in ARCHITECTURES:
            ensemble = []
            for seed in SEEDS:
                with np.load(output / f"cadence-{arch}-{seed}.npz", allow_pickle=False) as weights:
                    if (
                        int(weights["version"]) != 1
                        or str(weights["arch"]) != arch
                        or int(weights["seed"]) != seed
                    ):
                        raise ValueError("unexpected cadence checkpoint")
                    model = Gate(arch, manifest["features"], classes=3)
                    model.load_state_dict({k: torch.from_numpy(weights[k]) for k in model.state_dict()})
                    ensemble.append(model.eval())
            models[arch] = tuple(ensemble)
    return models


def predict_advantages(models, x):
    """Return average predicted seconds saved relative to waiting, in declared early-action order."""
    import torch

    from .learned import _observations

    values = _observations(x)
    with torch.inference_mode():
        return {
            arch: torch.stack([m(values)[:, -1] for m in members]).mean(0).numpy() * _COST_SCALE
            for arch, members in models.items()
        }


def predict_actions(models, x):
    """Return wait, repeat, other, range (0–3); ties go to the first declared action."""
    return {
        arch: np.column_stack((np.zeros(len(y), dtype=y.dtype), y)).argmax(axis=1)
        for arch, y in predict_advantages(models, x).items()
    }
