"""Classical and recurrent forecasts of a bounded along-velocity residual force."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .residual_sim import BINS, MAX_FORCE, OBS_PER_ORBIT, tokens

RIDGES = {"ridge-0.003": 0.003, "ridge-0.1": 0.1, "ridge-1": 1.0}
CLASSICAL = ("gravity", "constant-1", "constant-2", "periodic-1", "periodic-2", "trend-1", "trend-2", *RIDGES)
SEEDS = (31, 127, 509)


def _basis(t, periodic, trend):
    terms = [np.ones_like(t)]
    if periodic:
        for harmonic in (1, 2):
            terms.extend((np.cos(2 * np.pi * harmonic * t), np.sin(2 * np.pi * harmonic * t)))
    if trend:
        # A fitted linear forcing trend relaxes beyond the last observation.
        delta = t - 2
        terms.append(np.where(delta <= 0, delta, -0.25 * np.expm1(-np.maximum(delta, 0) / 0.25)))
    return np.stack(terms, axis=-1)


def _parametric_profiles(tape, name):
    family, window = name.split("-")
    count = int(window) * OBS_PER_ORBIT
    times = (np.arange(2 * OBS_PER_ORBIT - count, 2 * OBS_PER_ORBIT) + 0.5) / OBS_PER_ORBIT
    periodic = family != "constant"
    trend = family == "trend"
    observed = tape[:, -count:, 0]
    # Fit integrated specific work rather than treating consecutive differences of
    # noisy energies as independent. The intercept absorbs the noise at the first fix.
    design = np.vstack(
        (np.zeros((1, 1 + 4 * periodic + trend)), np.cumsum(_basis(times, periodic, trend), axis=0))
    )
    design = np.column_stack((np.ones(len(design)), design))
    work = np.column_stack((np.zeros(len(observed)), np.cumsum(observed, axis=1)))
    beta = work @ np.linalg.pinv(design).T
    future = (np.arange(4 * BINS) + 0.5) / (4 * BINS) + 2
    values = beta[:, 1:] @ _basis(future, periodic, trend).T
    return np.clip(values.reshape(-1, BINS, 4).mean(2), 0, MAX_FORCE)


def _ridge_inputs(tape):
    raw = tape[..., 0]
    block = tape[..., 1].reshape(len(tape), 2, -1)
    return np.column_stack(
        (
            raw,
            tape[:, 3::4, 1],
            tape[:, 11::12, 2],
            np.std(block, axis=2),
            tape[..., 6].mean(1),
            tape[..., 6].std(1),
        )
    )


def fit_ridges(training, output):
    x = _ridge_inputs(tokens(training.fixes, training.periods))
    center = x.mean(0)
    scale = x.std(0).clip(0.001)
    x = (x - center) / scale
    y = training.force_targets
    intercept = y.mean(0)
    params = {"center": center, "scale": scale, "intercept": intercept}
    for name, penalty in RIDGES.items():
        params[name] = np.linalg.solve(x.T @ x + len(x) * penalty * np.eye(x.shape[1]), x.T @ (y - intercept))
    np.savez_compressed(output / "linear.npz", **params)
    return params


def classical_profiles(tape, name, ridge):
    if name == "gravity":
        return np.zeros((len(tape), BINS))
    if name in RIDGES:
        x = (_ridge_inputs(tape) - ridge["center"]) / ridge["scale"]
        return np.clip(x @ ridge[name] + ridge["intercept"], 0, MAX_FORCE)
    if name not in CLASSICAL:
        raise ValueError(f"unknown residual estimator: {name}")
    return _parametric_profiles(tape, name)


def _network():
    import torch
    from torch import nn

    class ForceGRU(nn.Module):
        """A recurrent dynamics gate over seven fixed, physically signed force levels."""

        center: torch.Tensor
        scale: torch.Tensor
        levels: torch.Tensor
        clock: torch.Tensor

        def __init__(self):
            super().__init__()
            self.encoder = nn.GRU(7, 32, batch_first=True)
            self.decoder = nn.GRUCell(4, 32)
            self.head = nn.Linear(32, 7)
            self.register_buffer("center", torch.zeros(7))
            self.register_buffer("scale", torch.ones(7))
            self.register_buffer("levels", torch.tensor([0, 0.25, 1.0, 2.5, 5.0, 10.0, MAX_FORCE]))
            phase = 2 * torch.pi * (torch.arange(BINS) + 0.5) / BINS
            self.register_buffer(
                "clock", torch.stack((torch.sin(phase), torch.cos(phase), phase / (2 * torch.pi)), dim=1)
            )

        def forward(self, x):
            _, last = self.encoder((x - self.center) / self.scale)
            hidden = last[0]
            previous = x[:, -1, 2:3].clamp(0.0, MAX_FORCE) / 4.0
            forces = []
            for tick in self.clock:
                hidden = self.decoder(torch.cat((previous, tick.expand(len(x), -1)), dim=1), hidden)
                force = torch.softmax(self.head(hidden), dim=1) @ self.levels
                forces.append(force)
                previous = force.unsqueeze(1) / 4.0
            return torch.stack(forces, dim=1)

    return ForceGRU()


@contextmanager
def _cpu_thread():
    import torch

    previous = torch.get_num_threads()
    try:
        if previous != 1:
            torch.set_num_threads(1)
        yield
    finally:
        if previous != 1:
            torch.set_num_threads(previous)


@_cpu_thread()
def fit_recurrent(training, output):
    import torch

    x = torch.as_tensor(tokens(training.fixes, training.periods), dtype=torch.float32)
    y = torch.as_tensor(training.force_targets, dtype=torch.float32)
    fitted = []
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = _network()
            model.center.copy_(x.mean((0, 1)))
            std = x.std((0, 1), unbiased=False)
            model.scale.copy_(std.clamp_min(0.01))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0002)
            order = torch.Generator().manual_seed(seed)
            for _ in range(40):
                for idx in torch.randperm(len(x), generator=order).split(64):
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.mean((model(x[idx]) - y[idx]) ** 2)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
            np.savez_compressed(
                output / f"force-gru-{seed}.npz",
                **{k: v.detach().numpy() for k, v in model.state_dict().items()},
            )
            fitted.append(model.eval())
    return fitted


def load_recurrent(folder: Path):
    import torch

    models = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            model = _network()
            with np.load(folder / f"force-gru-{seed}.npz", allow_pickle=False) as f:
                model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
            models.append(model.eval())
    return models


@_cpu_thread()
def gru_profiles(tape, models):
    import torch

    with torch.inference_mode():
        x = torch.as_tensor(tape, dtype=torch.float32)
        return np.asarray(torch.stack([m(x) for m in models]).mean(0).numpy(), dtype=float)
