"""Causal KVAE-style gates for competing orbit hypotheses.

The Kalman bank supplies a posterior for each physical hypothesis. A gate reads the observed innovations
through time t and returns the mixing weights *after* that sighting. It never
takes fitted states, simulation truth or proposed future measurements as labels
at inference time. This optional module requires PyTorch.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _Attention(nn.Module):
    """KVAE's attention gate, batched with a causal mask and its per-head age penalty."""

    def __init__(self, features: int, width: int):
        super().__init__()
        self.heads = 4
        self.embed = nn.Linear(features, width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )
        self.decay = nn.Parameter(torch.linspace(-3.0, 0.0, self.heads))

    def forward(self, x: Tensor) -> Tensor:
        h = self.embed(x)
        batch, steps, width = h.shape
        q, k, v = self.qkv(h).reshape(batch, steps, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        t = torch.arange(steps, device=x.device)
        age = t[:, None] - t[None, :]
        bias = (-F.softplus(self.decay)[:, None, None] * age).masked_fill(age < 0, float("-inf"))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        h = h + self.proj(attended.transpose(1, 2).reshape(batch, steps, width))
        return h + self.ff(h)


class Gate(nn.Module):
    """A classifier over orbit hypotheses. Forward returns logits at every prefix."""

    encoder: nn.GRU | _Attention
    center: Tensor
    scale: Tensor

    def __init__(self, arch: str, features: int, classes: int = 3):
        super().__init__()
        self.arch = arch
        if arch == "gru":
            width = 32
            self.encoder = nn.GRU(features, width, batch_first=True)
        elif arch == "transformer":
            width = 24
            self.encoder = _Attention(features, width)
        else:
            raise ValueError("arch must be 'gru' or 'transformer'")
        out = nn.Linear(width, classes)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.head = nn.Sequential(nn.LayerNorm(width), out)
        self.register_buffer("center", torch.zeros(features))
        self.register_buffer("scale", torch.ones(features))
        self.best_epoch = 0
        self.val_nll = float("nan")

    def forward(self, x: Tensor) -> Tensor:
        x = (x - self.center) / self.scale
        if isinstance(self.encoder, nn.GRU):
            hidden, _ = self.encoder(x)
        else:
            hidden = self.encoder(x)
        return self.head(hidden)


def _observations(x: np.ndarray) -> Tensor:
    data = np.ascontiguousarray(x, dtype=np.float32)
    if data.ndim != 3 or min(data.shape) == 0 or not np.isfinite(data).all():
        raise ValueError("expected finite features with shape (episodes, sightings, features)")
    return torch.from_numpy(data)


def _labels(y: np.ndarray, episodes: int, classes: int) -> Tensor:
    labels = np.asarray(y)
    if (
        labels.shape != (episodes,)
        or not np.issubdtype(labels.dtype, np.integer)
        or np.any((labels < 0) | (labels >= classes))
    ):
        raise ValueError(f"expected one integer mode per episode in [0, {classes})")
    return torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))


def _prefix_loss(logits: Tensor, labels: Tensor, weights: Tensor) -> Tensor:
    # Repeating a paired, indistinguishable prefix with different labels gives its
    # empirical conditional distribution, not an oracle label that the gate could see.
    target = labels[:, None].expand(-1, logits.shape[1])
    return F.cross_entropy(logits.transpose(1, 2), target, weight=weights)


def train_gate(
    arch: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    *,
    seed: int = 0,
    epochs: int = 30,
    classes: int = 3,
) -> Gate:
    """Fit on shuffled training episodes; restore the epoch with lowest validation prefix NLL.

    Each mode and each observed prefix have equal aggregate weight. Both learned
    gates use the same optimizer, example order, batch size and epoch budget. The
    uniform-prior gate is eligible at epoch zero. Normalization uses training data.
    """
    x, vx = _observations(train_x), _observations(val_x)
    y, vy = _labels(train_y, len(x), classes), _labels(val_y, len(vx), classes)
    if x.shape[-1] != vx.shape[-1] or epochs < 1:
        raise ValueError("feature counts must match and epochs must be positive")
    counts, vcounts = y.bincount(minlength=classes), vy.bincount(minlength=classes)
    if counts.min() == 0 or vcounts.min() == 0:
        raise ValueError("both training and validation need examples of every mode")

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            gate = Gate(arch, x.shape[-1], classes)
            gate.center.copy_(x.mean((0, 1)))
            std = x.std((0, 1), unbiased=False)
            gate.scale.copy_(torch.where(std > 1e-6, std, torch.ones_like(std)))
            optimizer = torch.optim.AdamW(gate.parameters(), lr=0.002)
            order = torch.Generator().manual_seed(seed)
            w, vw = 1.0 / counts, 1.0 / vcounts
            with torch.no_grad():
                gate.val_nll = _prefix_loss(gate(vx), vy, vw).item()
            best = copy.deepcopy(gate.state_dict())
            for epoch in range(1, epochs + 1):
                gate.train()
                for indices in torch.randperm(len(x), generator=order).split(64):
                    optimizer.zero_grad(set_to_none=True)
                    loss = _prefix_loss(gate(x[indices]), y[indices], w)
                    loss.backward()
                    nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
                    optimizer.step()
                gate.eval()
                with torch.no_grad():
                    nll = _prefix_loss(gate(vx), vy, vw).item()
                if nll < gate.val_nll:
                    gate.best_epoch, gate.val_nll = epoch, nll
                    best = copy.deepcopy(gate.state_dict())
            gate.load_state_dict(best)
            return gate.eval()
    finally:
        torch.set_num_threads(threads)


@torch.inference_mode()
def gate_weights(gate: Gate, x: np.ndarray) -> np.ndarray:
    """Return probabilities (episodes, sightings, modes); pass a truncated history to resume inference."""
    data = _observations(x)
    if data.shape[-1] != gate.center.numel():
        raise ValueError("feature count differs from the trained gate")
    return gate(data).softmax(dim=-1).numpy()


def save_gate(gate: Gate, path: str | Path) -> None:
    """Write a CPU inference checkpoint (parameters and training normalization), without pickle."""
    with Path(path).open("wb") as handle:
        np.savez_compressed(
            handle,
            version=1,
            arch=gate.arch,
            best_epoch=gate.best_epoch,
            val_nll=gate.val_nll,
            **{k: v.detach().cpu().numpy() for k, v in gate.state_dict().items()},
        )


def load_gate(path: str | Path) -> Gate:
    """Restore an inference checkpoint created by save_gate."""
    with np.load(path, allow_pickle=False) as saved:
        if saved["version"].item() != 1:
            raise ValueError("unsupported orbit gate checkpoint version")
        with torch.random.fork_rng(devices=[]):
            gate = Gate(str(saved["arch"].item()), len(saved["center"]), len(saved["head.1.bias"]))
        gate.load_state_dict({key: torch.from_numpy(saved[key]) for key in gate.state_dict()})
        gate.best_epoch, gate.val_nll = int(saved["best_epoch"].item()), float(saved["val_nll"].item())
    return gate.eval()
