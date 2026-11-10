"""Synthetic navigation arcs with known axisymmetric gravity and unobserved drag."""

from dataclasses import dataclass

import numpy as np

from ..gravity import GM, REFERENCE_RADIUS

# Fully normalized C20, from data/itg_grace03.txt.
J2 = np.sqrt(5.0) * 4.841692718699e-4
MAX_FORCE = 15.0  # magnitudes are in micrometres per second squared
REGIMES = ("steady", "periodic", "smooth-disturbance", "stochastic")
OBS_PER_ORBIT = 24
BINS = 12


def gravity(r):
    """Vectorized degree 0+2, order 0 acceleration in an inertial frame with fixed pole."""
    r2 = np.einsum("...i,...i->...", r, r)
    z = r[..., 2] ** 2 / r2
    t = 1.5 * J2 * REFERENCE_RADIUS**2 / r2
    common = 1 + t * (1 - 5 * z)
    factors = np.stack((common, common, common + 2 * t), axis=-1)
    return (-GM / (r2 * np.sqrt(r2)))[..., None] * factors * r


def energy(states):
    r, v = states[..., :3], states[..., 3:]
    radius = np.linalg.norm(r, axis=-1)
    p2 = (3 * (r[..., 2] / radius) ** 2 - 1) / 2
    return 0.5 * np.sum(v * v, axis=-1) - GM / radius * (1 - J2 * (REFERENCE_RADIUS / radius) ** 2 * p2)


def _rhs(state, force):
    v = state[:, 3:]
    acceleration = gravity(state[:, :3]) - (force * 1e-6 / np.linalg.norm(v, axis=1))[:, None] * v
    return np.concatenate((v, acceleration), axis=1)


def _step(x, dt, start, end):
    mid = (start + end) / 2
    a = _rhs(x, start)
    b = _rhs(x + dt * a / 2, mid)
    c = _rhs(x + dt * b / 2, mid)
    d = _rhs(x + dt * c, end)
    return x + dt * (a + 2 * b + 2 * c + d) / 6


def forecast(cutoff, period_s, profiles):
    """Integrate one revolution from observed cutoff states, with twelve forecast force bins."""
    x = np.array(cutoff, dtype=float, copy=True)
    profiles = np.asarray(profiles, dtype=float)
    periods = np.asarray(period_s, dtype=float)
    if x.ndim != 2 or x.shape[1] != 6 or profiles.shape != (len(x), BINS) or periods.shape != (len(x),):
        raise ValueError("expected one six-component state, period and twelve forces per orbit")
    if not (np.isfinite(x).all() and np.isfinite(profiles).all() and np.isfinite(periods).all()):
        raise ValueError("state, period and force must be finite")
    if np.any((profiles < 0) | (profiles > MAX_FORCE)) or np.any(periods <= 0):
        raise ValueError("invalid period or drag magnitude")
    dt = periods[:, None] / (BINS * 32)
    for force in profiles.T:
        for _ in range(32):
            x = _step(x, dt, force, force)
    return x


@dataclass(frozen=True)
class Arcs:
    fixes: np.ndarray
    periods: np.ndarray
    target_position: np.ndarray
    force_targets: np.ndarray
    regime: np.ndarray
    orbit_id: np.ndarray


def simulate(split, n, seed, *, stress=None):
    """Generate independent near-circular LEO tracks in SI units; truth is isolated from model features."""
    if n < 4 or n % 4 or split not in ("train", "val", "test"):
        raise ValueError("use a multiple of four orbits and a documented split")
    rng = np.random.default_rng(seed)
    if split == "test":
        altitude = rng.uniform(385, 435, n)
    else:
        u = rng.uniform(0, 105, n)
        altitude = np.where(u < 55, 330 + u, 435 + u - 55)
    axis = REFERENCE_RADIUS + altitude * 1e3
    periods = 2 * np.pi * np.sqrt(axis**3 / GM)
    ecc = rng.uniform(0, 0.008, n)
    inc = rng.uniform(0.35, 1.9, n)
    node, phase = rng.uniform(0, 2 * np.pi, (2, n))
    p = np.stack((np.cos(node), np.sin(node), np.zeros(n)), axis=1)
    q = np.stack((-np.sin(node) * np.cos(inc), np.cos(node) * np.cos(inc), np.sin(inc)), axis=1)
    radius = axis * (1 - ecc**2) / (1 + ecc * np.cos(phase))
    r = radius[:, None] * (np.cos(phase)[:, None] * p + np.sin(phase)[:, None] * q)
    v = np.sqrt(GM / (axis * (1 - ecc**2)))[:, None] * (
        -np.sin(phase)[:, None] * p + (ecc + np.cos(phase))[:, None] * q
    )
    x = np.concatenate((r, v), axis=1)
    regime = rng.permutation(np.arange(n) % len(REGIMES))
    amplitude = rng.uniform(0.6, 3.0, n) * np.exp((390 - altitude) / 82)
    turns = np.arange(3 * OBS_PER_ORBIT + 1) / OBS_PER_ORBIT
    t = 2 * np.pi * turns
    theta, psi = rng.uniform(0, 2 * np.pi, (2, n, 1))
    cycle = np.exp(
        rng.uniform(0.4, 0.9, (n, 1)) * np.cos(t + theta)
        + rng.uniform(0.05, 0.25, (n, 1)) * np.sin(2 * t + psi)
    )
    center = rng.uniform(0.35, 3.2, (n, 1))
    width = rng.uniform(0.25, 0.8, (n, 1))
    pulse = 1 + rng.uniform(0.7, 2.5, (n, 1)) * np.exp(-0.5 * ((turns - center) / width) ** 2)
    noise = rng.normal(size=(n, len(turns)))
    rho = np.exp(-1 / (OBS_PER_ORBIT * rng.uniform(0.4, 1.1, n)))
    for j in range(1, len(turns)):
        noise[:, j] = rho * noise[:, j - 1] + np.sqrt(1 - rho**2) * noise[:, j]
    variability = np.select(
        [(regime == i)[:, None] for i in range(4)],
        [np.ones_like(cycle), cycle, cycle * pulse, np.sqrt(cycle) * np.exp(0.38 * noise)],
    )
    force = amplitude[:, None] * variability
    if stress is not None:
        if stress == "zero":
            force = np.zeros_like(force)
        elif stress == "constant":
            force = np.broadcast_to(amplitude[:, None], force.shape)
        elif stress == "unexpected":
            force = amplitude[:, None] * np.where((turns >= 2.25) & (turns < 2.8), 4.0, 1.0)
        elif stress == "blackout-change":
            shock = np.random.default_rng(np.random.SeedSequence([seed, 7691]))
            start = shock.uniform(2.05, 2.45, (n, 1))
            duration = shock.uniform(0.22, 0.55, (n, 1))
            multiplier = shock.uniform(2, 5, (n, 1))
            force = force * np.where((turns >= start) & (turns < start + duration), multiplier, 1.0)
        else:
            raise ValueError("unknown residual dynamics stress")
    force = np.clip(force, 0, MAX_FORCE)
    fixes = [x.copy()]
    dt = periods[:, None] / (OBS_PER_ORBIT * 24)
    for j in range(3 * OBS_PER_ORBIT):
        a = force[:, j]
        scale = (force[:, j + 1] - a) / 24
        for k in range(24):
            x = _step(x, dt, a + k * scale, a + (k + 1) * scale)
        if j < 2 * OBS_PER_ORBIT:
            fixes.append(x.copy())
    obs = np.stack(fixes, axis=1)
    obs += rng.normal(size=obs.shape) * np.array([0.25] * 3 + [0.0004] * 3)
    future = force[:, 2 * OBS_PER_ORBIT :]
    labels = (future[:, :-1] + future[:, 1:]).reshape(n, BINS, -1).mean(axis=2) / 2
    return Arcs(
        obs, periods, x[:, :3].copy(), labels, regime, np.arange(n, dtype=np.int64) + seed * 1_000_000
    )


def force_observations(fixes, periods):
    """Specific work divided by travelled distance; uses only measured prefix states."""
    if fixes.ndim != 3 or fixes.shape[1:] != (2 * OBS_PER_ORBIT + 1, 6):
        raise ValueError("expected 49 observed six-component Cartesian fixes per orbit")
    speed = np.linalg.norm(fixes[:, :, 3:], axis=2)
    distance = (periods[:, None] / OBS_PER_ORBIT) * (speed[:, :-1] + speed[:, 1:]) / 2
    return -np.diff(energy(fixes), axis=1) / distance * 1e6


def tokens(fixes, periods):
    raw = force_observations(fixes, periods)
    n, steps = raw.shape
    edges = np.arange(1, steps + 1)
    phase = 2 * np.pi * (edges - 0.5) / OBS_PER_ORBIT
    cumulative = np.column_stack((np.zeros(n), np.cumsum(raw, axis=1)))
    smooth = [
        (cumulative[:, edges] - cumulative[:, np.maximum(0, edges - k)]) / np.minimum(edges, k)
        for k in (4, 12, 48)
    ]
    alt = (np.linalg.norm(fixes[:, 1:, :3], axis=2) - REFERENCE_RADIUS) / 1e3
    return np.stack(
        (
            raw,
            *smooth,
            np.broadcast_to(np.sin(phase), raw.shape),
            np.broadcast_to(np.cos(phase), raw.shape),
            alt,
        ),
        axis=-1,
    )
