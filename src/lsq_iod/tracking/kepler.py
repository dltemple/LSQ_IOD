"""Elliptic two-body propagation in Cartesian coordinates."""

import numpy as np

from ..gravity import GM


def positions(state, times):
    """Position (m) after elapsed seconds; state (..., 6) and times broadcast.

    Solve for the change in eccentric anomaly, which stays defined even for a
    circular orbit. A single epoch state can be evaluated at multiple times;
    an array of states can be propagated to one common horizon.
    """
    return _propagate(state, times, velocity=False)


def states(state, times):
    """Position and velocity at elapsed times, in metres and metres per second."""
    return _propagate(state, times, velocity=True)


def _propagate(state, times, *, velocity):
    state = np.asarray(state, dtype=float)
    times = np.asarray(times, dtype=float)
    if state.ndim == 0 or state.shape[-1] != 6:
        raise ValueError("expected Cartesian state with six components")
    r, v = state[..., :3], state[..., 3:]
    # Keep the original single-orbit arithmetic for reproducing saved simulations.
    if state.ndim == 1:
        radius, v2, rv = np.linalg.norm(r), v @ v, r @ v
    else:
        radius = np.linalg.norm(r, axis=-1)
        v2 = np.sum(v * v, axis=-1)
        rv = np.sum(r * v, axis=-1)
    if np.any(radius <= 0) or not np.isfinite(state).all() or not np.isfinite(times).all():
        raise ValueError("expected a finite orbit, nonzero radius and finite elapsed time")
    inv_axis = 2 / radius - v2 / GM
    if np.any(inv_axis <= 0):
        raise ValueError("the forecast requires bound elliptic orbits")
    axis = 1 / inv_axis
    motion = np.sqrt(GM / axis**3)
    mean_anomaly = motion * times
    ec, es = 1 - radius / axis, rv / np.sqrt(GM * axis)
    delta = mean_anomaly.copy()
    for _ in range(12):
        sin, cos = np.sin(delta), np.cos(delta)
        correction = (delta - ec * sin + es * (1 - cos) - mean_anomaly) / (1 - ec * cos + es * sin)
        delta -= correction
        if np.max(np.abs(correction)) < 2e-14:
            break
    else:
        raise RuntimeError("Kepler's equation did not converge")
    f = 1 - (axis / radius) * (2 * np.sin(delta / 2) ** 2)
    g = times - (delta - np.sin(delta)) / motion
    position = f[..., None] * r + g[..., None] * v
    if not velocity:
        return position
    final_radius = np.linalg.norm(position, axis=-1)
    fdot = -np.sqrt(GM * axis) * np.sin(delta) / (radius * final_radius)
    gdot = 1 - (axis / final_radius) * (2 * np.sin(delta / 2) ** 2)
    return np.concatenate((position, fdot[..., None] * r + gdot[..., None] * v), axis=-1)
