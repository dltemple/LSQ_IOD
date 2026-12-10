"""Past-only features and a residual on top of a frozen physical orbit."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from ..frames import j2000_eci
from .sentinel import DAY, Archive
from .sentinel_physics import fit_prefix, initial_state, osculating_period, propagate

MODEL = "degree-36"
FEATURES = (
    "mean_R_m",
    "mean_T_m",
    "mean_N_m",
    "slope_R_m_per_bin",
    "slope_T_m_per_bin",
    "slope_N_m_per_bin",
    "sd_R_m",
    "sd_T_m",
    "sd_N_m",
    "fix_count_over_ten",
    "radial_ecef_x",
    "radial_ecef_y",
    "radial_ecef_z",
    "track_ecef_x",
    "track_ecef_y",
    "track_ecef_z",
    "sun_R",
    "sun_T",
    "sun_N",
    "in_earth_shadow",
    "radius_km",
    "radial_velocity_m_s",
)


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rtn(states):
    radial = _unit(states[..., :3])
    normal = _unit(np.cross(radial, states[..., 3:]))
    return np.stack((radial, np.cross(normal, radial), normal), axis=-2)


def encode_prefix(times, positions, cutoff, env, start_mjd):
    """Only the hour ending at cutoff is accepted. No evaluation targets or laser records are arguments."""
    if np.min(times) < cutoff - 3600 or np.max(times) > cutoff or np.any(np.diff(times) <= 0):
        raise ValueError("expected ordered fixes from the hour ending at cutoff")
    period = osculating_period(initial_state(times, positions, cutoff))
    state, _ = fit_prefix(times, positions, cutoff, env, MODEL)
    backward = propagate(state, cutoff, -3600, env, MODEL)
    fitted = backward(times)
    innovation = np.einsum("nij,nj->ni", rtn(fitted), positions - fitted[:, :3])
    midtimes = cutoff - 3600 + 300 * (np.arange(12) + 0.5)
    bins = np.minimum(11, ((times - cutoff + 3600) // 300).astype(int))
    x = np.zeros((12, len(FEATURES)))
    for k in range(12):
        take = bins == k
        if not np.any(take):
            continue
        delta = innovation[take]
        x[k, :3] = np.mean(delta, axis=0)
        x[k, 6:9] = np.std(delta, axis=0)
        x[k, 9] = len(delta) / 10
        if len(delta) > 1:
            dt = (times[take] - times[take].mean()) / 300
            x[k, 3:6] = dt @ delta / (dt @ dt)
    mid = backward(midtimes)
    frame = rtn(mid)
    rot = j2000_eci(start_mjd + midtimes / DAY, env.eop)
    x[:, 10:13] = np.einsum("nij,nj->ni", rot, frame[:, 0])
    x[:, 13:16] = np.einsum("nij,nj->ni", rot, frame[:, 1])
    sun = np.column_stack([np.interp(midtimes, env.grid, v) for v in env.sun.T])
    to_sun = _unit(sun - mid[:, :3])
    x[:, 16:19] = np.einsum("nij,nj->ni", frame, to_sun)
    behind = np.sum(mid[:, :3] * to_sun, axis=1) < 0
    x[:, 19] = behind & (np.linalg.norm(np.cross(mid[:, :3], to_sun), axis=1) < 6378137.0)
    x[:, 20] = np.linalg.norm(mid[:, :3], axis=1) / 1000
    x[:, 21] = np.sum(mid[:, 3:] * frame[:, 0], axis=1)
    return x, state, period


def corrected_trajectory(base, correction_rtn_m, cutoff, period):
    """Return Cartesian position and velocity, including the derivative of the moving RTN offset."""
    delta = np.asarray(correction_rtn_m)
    if not np.any(delta):
        return base

    def offset(t, states):
        return ((t - cutoff) / period)[:, None] ** 2 * np.einsum("nji,j->ni", rtn(states), delta)

    def trajectory(times):
        t = np.atleast_1d(times).astype(float)
        states = base(t).copy()
        shift = offset(t, states)
        half = 0.25
        derivative = (offset(t + half, base(t + half)) - offset(t - half, base(t - half))) / (2 * half)
        states[:, :3] += shift
        states[:, 3:] += derivative
        return states

    return trajectory


def extract_block(job):
    fixture, output = map(Path, job)
    arc = Archive(fixture)
    if output.exists():
        with np.load(output, allow_pickle=False) as d:
            if d["fixture_sha256"].item() != arc.digest:
                raise ValueError(f"cached prefixes do not match their fixture: {output}")
        return str(output)
    rows = []
    skipped = []
    for hour in range(1, 72):
        t = float(hour * 3600)
        prefix = arc.prefix(t)
        if prefix is None:
            skipped.append((hour, "earlier fixes insufficient"))
            continue
        times, pos = prefix
        period = osculating_period(initial_state(times, pos, t))
        if t + period >= 3 * DAY:
            skipped.append((hour, "target outside arc"))
            continue
        x, state, period = encode_prefix(times, pos, t, arc.env, arc.start_mjd)
        terminal = propagate(state, t, 7201, arc.env, MODEL)(t + period)
        try:
            truth = arc.reference([t + period])[0, :3]
        except ValueError:
            skipped.append((hour, "reference gap at target"))
            # A missing GNSS label must not discard an independently observed laser range.
            truth = np.full(3, np.nan)
        y = rtn(terminal) @ (truth - terminal[:3])
        rows.append((t, period, state, terminal, truth, x, y, len(times), times[-1]))
    if not rows:
        raise ValueError(f"no one-revolution targets with navigation support in {fixture}")
    fields = (
        "origin_s",
        "period_s",
        "cutoff_state",
        "base_terminal",
        "target_m",
        "x",
        "y",
        "fix_n",
        "last_fix_s",
    )
    data: dict[str, Any] = {name: np.asarray(values) for name, values in zip(fields, zip(*rows), strict=True)}
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output,
        **data,
        start_mjd=arc.start_mjd,
        fixture_sha256=arc.digest,
        excluded_hour=np.asarray([a for a, _ in skipped], dtype=int),
        excluded_reason=np.asarray([b for _, b in skipped], dtype=str),
    )
    print(
        f"{fixture.parent.name}/{fixture.stem}: {len(rows)} eligible prefixes, {len(skipped)} exclusions",
        flush=True,
    )
    return str(output)


def extract(data, cache, blocks, workers):
    jobs = [(Path(data) / (k + ".npz"), Path(cache) / (k + ".npz")) for k in blocks]
    if workers == 1:
        return list(map(extract_block, jobs))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(extract_block, jobs))
