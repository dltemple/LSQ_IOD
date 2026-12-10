"""Matched observation streams with no announced maneuver time or faulty station.

The four worlds share a clock, instruments, initial orbit and measurement noise.
Only the evaluator gets the true onset, cause, station, drift rate and horizon
position. The tracker receives the pass-start reference and sightings().
"""

from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from ..constants import Constants
from ..coordinates import station_geometry
from ..eop import as_eop_table
from ..gravity import GM
from .filters import IMPULSE_STD_MPS, POSITION_STD_M, VELOCITY_STD_MPS
from .kepler import positions, states
from .sim import _NETWORKS, _circular_map, _network, _project
from .types import Look, Sighting

ONSET_CENTERS_S = (30.0, 42.0, 54.0, 66.0, 78.0)
OFFSET_STD_RAD = 30 * Constants.AS2R
DRIFT_RATES = ((0.25 * Constants.AS2R) ** 2, (4 * Constants.AS2R) ** 2)
_CUTOFF_S = 204.0


@dataclass(frozen=True)
class BlindPass:
    orbit_id: int
    mode: int
    nominal_state: np.ndarray
    history: tuple[Sighting, ...]
    outcomes: tuple[Sighting, ...]
    choice: int
    cutoff_s: float
    horizon_s: float
    truth: np.ndarray
    onset_s: float
    bias_station: int
    drift_rate: float

    def sightings(self, choice: int | None = None) -> tuple[Sighting, ...]:
        """The observed stream includes exactly one of the final paid readings."""
        index = self.choice if choice is None else choice
        if index not in (0, 1, 2):
            raise ValueError("choose one of the three follow-up readings")
        return (*self.history, self.outcomes[index])


@dataclass(frozen=True)
class _Orbit:
    """Simulation truth needed to sample another exposure on the same physical pass."""

    passes: tuple[BlindPass, ...]
    sites: list
    epoch: float
    initial: np.ndarray
    impulse: np.ndarray
    drift_times: np.ndarray
    drift_offsets: np.ndarray


def _maneuver_positions(initial, times, coast, onset, impulse):
    """An instantaneous velocity change leaves position continuous at onset."""
    post = states(initial, onset)
    post[3:] += impulse
    burned = coast.copy()
    after = times > onset
    if after.any():
        burned[after] = positions(post, times[after] - onset)
    return burned


def _reference_orbit(site, altitude, epoch, rng, eop):
    # Choose a pass near zenith at its midpoint, then rotate back to clock zero.
    middle = _CUTOFF_S / 2
    station, frame = station_geometry(np.array([epoch + middle / Constants.DAYSEC]), site, eop)
    radial = station[0] / np.linalg.norm(station[0]) + rng.uniform(-0.015, 0.015, 2) @ frame[0, :2]
    radial /= np.linalg.norm(radial)
    heading = rng.uniform(0, 2 * np.pi)
    along = np.cos(heading) * frame[0, 0] + np.sin(heading) * frame[0, 1]
    along -= along @ radial * radial
    along /= np.linalg.norm(along)
    radius = Constants.RE + altitude
    mid_state = np.r_[radial * radius, along * np.sqrt(GM / radius)]
    return states(mid_state, -middle)


def _measurement_pair(rng, time, station, vectors, frame, position_map):
    if station == 2:
        kind, sigma = "radar", np.array([rng.uniform(15, 65)])
    else:
        kind, sigma = "optical", np.full(2, rng.uniform(4, 14) * Constants.AS2R)
    h, y = _project(vectors, frame, position_map, kind)
    look = Look(float(time), int(station), kind, h, sigma)
    noise = rng.normal(size=len(sigma)) * sigma
    return Sighting(look, y[0] + noise), Sighting(look, y[1] + noise)


def _pass(rng, split, orbit_id, choice, stress, eop, *, fleet_layout=None):
    if fleet_layout is None:
        sites, altitude = _network(split, rng)
        epoch = 58902 + rng.uniform(0.15, 0.75)
    else:
        sites, altitude, epoch, optical_phase = fleet_layout
    nominal = _reference_orbit(sites[0], altitude, epoch, rng, eop)
    period = 2 * np.pi * np.sqrt((Constants.RE + altitude) ** 3 / GM)
    horizon = _CUTOFF_S + period
    times = np.arange(17, dtype=float) * 12
    if fleet_layout is None:
        times[1:] += rng.uniform(-1, 1, len(times) - 1)
    else:
        times += optical_phase
    # All three alternatives refer to the same scheduled acquisition time.
    times = np.r_[times, np.full(3, rng.uniform(198, 202))]
    first_site = int(rng.integers(2))
    pair = (first_site, 1 - first_site)
    cadence = [*pair, *pair, 2] if fleet_layout is None else pair
    sensors = np.r_[np.resize(cadence, len(times) - 3), 0, 1, 2]
    stations = np.empty((len(times), 3))
    frames = np.empty((len(times), 3, 3))
    for k, site in enumerate(sites):
        which = sensors == k
        stations[which], frames[which] = station_geometry(epoch + times[which] / Constants.DAYSEC, site, eop)

    grid = np.append(times, horizon)
    reference = positions(nominal, grid)
    prior = np.array([POSITION_STD_M] * 3 + [VELOCITY_STD_MPS] * 3)
    initial = nominal + rng.normal(size=6) * prior
    onset = float(rng.choice(ONSET_CENTERS_S) + rng.uniform(-2, 2))
    coast = positions(initial, grid)
    impulse = rng.normal(0, IMPULSE_STD_MPS, 3)
    burned = _maneuver_positions(initial, grid, coast, onset, impulse)
    maps = _circular_map(nominal, times)
    clean, burn = [], []
    for i, (time, station) in enumerate(zip(times, sensors, strict=True)):
        vectors = np.stack((reference[i], coast[i], burned[i])) - stations[i]
        c, b = _measurement_pair(rng, time, station, vectors, frames[i], maps[i])
        clean.append(c)
        burn.append(b)

    site = int(rng.integers(2))
    rate = float(rng.choice(DRIFT_RATES))
    if stress == "constant":
        rate = 0.0
    offset = rng.normal(0, OFFSET_STD_RAD, 2)
    affected = np.flatnonzero((sensors == site) & (times > onset))
    steps = np.diff(times[affected], prepend=onset)
    walk = np.cumsum(rng.normal(size=(len(steps), 2)) * np.sqrt(rate * steps[:, None]), axis=0)
    if stress == "unseen-drift":
        # A smooth pointing oscillation reverses direction within a pass.
        age = times[affected] - onset
        walk = np.sqrt(rate * 60) * np.sin(age[:, None] / 24) * rng.normal(size=2)
    single = clean.copy()
    first = affected[0]
    single[first] = Sighting(clean[first].look, clean[first].residual + offset)
    drift = clean.copy()
    for index, wandering in zip(affected, walk, strict=True):
        drift[index] = Sighting(clean[index].look, clean[index].residual + offset + wandering)

    passes = []
    for mode, (stream, future) in enumerate(
        ((clean, coast), (single, coast), (burn, burned), (drift, coast))
    ):
        history, outcomes = tuple(stream[:-3]), tuple(stream[-3:])
        if stress == "no-radar":
            history = tuple(s for s in history if s.look.kind != "radar")
            outcomes = (*outcomes[:2], outcomes[first_site])
        elif stress == "long-gaps":
            history = tuple(s for s in history if not 81 <= s.look.time_s <= 122)
        passes.append(
            BlindPass(
                orbit_id,
                mode,
                nominal,
                history,
                outcomes,
                choice,
                _CUTOFF_S,
                horizon,
                future[-1] - reference[-1],
                onset,
                site,
                rate,
            )
        )
    return _Orbit(
        tuple(passes),
        sites,
        epoch,
        initial,
        impulse,
        np.r_[onset, times[affected]],
        np.vstack((offset, offset + walk)),
    )


def _blind_orbits(split, n_orbits, seed, stress=None):
    if split not in _NETWORKS:
        raise ValueError("split must be 'train', 'val' or 'test'")
    if not isinstance(n_orbits, (int, np.integer)) or n_orbits < 1:
        raise ValueError("n_orbits must be a positive integer")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if stress not in (None, "constant", "no-radar", "long-gaps", "unseen-drift"):
        raise ValueError("unknown blind tracking stress")
    with files("lsq_iod").joinpath("data", "eop.txt").open() as stream:
        eop = as_eop_table(np.loadtxt(stream).T)
    split_no = tuple(_NETWORKS).index(split)
    for i in range(n_orbits):
        key = int(seed) + i
        orbit_id = (key * (key + 1) // 2 + i) * 3 + split_no
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), split_no, i, 5081]))
        yield _pass(rng, split, orbit_id, key % 3, stress, eop), rng, eop


def simulate_blind(split: str, n_orbits: int, seed: int = 0, *, stress: str | None = None) -> list[BlindPass]:
    """Simulate coast, one bad reading, a burn and one drifting telescope per orbit.

    Onset is uniform within two seconds of one of five equiprobable centers.
    Offsets start as Gaussian 30 arcsec per channel. The persistent offset wanders
    with independent Brownian increments and either 0.25 or 4 arcsec/√s diffusion.
    For stresses, reuse the underlying orbits and noise. With no radar, replace a
    radar purchase with one of the existing optical alternatives, still one sighting.
    """
    return [ep for orbit, _, _ in _blind_orbits(split, n_orbits, seed, stress) for ep in orbit.passes]
