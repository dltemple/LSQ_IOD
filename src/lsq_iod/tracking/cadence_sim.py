"""Paired early and late observation opportunities on the blind tracking simulator."""

from dataclasses import dataclass, replace

import numpy as np

from ..constants import Constants
from ..coordinates import station_geometry
from .blind_sim import BlindPass, _blind_orbits, _maneuver_positions, _measurement_pair
from .kepler import positions
from .sim import _circular_map
from .types import Sighting

EARLY_TIME_S = 90.0


@dataclass(frozen=True)
class CadencePass:
    base: BlindPass
    early: tuple[Sighting, ...]  # Two telescopes, then range; only one exposure may be bought.


def _bridge(rng, time, times, offsets, rate):
    """Sample the station's Brownian offset conditional on its nearest latent path values."""
    right = np.searchsorted(times, time)
    start, end = times[right - 1], times[right]
    fraction = (time - start) / (end - start)
    mean = offsets[right - 1] + fraction * (offsets[right] - offsets[right - 1])
    return mean + np.sqrt(rate * (time - start) * (1 - fraction)) * rng.normal(size=2)


def _early_outcomes(orbit, rng, eop):
    base = orbit.passes[0]
    t = np.array([EARLY_TIME_S])
    reference = positions(base.nominal_state, t)
    coast = positions(orbit.initial, t)
    burn = _maneuver_positions(orbit.initial, t, coast, base.onset_s, orbit.impulse)
    bodies = np.concatenate((reference, coast, burn))
    h = _circular_map(base.nominal_state, t)[0]
    clean, burned = [], []
    for site_index, site in enumerate(orbit.sites):
        station, frame = station_geometry(orbit.epoch + t / Constants.DAYSEC, site, eop)
        c, b = _measurement_pair(rng, EARLY_TIME_S, site_index, bodies - station[0], frame[0], h)
        clean.append(c)
        burned.append(b)
    biased = clean.copy()
    target = clean[base.bias_station]
    offset = _bridge(rng, EARLY_TIME_S, orbit.drift_times, orbit.drift_offsets, base.drift_rate)
    biased[base.bias_station] = Sighting(target.look, target.residual + offset)
    # The isolated bad exposure stays on its original routine reading.
    return tuple(clean), tuple(clean), tuple(burned), tuple(biased)


def simulate_cadence(
    split: str, n_orbits: int, seed: int = 0, *, no_routine_radar=False
) -> list[CadencePass]:
    """Add three potential 90 s readings without changing the original free or late observations.

    The three slots at each time are ordered by physical station (0, 1, 2).
    Removing routine radar does not remove either paid radar opportunity.
    """
    episodes = []
    for orbit, rng, eop in _blind_orbits(split, n_orbits, seed):
        for ep, early in zip(orbit.passes, _early_outcomes(orbit, rng, eop), strict=True):
            if no_routine_radar:
                ep = replace(ep, history=tuple(s for s in ep.history if s.look.kind != "radar"))
            episodes.append(CadencePass(ep, early))
    return episodes
