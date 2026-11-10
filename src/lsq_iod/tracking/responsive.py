"""Request one satellite range reading from evidence available at a free observation."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..constants import Constants
from ..coordinates import station_geometry
from .blind_bank import BlindTracker
from .blind_sim import ONSET_CENTERS_S, BlindPass, _blind_orbits, _maneuver_positions, _measurement_pair
from .cadence import HISTORICAL_ALARM
from .cadence_sim import EARLY_TIME_S, _early_outcomes
from .kepler import positions
from .sim import _circular_map
from .types import Sighting

MIN_TIME_S = 24.0
MAX_TIME_S = 155.0
RESPONSE_S = 6.0


def _validate_ratio(odds_ratio):
    if not isfinite(odds_ratio) or odds_ratio <= 0:
        raise ValueError("odds ratio must be finite and positive")


def _crossed(time, p, odds_ratio):
    if not MIN_TIME_S <= time <= MAX_TIME_S:
        return False
    prior = 0.25 * sum(t <= time for t in ONSET_CENTERS_S) / len(ONSET_CENTERS_S)
    return prior > 0 and p * (1 - prior) >= odds_ratio * prior * (1 - p)


def request_slot(times, burn_probs, odds_ratio) -> int:
    """First routine index that earns a request, or -1 to use the late radar."""
    _validate_ratio(odds_ratio)
    times, probs = np.asarray(times, dtype=float), np.asarray(burn_probs, dtype=float)
    if times.ndim != 1 or times.shape != probs.shape or np.any(np.diff(times) <= 0):
        raise ValueError("provide one burn probability per chronological routine sighting")
    if not (np.isfinite(times).all() and np.isfinite(probs).all() and np.all((probs >= 0) & (probs <= 1))):
        raise ValueError("times must be finite and probabilities must be in [0, 1]")
    for i, (time, p) in enumerate(zip(times, probs, strict=True)):
        if p >= HISTORICAL_ALARM:
            break
        if _crossed(time, p, odds_ratio):
            return i
    return -1


class RadarRequest:
    """Watch acquired routine sightings and issue at most one acquisition time.

    A request assumes a radar can measure six seconds later. If none is issued,
    use the standard late radar appointment.
    """

    def __init__(self, nominal_state, *, odds_ratio):
        _validate_ratio(odds_ratio)
        self.odds_ratio = odds_ratio
        self._tracker = BlindTracker(nominal_state)
        self._finished = False

    def observe(self, free_sighting: Sighting) -> float | None:
        if self._finished:
            return None
        self._tracker.observe(free_sighting)
        p = self._tracker.probabilities[2]
        time = free_sighting.look.time_s
        if p >= HISTORICAL_ALARM or time > MAX_TIME_S:
            self._finished = True
        elif _crossed(time, p, self.odds_ratio):
            self._finished = True
            return time + RESPONSE_S
        return None


@dataclass(frozen=True)
class ResponsivePass:
    base: BlindPass
    at_90: Sighting
    slots: dict[int, Sighting]


def simulate_responsive(split: str, n_orbits: int, seed: int = 0) -> list[ResponsivePass]:
    """Offer radar six seconds after each eligible free sighting of the original orbit."""
    passes = []
    for orbit, rng, eop in _blind_orbits(split, n_orbits, seed):
        at_90 = [looks[2] for looks in _early_outcomes(orbit, rng, eop)]
        base = orbit.passes[0]
        indices = [i for i, s in enumerate(base.history) if MIN_TIME_S <= s.look.time_s <= MAX_TIME_S]
        times = np.array([base.history[i].look.time_s + RESPONSE_S for i in indices])
        radar, frame = station_geometry(orbit.epoch + times / Constants.DAYSEC, orbit.sites[2], eop)
        reference = positions(base.nominal_state, times)
        clean = positions(orbit.initial, times)
        burn = _maneuver_positions(orbit.initial, times, clean, base.onset_s, orbit.impulse)
        maps = _circular_map(base.nominal_state, times)
        coast_slots, burn_slots = {}, {}
        for j, i in enumerate(indices):
            if times[j] == EARLY_TIME_S:
                coast_slots[i], burn_slots[i] = at_90[0], at_90[2]
            else:
                bodies = np.stack((reference[j], clean[j], burn[j])) - radar[j]
                coast_slots[i], burn_slots[i] = _measurement_pair(rng, times[j], 2, bodies, frame[j], maps[j])
        for ep, fixed in zip(orbit.passes, at_90, strict=True):
            passes.append(ResponsivePass(ep, fixed, burn_slots if ep.mode == 2 else coast_slots))
    return passes
