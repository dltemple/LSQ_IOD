"""Measurement contracts for the orbit tracking benchmark.

Residuals are observed minus nominal. Every H maps the same six Cartesian
epoch errors (metres, metres/second) to that look's measurement units.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Look:
    time_s: float
    station: int
    kind: str
    H: np.ndarray
    sigma: np.ndarray


@dataclass(frozen=True)
class Sighting:
    look: Look
    residual: np.ndarray


@dataclass(frozen=True)
class Episode:
    # The planner may see history, offers, the alert index and the nominal forecast map.
    history: tuple[Sighting, ...]
    surprise: int
    offers: tuple[Look, ...]
    outcomes: tuple[Sighting, ...]
    forecast_map: np.ndarray
    truth: np.ndarray
    mode: int
    orbit_id: int
    nominal_state: np.ndarray | None = None
    horizon_s: float | None = None
