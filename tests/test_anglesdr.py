import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from anglesdr import double_r


def test_legacy_radar_reference():
    example = Path(__file__).resolve().parents[1] / "src" / "anglesdr.py"
    output = subprocess.run([sys.executable, str(example)], check=True, text=True, capture_output=True)
    assert "difference from the reference" in output.stdout


@pytest.mark.parametrize("eccentricity", [0.25, 1.0, 1.4], ids=["elliptic", "parabolic", "hyperbolic"])
def test_recovers_middle_state_from_inertial_sightings(eccentricity):
    # 2016-12-31 lasted 86401 seconds. Sightings bracket that midnight.
    times = [57753 + (86401 - 90) / 86401, 57754, 57754 + 130 / 86400]
    seconds = np.array([-90.0, 0.0, 130.0])
    mu = 3.986004418e14
    radius = 7200000.0
    speed = np.sqrt(mu * (1 + eccentricity) / radius)
    state = np.array([radius, 0, 0, 0, speed * np.cos(0.6), speed * np.sin(0.6)])

    def gravity(t, y):
        return np.r_[y[3:], -mu * y[:3] / np.linalg.norm(y[:3]) ** 3]

    positions = np.array(
        [
            solve_ivp(gravity, (0, dt), state, method="DOP853", rtol=1e-13, atol=1e-8).y[:3, -1]
            if dt
            else state[:3]
            for dt in seconds
        ]
    )
    latitude = 0.20
    longitude = 7.292115e-5 * seconds - 0.09
    stations = 6378137.0 * np.column_stack(
        (
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.full(3, np.sin(latitude)),
        )
    )
    rays = positions - stations
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)

    r, v = double_r(times, rays, stations)
    np.testing.assert_allclose(r, state[:3], atol=0.05, rtol=0)
    np.testing.assert_allclose(v, state[3:], atol=2e-4, rtol=0)


def test_collinear_observations_cannot_define_an_orbital_plane():
    sites = np.tile([6378137.0, 0.0, 0.0], (3, 1))
    rays = np.tile([1.0, 0.0, 0.0], (3, 1))
    with pytest.raises(ValueError, match="orbital plane"):
        double_r([60000, 60000.001, 60000.002], rays, sites)
