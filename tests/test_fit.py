"""Independent two-body truth and direct ERFA sight lines for one optical pass."""

import erfa
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from lsq_iod.fit import fit_orbit
from lsq_iod.model import AuxParam

GM = 398600.4415e9
EPOCH = 59000.5
SITE = (np.deg2rad(35.3), np.deg2rad(-106.4), 1630.0)
SEED_ERROR = np.array([3200.0, -1850.0, 900.0, 4.2, -2.5, 1.7])


def terrestrial(epochs):
    # Synthetic EOP: zero polar motion, UT1 = UTC, TAI - UTC = 37 seconds.
    return erfa.c2t06a(2400000.5, epochs + 69.184 / 86400, 2400000.5, epochs, 0, 0)


def observed(epochs, positions):
    latitude, longitude, height = SITE
    station = erfa.gd2gc(1, longitude, latitude, height)
    dx, dy, dz = (np.einsum("nij,nj->ni", terrestrial(epochs), positions) - station).T
    east = dy * np.cos(longitude) - dx * np.sin(longitude)
    radial = dx * np.cos(longitude) + dy * np.sin(longitude)
    north = dz * np.cos(latitude) - radial * np.sin(latitude)
    up = radial * np.cos(latitude) + dz * np.sin(latitude)
    distance = np.sqrt(dx**2 + dy**2 + dz**2)
    return np.column_stack((np.arctan2(east, north), np.arcsin(up / distance), distance))


@pytest.fixture
def circular_pass():
    latitude, longitude, height = SITE
    station = erfa.gd2gc(1, longitude, latitude, height)
    east = np.array([-np.sin(longitude), np.cos(longitude), 0])
    north = np.cross(station / np.linalg.norm(station), east)
    radial = station / np.linalg.norm(station) + 0.06 * north
    to_inertial = terrestrial(EPOCH).T
    radial = to_inertial @ (radial / np.linalg.norm(radial))
    tangential = to_inertial @ east
    radius = 7200000.0
    state = np.r_[radius * radial, np.sqrt(GM / radius) * tangential]
    epochs = EPOCH + np.arange(-360.0, 361, 60) / 86400
    angle = np.sqrt(GM / radius**3) * (epochs - EPOCH) * 86400
    positions = radius * (np.outer(np.cos(angle), radial) + np.outer(np.sin(angle), tangential))
    eop = np.zeros((13, 3))
    eop[3] = [58999, 59000, 59001]
    eop[12] = 37
    params = AuxParam(Mjd_UTC=EPOCH, Cnm=np.ones((1, 1)), Snm=np.zeros((1, 1)), eopdata=eop, n_a=0, m_a=0)
    return epochs, observed(epochs, positions), state, params


@pytest.mark.parametrize("channels", [2, 3], ids=["angles-only", "angles-and-range"])
def test_recovers_circular_orbit(circular_pass, channels):
    epochs, measurements, truth, params = circular_pass
    obs = measurements[:, :channels].copy()
    sigma = np.tile([1e-5, 1e-5, 2.0][:channels], (len(epochs), 1))
    if channels == 3:
        # This range is known to be unreliable. It should retain its large
        # physical residual without pulling the state off the circular orbit.
        obs[0, 2] += 1800.0
        sigma[0, 2] = 1e8
    result = fit_orbit(
        epochs[::-1], obs[::-1], site=SITE, sigma=sigma[::-1], initial_state=truth + SEED_ERROR, params=params
    )
    assert result.converged, result.message
    assert_allclose(result.state[:3], truth[:3], rtol=0, atol=0.02)
    assert_allclose(result.state[3:], truth[3:], rtol=0, atol=5e-5)
    assert result.weighted_rms < result.initial_weighted_rms * 1e-5
    assert np.max(abs(result.residuals[:, :2])) < 1e-8
    if channels == 3:
        assert result.residuals[-1, 2] == pytest.approx(1800, abs=0.01)


def test_iteration_limit_returns_residuals_of_last_state(circular_pass):
    epochs, measurements, truth, params = circular_pass
    sigma = np.array([1e-5, 1e-5, 2.0])
    result = fit_orbit(
        epochs,
        measurements,
        site=SITE,
        sigma=sigma,
        initial_state=truth + SEED_ERROR,
        params=params,
        max_iterations=1,
    )
    assert result.iterations == 1 and not result.converged

    def two_body(t, state):
        return np.r_[state[3:], -GM * state[:3] / np.linalg.norm(state[:3]) ** 3]

    positions = []
    for seconds in (epochs - EPOCH) * 86400:
        if seconds == 0:
            positions.append(result.state[:3])
        else:
            path = solve_ivp(two_body, (0, seconds), result.state, method="DOP853", rtol=1e-12, atol=1e-10)
            positions.append(path.y[:3, -1])
    expected = measurements - observed(epochs, np.array(positions))
    expected[:, 0] = np.arctan2(np.sin(expected[:, 0]), np.cos(expected[:, 0]))
    assert_allclose(result.residuals[:, :2], expected[:, :2], rtol=0, atol=2e-9)
    assert_allclose(result.residuals[:, 2], expected[:, 2], rtol=0, atol=0.002)
    assert result.weighted_rms == pytest.approx(np.sqrt(np.mean((result.residuals / sigma) ** 2)))


def test_repeated_measurement_cannot_determine_velocity(circular_pass):
    epochs, measurements, state, params = circular_pass
    at_epoch = epochs == EPOCH
    with pytest.raises(ValueError, match="rank deficient"):
        fit_orbit(
            np.repeat(epochs[at_epoch], 3),
            np.repeat(measurements[at_epoch], 3, axis=0),
            site=SITE,
            sigma=[1e-5, 1e-5, 2.0],
            initial_state=state,
            params=params,
        )


def test_fits_from_angles_at_an_epoch_other_than_the_middle(circular_pass):
    from dataclasses import replace

    epochs, measurements, truth, params = circular_pass
    # The requested state is at the first sighting, not the Double-R estimate's epoch.
    seconds = (epochs[0] - EPOCH) * 86400
    n = np.sqrt(GM / np.linalg.norm(truth[:3]) ** 3)
    expected = np.r_[
        np.cos(n * seconds) * truth[:3] + np.sin(n * seconds) * truth[3:] / n,
        -n * np.sin(n * seconds) * truth[:3] + np.cos(n * seconds) * truth[3:],
    ]
    fit = fit_orbit(
        epochs, measurements[:, :2], site=SITE, sigma=[1e-5, 1e-5], params=replace(params, Mjd_UTC=epochs[0])
    )
    assert fit.converged
    assert fit.epoch_mjd_utc == epochs[0]
    assert_allclose(fit.state[:3], expected[:3], atol=0.02, rtol=0)
    assert_allclose(fit.state[3:], expected[3:], atol=5e-5, rtol=0)
