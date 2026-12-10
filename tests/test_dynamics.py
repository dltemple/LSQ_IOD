from importlib.resources import files

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from lsq_iod.eop import elapsed_seconds, iers
from lsq_iod.frames import j2000_eci
from lsq_iod.gravity import GM, REFERENCE_RADIUS, acceleration_harmonic, acceleration_iers, variable_equations
from lsq_iod.model import AuxParam, read_harmonics


def orientation(days):
    data = np.zeros((13, len(days)))
    data[3] = days
    data[12] = 37.0
    return data


def test_eop_interpolation_across_leap_second_and_disjoint_records():
    eop = orientation([57753, 57754, 59000])
    eop[12] = [36, 37, 37]
    eop[6] = [-0.408, 0.591, -0.10]
    eop[4] = [0.1, 0.2, 0.3]
    dut1, dat, xp, *_ = iers(eop, 57753.5)
    assert_allclose([dut1, dat, xp], [-0.4085, 36, np.deg2rad(0.15 / 3600)])
    assert_allclose(iers(eop, 57754)[0], 0.591)
    assert elapsed_seconds(57753.5, 57754.0, eop) == 43200.5
    assert iers(eop, 59000)[0] == -0.10
    with pytest.raises(ValueError, match="EOP coverage"):
        iers(eop, 57754.5)
    with pytest.raises(ValueError, match="EOP coverage"):
        iers(eop, 58999)


def test_rotation_matches_erfa_published_c2t06a_reference():
    # ERFA t_c2t06a: both TT and UT1 equal MJD 53736, with xp/yp in radians.
    # https://github.com/liberfa/erfa/blob/master/src/t_erfa_c.c
    eop = orientation([53735, 53736])
    eop[12] = 32
    eop[6] = 64.184  # Synthetic DUT1 makes TT = UT1 in this reference case.
    eop[4:6] = np.rad2deg([[2.55060238e-7], [1.860359247e-6]]) * 3600
    expected = np.array(
        [
            [-0.18103321283058973, 0.9834769806938592, 0.00006555550962998437],
            [-0.9834768134136215, -0.18103322036491308, 0.0005749800844905594],
            [0.0005773474024748546, 0.00003961816829632691, 0.9999998325501748],
        ]
    )
    # A scalar input MJD of this magnitude has a resolution of ~0.63 microseconds.
    assert_allclose(j2000_eci(53736 - 64.184 / 86400, eop), expected, rtol=0, atol=3e-11)


@pytest.mark.parametrize("degree", [0, 2])
def test_axisymmetric_gravity_matches_closed_form(degree):
    eop = orientation([59000, 59001])
    j2 = 1.08262668e-3 if degree == 2 else 0.0
    c = np.zeros((degree + 1, 1))
    c[0, 0] = 1.0
    if degree == 2:
        c[2, 0] = -j2 / np.sqrt(5)
    params = AuxParam(59000, eop, c, np.zeros_like(c), degree, 0)
    r = np.array([5e6, 0, 5e6])
    d = np.linalg.norm(r)
    f = 5 * (r[2] / d) ** 2
    expected = -GM * r / d**3 + 1.5 * j2 * GM * REFERENCE_RADIUS**2 / d**5 * r * [f - 1, f - 1, f - 3]
    assert_allclose(acceleration_harmonic(r, np.eye(3), params), expected, atol=4e-14, rtol=0)


@pytest.mark.parametrize("r", [[1e6, -4e6, 6e6], [0, 0, 7e6], [0, 0, -7e6]])
def test_non_zonal_harmonics_match_cartesian_quadrupole(r):
    r = np.array(r)
    c, s = np.zeros((2, 3, 3))
    c[0, 0] = 1
    c[2, 1:], s[2, 1:] = [1e-3, -2e-3], [1.5e-3, 3e-3]
    params = AuxParam(59000, orientation([59000]), c, s, 2, 2)
    # U_2 = GM * R² * (r.T @ Q @ r) / |r|^5 for these fully normalized terms.
    q = (
        np.sqrt(15)
        / 2
        * np.array(
            [
                [c[2, 2], s[2, 2], c[2, 1]],
                [s[2, 2], -c[2, 2], s[2, 1]],
                [c[2, 1], s[2, 1], 0],
            ]
        )
    )
    d = np.linalg.norm(r)
    expected = -GM * r / d**3 + GM * REFERENCE_RADIUS**2 * (2 * (q @ r) / d**5 - 5 * (r @ q @ r) * r / d**7)
    assert_allclose(acceleration_harmonic(r, np.eye(3), params), expected, atol=9e-14, rtol=0)


def test_transition_predicts_perturbation_through_leap_midnight():
    eop = orientation([57753, 57754, 57755])
    eop[12] = [36, 37, 37]
    eop[6] = [-0.408, 0.591, 0.590]
    epoch = 57753 + (86401 - 45) / 86401
    c, s = np.zeros((2, 3, 3))
    c[0, 0], c[2, 0], s[2, 2] = 1.0, -4.8e-4, 1e-3
    params = AuxParam(epoch, eop, c, s, 2, 2)
    state = np.array([7.0e6, 1.4e6, 1.1e6, -1.2e3, 7.0e3, 1.5e3])
    t = elapsed_seconds(epoch, 57754, eop)
    midnight_force = acceleration_harmonic(state[:3], j2000_eci(57754, eop), params)
    assert_allclose(acceleration_iers(t, state, params)[3:], midnight_force, atol=2e-13, rtol=0)

    def propagate(rhs, y):
        sol = solve_ivp(rhs, (0, 180), y, method="DOP853", rtol=1e-11, atol=1e-10)
        assert sol.success
        return sol.y[:, -1]

    def state_rate(t, y):
        return acceleration_iers(t, y, params)

    augmented = np.r_[state, np.eye(6).ravel(order="F")]
    combined = propagate(lambda t, y: variable_equations(y, t, params), augmented)
    assert_allclose(combined[:6], propagate(state_rate, state), rtol=1e-11)
    perturbation = np.array([3.0, -1.0, 2.0, 0.02, 0.01, -0.03])
    measured = (propagate(state_rate, state + perturbation) - propagate(state_rate, state - perturbation)) / 2
    predicted = combined[6:].reshape(6, 6, order="F") @ perturbation
    assert_allclose(predicted, measured, atol=2e-6, rtol=0)


def test_itg_degree_ten_reproduces_upstream_gravity_reference():
    # The original DEInteg.py includes this reference acceleration, position and rotation.
    with files("lsq_iod").joinpath("data", "itg_grace03.txt").open() as stream:
        c, s = read_harmonics(stream, n_terms=11)
    params = AuxParam(58902, orientation([58902]), c, s)
    r = np.array([1336239.50545621, 6587021.79318692, 3703412.23573103])
    rotation = np.array(
        [
            [-0.980607647160568, 0.195972190026169, 0.00188230352570287],
            [-0.195971758558225, -0.980609453068139, 0.000412796563495542],
            [0.00192670127743121, 3.59131348130181e-05, 0.999998143264494],
        ]
    )
    expected = [-1.17836450218705, -5.80874917579615, -3.27321451291549]
    assert_allclose(acceleration_harmonic(r, rotation, params), expected, rtol=0, atol=5e-13)
