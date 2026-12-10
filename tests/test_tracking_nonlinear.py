import numpy as np
import pytest
from numpy.polynomial.hermite import hermgauss
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from lsq_iod.gravity import GM
from lsq_iod.tracking.nonlinear import nonlinear_forecast
from lsq_iod.tracking.sim import _circular_map


def test_nonlinear_mixture_captures_radial_curvature_after_one_revolution():
    radius = 7_000_000.0
    nominal = np.array([radius, 0, 0, 0, np.sqrt(GM / radius), 0])
    period = 2 * np.pi * np.sqrt(radius**3 / GM)
    weights = np.array([0.3, 0.7])
    means = np.zeros((2, 6))
    means[:, 4] = [-0.5, 1.8]
    covs = np.zeros((2, 6, 6))
    covs[:, 4, 4] = [0.75**2, 5.0**2]

    def two_body(_, state):
        r = state[:3]
        return np.r_[state[3:], -GM * r / np.linalg.norm(r) ** 3]

    # Independent reference: numerical ODE integration with nine quadrature
    # points along the only uncertain coordinate (along-track epoch velocity).
    nodes, mass = hermgauss(9)
    ref_positions = []
    for mean, variance in zip(means, covs[:, 4, 4], strict=True):
        for node in nodes:
            initial = nominal + mean
            initial[4] += np.sqrt(2 * variance) * node
            sol = solve_ivp(two_body, (0, period), initial, method="DOP853", rtol=1e-13, atol=1e-9)
            assert sol.success
            ref_positions.append(sol.y[:3, -1] - nominal[:3])
    ref_mass = np.outer(weights, mass / np.sqrt(np.pi)).ravel()
    ref_mean = ref_mass @ ref_positions
    residuals = np.asarray(ref_positions) - ref_mean
    ref_cov = residuals.T @ (ref_mass[:, None] * residuals)

    mean, cov = nonlinear_forecast(nominal, period, weights, means, covs)
    # A tangent-line forecast misses both the inward displacement and radial
    # uncertainty in this maneuver. The orbit bends away from that line.
    assert mean[0] < -400 and np.sqrt(cov[0, 0]) > 700
    assert_allclose(mean, ref_mean, rtol=0, atol=1e-3)
    assert_allclose(cov, ref_cov, rtol=1e-4, atol=1e-7)


def test_small_perturbations_recover_the_linearized_mixture_forecast():
    radius = 7_200_000.0
    nominal = np.r_[[radius, 0, 0], np.sqrt(GM / radius) * np.array([0.0, 0.6, 0.8])]
    horizon = np.sqrt(radius**3 / GM) * 2.3
    transform = _circular_map(nominal, np.array([horizon]))[0]
    weights = np.array([0.45, 0.55])
    means = np.array([[0.21, -0.31, 0.09, 6e-5, 1e-4, 8e-5], [-0.1, 0.08, 0.12, -4e-5, 9e-5, 2e-5]])
    root = np.diag([0.11, 0.08, 0.10, 0.00009, 0.00007, 0.00011])
    root[3, 0], root[2, 1] = 0.00003, 0.02
    covs = np.stack([root @ root.T, 0.6 * (root @ root.T)])
    linear = means @ transform.T
    expected = weights @ linear
    centered = linear - expected
    expected_cov = transform @ np.einsum("k,kij->ij", weights, covs) @ transform.T
    expected_cov += centered.T @ (weights[:, None] * centered)

    mean, cov = nonlinear_forecast(nominal, horizon, weights, means, covs)
    assert_allclose(mean, expected, atol=2e-6, rtol=0)
    assert_allclose(cov, expected_cov, atol=2e-6, rtol=1e-5)


def test_positive_probability_of_unbound_orbit_is_not_silently_dropped():
    radius = 7_000_000.0
    nominal = np.array([radius, 0, 0, 0, np.sqrt(GM / radius), 0])
    means = np.zeros((2, 6))
    means[1, 4] = 8000
    covs = np.zeros((2, 6, 6))
    with pytest.raises(ValueError, match="bound elliptic"):
        nonlinear_forecast(nominal, 50, [0.99, 0.01], means, covs)
    mean, cov = nonlinear_forecast(nominal, 50, [1, 0], means, covs)
    assert_allclose(mean, 0, atol=1e-8)
    assert_allclose(cov, 0, atol=1e-12)
