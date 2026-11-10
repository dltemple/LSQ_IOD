import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from lsq_iod.gravity import GM
from lsq_iod.tracking.sim import _circular_map, _network, _positions, _project, simulate


def test_kepler_truth_and_linear_reference_are_independent():
    radius = 7.2e6
    nominal = np.array([radius, 0, 0, 0, 0.6, 0.8])
    nominal[3:] *= np.sqrt(GM / radius)
    period = 2 * np.pi * np.sqrt(radius**3 / GM)
    times = np.array([0.0, 17.0, 96.0, period])
    actual = nominal + np.array([180, -120, 90, -3, 6, 4])

    def gravity(_, x):
        return np.r_[x[3:], -GM * x[:3] / np.linalg.norm(x[:3]) ** 3]

    integrated = solve_ivp(gravity, (0, period), actual, t_eval=times, method="DOP853", atol=1e-9, rtol=3e-14)
    assert integrated.success
    assert_allclose(_positions(actual, times), integrated.y[:3].T, atol=2e-5, rtol=0)
    # A small Cartesian displacement probes all six entries including the
    # conversion between inertial and rotating-frame velocity increments.
    delta = np.array([0.4, -0.3, 0.5, 0.001, 0.002, -0.003])
    finite = (_positions(nominal + delta, times) - _positions(nominal - delta, times)) / 2
    assert_allclose(_circular_map(nominal, times) @ delta, finite, atol=2e-6, rtol=0)


def test_optical_angles_range_and_visibility_at_a_station():
    # One metre sideways at a 500 km zenith range, then two metres radially.
    lines = np.array([[0, 0, 5e5], [1, 0, 5e5], [0, 0, 5e5 + 2]])
    map_at_epoch = np.column_stack((np.eye(3), np.zeros((3, 3))))
    h, angles = _project(lines, np.eye(3), map_at_epoch, "optical")
    assert_allclose(angles, [[np.arctan(1 / 5e5), 0], [0, 0]])
    assert_allclose(h[:, 0], [1 / 5e5, 0])
    h, ranges = _project(lines, np.eye(3), map_at_epoch, "radar")
    assert_allclose(ranges[:, 0], [1 / 1e6, 2], atol=5e-11)
    assert_allclose(h, [[0, 0, 1, 0, 0, 0]])
    lines[0] = [5e5, 0, 0]
    with pytest.raises(ValueError, match="below five degrees"):
        _project(lines, np.eye(3), map_at_epoch, "radar")


def test_paired_worlds_have_identical_evidence_until_surprise():
    for coast, fault, burn in np.reshape(simulate("test", 4, seed=7), (-1, 3)):
        assert (coast.mode, fault.mode, burn.mode) == (0, 1, 2)
        assert fault.orbit_id == burn.orbit_id == coast.orbit_id
        assert fault.surprise == len(fault.history) - 1
        assert_array_equal(coast.truth, fault.truth)
        assert np.linalg.norm(burn.truth - fault.truth) > 0
        for i, (a, b, c) in enumerate(zip(coast.history, fault.history, burn.history)):
            assert a.look is b.look is c.look
            if i <= fault.surprise:
                assert_array_equal(b.residual, c.residual)
            if i != fault.surprise:
                assert_array_equal(a.residual, b.residual)
            else:
                assert not np.array_equal(a.residual, b.residual)
        assert all(look.time_s > fault.history[-1].look.time_s for look in fault.offers)
        assert tuple(look.kind for look in fault.offers) == ("optical", "optical", "radar")
        for offer, a, b, c in zip(fault.offers, coast.outcomes, fault.outcomes, burn.outcomes):
            assert a.look is offer and b.look is offer and c.look is offer
            assert_array_equal(a.residual, b.residual)
            assert not np.array_equal(b.residual, c.residual)
            if offer.kind == "radar":
                assert 15 <= offer.sigma[0] <= 65
                assert_allclose(np.linalg.norm(offer.H[0, :3]), 1, atol=0.03)
            else:
                assert np.all(offer.sigma < 0.001)
                assert np.all(np.linalg.norm(offer.H[:, :3], axis=1) < 3e-6)


def test_splits_hold_out_station_networks_and_orbit_altitudes():
    regions = {
        "train": (31, (480, 620, 760), 40),
        "val": (-21, (525, 665, 805), 25),
        "test": (48, (555, 695, 835), 35),
    }
    ids = set()
    for split, (latitude, floors, span) in regions.items():
        rng = np.random.default_rng(25838)
        for _ in range(30):
            sites, altitude = _network(split, rng)
            assert abs(np.rad2deg(sites[0][0]) - latitude) < 1.0
            assert any(low <= altitude / 1000 <= low + span for low in floors)
        batch = simulate(split, 5, seed=21)
        split_ids = {episode.orbit_id for episode in batch}
        assert len(split_ids) == 5 and not split_ids & ids
        ids |= split_ids
        again = simulate(split, 1, seed=21)[0]
        assert_array_equal(again.truth, batch[0].truth)
        assert_array_equal(again.history[-1].residual, batch[0].history[-1].residual)

    with pytest.raises(ValueError, match="split"):
        simulate("unseen", 1)
