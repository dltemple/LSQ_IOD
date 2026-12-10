from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from lsq_iod.tracking.filters import FEATURE_DIM, advance_bank, features, forecast, robust_fit, start_bank
from lsq_iod.tracking.types import Look, Sighting


def range_look(time, residual, sigma=1.0):
    # Short-arc scalar analogue: range error = epoch position + time * epoch velocity.
    return Sighting(
        Look(time, 0, "radar", np.array([[1, 0, 0, time, 0, 0]], dtype=float), np.array([sigma])),
        np.array([residual]),
    )


def test_clean_bank_conditions_on_a_mixed_unit_sensor():
    # One prior standard deviation in three independent physical directions.
    h = np.array([[1e-6, 0, 0, 0, 0, 0], [0, 2e-6, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]])
    sigma = np.array([150e-6, 300e-6, 150])
    obs = Sighting(Look(0.0, 1, "radar", h, sigma), h[:, :3] @ [300, -120, 50])
    bank = advance_bank(start_bank(), obs)
    assert_allclose(bank.weights, np.full(3, 1 / 3))
    assert_allclose(bank.means, np.tile([150, -60, 25, 0, 0, 0], (3, 1)))
    assert_allclose(bank.covs[0], np.diag([11250] * 3 + [0.75**2] * 3))


def test_identical_surprise_leaves_two_orbits_until_the_next_look():
    bank = start_bank()
    for t in (-60, -30, 0):
        bank = advance_bank(bank, range_look(t, 0))

    ambiguous = range_look(25, 125)
    token = features(bank, ambiguous, surprise=True)
    assert token.shape == (FEATURE_DIM,) and np.isfinite(token).all()
    bank = advance_bank(bank, ambiguous, surprise=True)
    assert_allclose(bank.weights[1:], [0.5, 0.5], atol=1e-10)
    assert bank.means[2, 3] > 4.9 and abs(bank.means[1, 3]) < 0.01

    # The forecast must include the separation of the coasting and burned orbits.
    h = np.hstack([np.eye(3), 100 * np.eye(3)])
    coast, coast_cov = forecast(bank, h, weights=[0, 1, 0])
    burn, burn_cov = forecast(bank, h, weights=[0, 0, 1])
    mean, cov = forecast(bank, h)
    assert_allclose(mean, (coast + burn) / 2)
    assert_allclose(cov, (coast_cov + burn_cov) / 2 + np.outer(coast - burn, coast - burn) / 4)
    assert advance_bank(bank, range_look(50, 0)).weights[1] > 0.99
    assert advance_bank(bank, range_look(50, 250)).weights[2] > 0.99


def test_huber_baseline_bounds_the_shift_from_a_single_extreme_reading():
    clean, close_cov = robust_fit((range_look(0, 10),), surprise=1)
    large, far_cov = robust_fit((range_look(0, 3000),), surprise=1)
    huge, _ = robust_fit((range_look(0, 30000),), surprise=1)
    assert 9 < clean[0] < 10
    assert 350 < large[0] < 400
    assert_allclose(large, huge)
    assert far_cov[0, 0] > close_cov[0, 0]


def test_gate_features_do_not_depend_on_absolute_station_identifiers():
    # Sites differ between train and test. Relabeling the same network should
    # leave measurement features unchanged, while a real geometry change must not.
    first = range_look(0, 0)
    bank = advance_bank(start_bank(), first)
    renamed = replace(bank, last_station=83)
    later = range_look(10, 15)
    renamed_later = Sighting(replace(later.look, station=83), later.residual)
    assert_allclose(features(bank, later), features(renamed, renamed_later))
    assert not np.allclose(
        features(bank, later), features(bank, Sighting(replace(later.look, H=-later.look.H), later.residual))
    )
