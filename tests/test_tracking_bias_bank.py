import numpy as np
import pytest
from numpy.testing import assert_allclose

from lsq_iod.tracking.bias_bank import FEATURE_DIM, choose, class_weights, components, start, step, token
from lsq_iod.tracking.types import Look, Sighting


def optical(time, station, residual=(0, 0), sigma=1e-6):
    h = np.array([[1, 0, 0, time, 0, 0], [0, 1, 0, 0, time, 0]]) / 1e6
    return Sighting(Look(time, station, "optical", h, np.full(2, sigma)), np.asarray(residual) / 1e6)


def pre_alert():
    bank = start()
    for t in (-60, -30, 0):
        bank = step(bank, optical(t, 0))
    return bank


def test_first_sighting_cannot_separate_the_three_anomalous_causes():
    before = pre_alert()
    assert_allclose(class_weights(before), np.full(4, 0.25))
    alert = optical(20, 1, (80, 0))
    observed = token(before, alert, surprise=True)
    assert observed.shape == (FEATURE_DIM,) and np.isfinite(observed).all()
    bank = step(before, alert, surprise=True)
    assert_allclose(class_weights(bank)[1:], np.full(3, 1 / 3), atol=1e-12)
    _, mu, _ = components(bank)
    assert_allclose(mu[1, 3], mu[3:, 3], atol=1e-10)
    assert mu[2, 3] > 3.9 and mu[1, 3] < 0.01

    # A different telescope sees the same clean likelihood under both sensor-fault causes.
    clear_elsewhere = class_weights(step(bank, optical(40, 0)))
    assert_allclose(clear_elsewhere[[1, 3]], [0.5, 0.5], atol=1e-12)
    assert class_weights(step(bank, optical(40, 1, (80, 0))))[3] > 0.999
    assert class_weights(step(bank, optical(40, 0, (160, 0))))[2] > 0.999


def test_expiry_is_inferred_within_the_learned_bias_class():
    bank = step(pre_alert(), optical(20, 1, (80, 0)), surprise=True)
    # At 45 s after the alert, only the shortest bias has expired.
    post = step(bank, optical(65, 1, (80, 0)))
    p, _, _ = components(post, [0.1, 0.2, 0.3, 0.4])
    assert_allclose(p, [0.1, 0.2, 0.3, 0, 0.2, 0.2], atol=1e-12)


def test_persistent_orbit_marginal_matches_joint_batch_conditioning():
    # Analytical marginal with a shared pointing error integrated out. Its
    # off-diagonal noise blocks distinguish it from independently widening R.
    readings = [optical(20, 1, (80, 30), 2e-5), optical(40, 1, (82, 27), 2e-5), optical(48, 0, (0, 0), 2e-5)]
    p0 = np.diag([150**2] * 3 + [0.75**2] * 3)
    h = np.vstack([s.look.H for s in readings])
    noise = np.diag(np.concatenate([s.look.sigma**2 for s in readings]))
    j = readings[0].look.H[:, 3:] * 5.0
    shared = np.vstack([np.eye(2), np.eye(2), np.zeros((2, 2))]) @ j
    K = np.linalg.solve(h @ p0 @ h.T + noise + shared @ shared.T, h @ p0).T
    expected = K @ np.concatenate([s.residual for s in readings])
    p_expected = p0 - K @ h @ p0
    bank = start()
    for i, obs in enumerate(readings):
        bank = step(bank, obs, surprise=i == 0)
    _, means, covs = components(bank)
    for mean, cov in zip(means[3:], covs[3:]):
        assert_allclose(mean, expected, rtol=1e-10, atol=1e-9)
        assert_allclose(cov, p_expected, rtol=1e-10, atol=1e-9)


def test_equal_precision_looks_disagree_only_when_one_station_may_be_biased():
    bank = step(pre_alert(), optical(20, 1, (80, 0)), surprise=True)
    offers = (optical(44, 1).look, optical(44, 0).look)
    future = np.hstack((np.eye(3), 60 * np.eye(3)))
    assert choose(bank, offers, future, [0, 0, 0, 1]) == 1
    assert choose(bank, offers[::-1], future, [0, 0, 0, 1]) == 0
    assert choose(bank, offers, future, [1, 0, 0, 0]) == 0  # Neither station has a bias here.
    with pytest.raises(ValueError, match="after"):
        choose(bank, (optical(19, 0).look,), future)
