import numpy as np
from numpy.testing import assert_allclose
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from lsq_iod.constants import Constants
from lsq_iod.gravity import GM
from lsq_iod.tracking.blind_bank import BlindTracker
from lsq_iod.tracking.blind_sim import DRIFT_RATES, OFFSET_STD_RAD
from lsq_iod.tracking.filters import IMPULSE_STD_MPS, POSITION_STD_M, VELOCITY_STD_MPS
from lsq_iod.tracking.sim import _circular_map
from lsq_iod.tracking.types import Look, Sighting

RADIUS = 7_000_000.0
SPEED = np.sqrt(GM / RADIUS)
NOMINAL = np.array([RADIUS, 0, 0, 0, SPEED, 0])


def _optical(t, site, value=(0, 0)):
    sigma = np.full(2, 4 * Constants.AS2R)
    return Sighting(Look(t, site, "optical", np.zeros((2, 6)), sigma), np.asarray(value) * Constants.AS2R)


def test_blind_bank_likelihood_matches_batch_marginal_over_both_possible_fault_sites():
    onset, rate = 10.0, DRIFT_RATES[1]
    data = [_optical(4, 0), _optical(15, 1, (25, 4)), _optical(20, 0, (0, 2)), _optical(40, 1, (27, 12))]
    tracker = BlindTracker(NOMINAL, known_onset=onset, rates=(rate,))
    sequential = tracker.observe(data[0])
    assert_allclose(tracker.probabilities, [1, 0, 0, 0])
    for s in data[1:]:
        sequential += tracker.observe(s)

    y = np.concatenate([s.residual for s in data])
    clean = np.diag(np.concatenate([s.look.sigma**2 for s in data]))
    covs = [clean, clean]  # Geometry zero isolates the fault models: a burn cannot move these readings.
    for site in (0, 1):
        ids = [i for i, s in enumerate(data) if s.look.station == site and s.look.time_s >= onset]
        single = np.zeros((len(data), len(data)))
        single[ids[0], ids[0]] = OFFSET_STD_RAD**2
        ages = np.array([data[i].look.time_s - onset for i in ids])
        walk = np.zeros_like(single)
        walk[np.ix_(ids, ids)] = OFFSET_STD_RAD**2 + rate * np.minimum.outer(ages, ages)
        covs.extend(clean + np.kron(x, np.eye(2)) for x in (single, walk))
    joint = np.log([0.25, 0.25, 0.125, 0.125, 0.125, 0.125]) + [
        multivariate_normal.logpdf(y, cov=c) for c in covs
    ]
    expected_ll = logsumexp(joint)
    prob = np.exp(joint - expected_ll)
    assert_allclose(sequential, expected_ll, atol=1e-11)
    assert_allclose(tracker.probabilities, [prob[0], prob[2] + prob[4], prob[1], prob[3] + prob[5]])


def test_forecasting_the_next_look_is_causal_and_rates_apply_only_to_that_telescope():
    a, b = (BlindTracker(NOMINAL, rates=(0.0,), known_onset=8.0) for _ in range(2))
    s = _optical(12, 1, (90, -30))
    for tracker in (a, b):
        tracker.observe(s)
        tracker.observe(_optical(18, 0))
    look = _optical(42, 1).look
    q = DRIFT_RATES[-1]
    _, _, c0 = a.measurement_components(look, rate=0)
    _, _, cq = a.measurement_components(look, rate=q)
    # Seeing the other telescope at t=18 cannot reset the t=12 site's process clock.
    assert_allclose(np.max(cq[:, 0, 0] - c0[:, 0, 0]), 30 * q)
    assert_allclose(a.predict_measurement(_optical(42, 0).look)[0], 0)
    assert a.predict_measurement(look)[0][0] > 30 * Constants.AS2R
    a.predict_measurement(_optical(87, 1).look, rate=999 * q)
    new = _optical(24, 1, (88, -29))
    assert_allclose(a.observe(new), b.observe(new))
    assert_allclose(a.probabilities, b.probabilities)
    assert a.probabilities[3] > 0.99


def test_between_reading_impulse_matches_forward_solution_at_the_event_epoch():
    onset = 63.5
    tracker = BlindTracker(NOMINAL, known_onset=onset)
    prior = np.diag([POSITION_STD_M**2] * 3 + [VELOCITY_STD_MPS**2] * 3)
    phase = onset * SPEED / RADIUS
    at_event = np.array(
        [RADIUS * np.cos(phase), RADIUS * np.sin(phase), 0, -SPEED * np.sin(phase), SPEED * np.cos(phase), 0]
    )
    # Independent forward solution starting at the burn; the tracker uses a
    # backward impulse map at pass start. Position cannot jump at the burn.
    direction = np.array([0.3, -0.4, np.sqrt(0.75)])
    for t in (onset - 3, onset, onset + 33):
        h = direction[None] @ _circular_map(NOMINAL, np.array([t]))[0]
        look = Look(t, 2, "radar", h, np.array([5.0]))
        mu, cov = tracker.predict_measurement(look)
        assert_allclose(mu, 0)
        expected = (h @ prior @ h.T).item() + 25
        if t >= onset:
            forward = direction @ _circular_map(at_event, np.array([t - onset]))[0, :, 3:]
            expected += 0.25 * IMPULSE_STD_MPS**2 * (forward @ forward)
        assert_allclose(cov.item(), expected, rtol=2e-8)
    pos, cov = tracker.forecast(0.0)
    assert_allclose(pos, 0, atol=1e-8)
    assert_allclose(cov, prior[:3, :3], atol=1e-5)


def test_certain_burn_on_several_plausible_epochs_is_a_valid_probability():
    from lsq_iod.tracking.blind_sim import simulate_blind

    for ep in simulate_blind("train", 8, 34003)[2::4]:
        tracker = BlindTracker(ep.nominal_state)
        for sight in ep.sightings():
            tracker.observe(sight)
            p = tracker.probabilities
            assert np.all((0 <= p) & (p <= 1))
            assert_allclose(p.sum(), 1)
