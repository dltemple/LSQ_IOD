from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp

from lsq_iod.examples import load_example
from lsq_iod.gravity import GM, REFERENCE_RADIUS, acceleration_harmonic
from lsq_iod.tracking.residual_experiment import _calibrate, _scores
from lsq_iod.tracking.residual_models import classical_profiles
from lsq_iod.tracking.residual_sim import BINS, forecast, gravity, simulate, tokens


def test_j2_forecast_matches_independent_harmonic_ode_and_retrograde_force():
    params = replace(load_example("radar")[-1], n_a=2, m_a=0)
    r = REFERENCE_RADIUS + 410_000
    state = np.array([r, 0, 0, 0, np.sqrt(GM / r) * 0.8, np.sqrt(GM / r) * 0.6])
    period = 2 * np.pi * np.sqrt(r**3 / GM)
    xx = np.array([[r, 0, 0], [0, 0.8 * r, 0.6 * r], [0.0, 0.0, r]])
    expected = np.stack([acceleration_harmonic(x, np.eye(3), params) for x in xx])
    np.testing.assert_allclose(gravity(xx), expected, rtol=2e-14, atol=1e-14)

    def reference(_, x):
        a = acceleration_harmonic(x[:3], np.eye(3), params) - 6.1e-6 * x[3:] / np.linalg.norm(x[3:])
        return np.r_[x[3:], a]

    target = solve_ivp(reference, (0, period), state, method="DOP853", rtol=2e-13, atol=1e-9)
    estimate = forecast(state[None], np.array([period]), np.full((1, BINS), 6.1))[0]
    assert target.success
    np.testing.assert_allclose(estimate[:3], target.y[:3, -1], rtol=0, atol=0.16)
    np.testing.assert_allclose(estimate[3:], target.y[3:, -1], rtol=0, atol=0.00018)


def test_unseen_blackout_forcing_cannot_change_prefix_or_forecast():
    constant = simulate("train", 4, 117, stress="constant")
    changed = simulate("train", 4, 117, stress="unexpected")
    np.testing.assert_array_equal(constant.fixes, changed.fixes)
    assert np.min(np.linalg.norm(constant.target_position - changed.target_position, axis=1)) > 10
    x, y = (tokens(arc.fixes, arc.periods) for arc in (constant, changed))
    for name in ("constant-2", "periodic-1", "trend-1"):
        np.testing.assert_array_equal(classical_profiles(x, name, None), classical_profiles(y, name, None))


def test_fitted_drag_uses_only_the_observed_work_to_recover_periodic_forcing():
    turns = (np.arange(48) + 0.5) / 24
    tape = np.zeros((2, 48, 7))
    tape[..., 0] = 3.2 + 1.1 * np.sin(2 * np.pi * turns) - 0.48 * np.cos(4 * np.pi * turns)
    horizon = (np.arange(12) + 0.5) / 12
    integrated = (
        3.2
        + 1.1 * np.sinc(1 / 12) * np.sin(2 * np.pi * horizon)
        - 0.48 * np.sinc(2 / 12) * np.cos(4 * np.pi * horizon)
    )
    fit = classical_profiles(tape, "periodic-2", None)
    np.testing.assert_allclose(fit[0], integrated, atol=0.002)
    tape[..., 0] = 3.2
    np.testing.assert_allclose(classical_profiles(tape, "constant-2", None)[0], 3.2, atol=1e-12)


def test_region_shape_and_quantile_use_disjoint_calibration_halves():
    rng = np.random.default_rng(46)
    e = rng.normal(size=(256, 3)) * [2.0, 7.0, 1.0]
    c = _calibrate(e)
    enlarged = e.copy()
    enlarged[128:] *= 3
    d = _calibrate(enlarged)
    np.testing.assert_array_equal(c["rtn_second_moment_m2"], d["rtn_second_moment_m2"])
    assert np.isclose(d["mahalanobis2_cut"], 9 * c["mahalanobis2_cut"])
    score = _scores(e[128:], c, None)
    assert score["covered"] == 117 and score["n"] == 128
