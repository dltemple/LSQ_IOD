from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from lsq_iod.model import read_harmonics
from lsq_iod.tracking.sentinel import DAY, Archive, _position_summary, fit_and_lock, score_locked
from lsq_iod.tracking.sentinel_physics import fit_prefix, initial_state, osculating_period, propagate
from lsq_iod.tracking.sentinel_transfer import _previous_fix

STUDY = Path(__file__).resolve().parents[1] / "docs/tracking/observatory"


def test_forecast_uses_only_the_earlier_hour_and_converges_with_smaller_integrator_steps():
    arc = Archive(STUDY / "sentinel-data")
    t, p = arc.prefix(3600)
    old = initial_state(t, p, 3600)
    with pytest.raises(ValueError, match="future"):
        initial_state(np.r_[t, 3630.0], np.vstack((p, p[-1])), 3600.0)
    arc.positions[arc.times > 3600] += 400_000
    np.testing.assert_array_equal(initial_state(*arc.prefix(3600), 3600), old)
    state, q = fit_prefix(t, p, 3600, arc.env, "degree-36")
    period = osculating_period(old)
    answers = [
        propagate(state, 3600, period, arc.env, "degree-36", q, max_step=step)(3600 + period)[:3]
        for step in (45.0, 90.0)
    ]
    assert np.linalg.norm(answers[0] - answers[1]) < 0.05


def test_high_degree_field_has_the_same_low_degree_coefficients_as_repository_gravity():
    resource = files("lsq_iod").joinpath("data")
    with (
        resource.joinpath("itg_grace03.txt").open() as a,
        resource.joinpath("itg_grace03_36.txt").open() as b,
    ):
        for low, high in zip(read_harmonics(a, 11), read_harmonics(b, 37), strict=True):
            np.testing.assert_allclose(low, high[:11, :11], atol=1e-16, rtol=1e-10)


def test_each_forecast_horizon_counts_on_its_own_target_day():
    error = {"error_m": 1.0, "rtn_m": [1.0, 0.0, 0.0]}
    row = {
        "origin_s": DAY - 3600.0,
        "period_s": 6040.0,
        "models": {"degree-36": {"errors": dict.fromkeys(("10min", "60min", "revolution"), error)}},
    }
    first, second = (_position_summary([row], "degree-36", target_day=d) for d in (0, 1))
    assert [first[k]["n"] for k in ("10min", "60min", "revolution")] == [1, 0, 0]
    assert [second[k]["n"] for k in ("10min", "60min", "revolution")] == [0, 1, 1]


def test_transfer_velocity_at_a_cutoff_cannot_see_later_gnss_fixes():
    arc = Archive(STUDY / "sentinel-data")
    cutoff = DAY - 12.3
    state = _previous_fix(arc, cutoff)
    arc.positions[arc.times > cutoff] = 0.0
    np.testing.assert_array_equal(_previous_fix(arc, cutoff), state)


def test_new_month_cannot_reselect_model_and_calibration_data_cannot_count_as_replication(tmp_path):
    with pytest.raises(ValueError, match="only February"):
        fit_and_lock(tmp_path, STUDY / "sentinel-data-may")
    with pytest.raises(ValueError, match="registered follow-ups"):
        score_locked(tmp_path, STUDY / "sentinel-data", STUDY / "sentinel/reference", replication=True)
    arc = Archive(STUDY / "sentinel-data-may")
    arc.data["orbit_ecef_m"][0, 1] += 0.01
    altered = tmp_path / "other-series.npz"
    np.savez_compressed(altered, **arc.data)
    with pytest.raises(ValueError, match="registered product"):
        score_locked(tmp_path, altered, STUDY / "sentinel/reference", replication=True)
