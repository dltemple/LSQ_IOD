import numpy as np
import pytest
from numpy.testing import assert_allclose

from lsq_iod.coordinates import station_geometry
from lsq_iod.examples import load_example
from lsq_iod.tracking.replay import linearize_sightings, replay_published


def test_real_sightings_cross_north_without_a_full_turn_residual():
    _, _, site, sigma, params = load_example("optical")
    times = [params.Mjd_UTC]
    stations, rotations = station_geometry(times, site, params.eopdata)
    az, el = np.deg2rad([-0.1, 30])
    ray = np.array([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)])
    state = np.r_[stations[0] + rotations[0].T @ (1.0e6 * ray), np.zeros(3)]
    opts = dict(params=params, site=site, sigma=sigma, reference_state=state)
    (sight,) = linearize_sightings(times, [[-az, el]], **opts)
    assert_allclose(sight.residual, [np.deg2rad(0.2), 0], atol=1e-13)
    # At the state epoch, moving a metre along the apparent azimuth tangent
    # changes the observed azimuth by 1 / (distance * cos(elevation)) rad.
    offset = rotations[0].T @ [np.cos(az), -np.sin(az), 0.0]
    assert_allclose(sight.look.H @ np.r_[offset, np.zeros(3)], [1e-6 / np.cos(el), 0], atol=1e-14)
    with pytest.raises(ValueError, match="elevation"):
        linearize_sightings(times, [[az, 2.0]], **opts)


def test_replay_preserves_the_independently_measured_forward_holdouts():
    cases = replay_published()["cases"]
    radar, optical = cases["radar"], cases["optical"]
    assert (radar["fit_rows"], radar["held_out_rows"]) == (15, 3)
    assert (optical["fit_rows"], optical["held_out_rows"]) == (34, 7)
    # Frozen-prefix outputs previously calculated with a separate state-only IVP.
    assert radar["frozen_prefix"]["range_rms_m"] == pytest.approx(18.80, abs=0.02)
    assert optical["frozen_prefix"]["sight_line_rms_arcsec"] == pytest.approx(1758.53, abs=0.1)
