from pathlib import Path

import numpy as np
import pytest

from lsq_iod.tracking.residual_experiment import ResidualForecaster, predict_from_fixes
from lsq_iod.tracking.residual_sim import simulate
from lsq_iod.tracking.residual_uncertainty import _both_worlds, _region

REFERENCE = Path(__file__).resolve().parents[1] / "docs/tracking/observatory/dynamics/reference"


def test_blackout_change_is_unobservable_and_only_the_forecast_region_changes_on_opt_in():
    ordinary = simulate("val", 4, 262)
    changed = simulate("val", 4, 262, stress="blackout-change")
    np.testing.assert_array_equal(ordinary.fixes, changed.fixes)
    assert np.min(np.linalg.norm(ordinary.target_position - changed.target_position, axis=1)) > 1
    normal = ResidualForecaster(REFERENCE)
    robust = ResidualForecaster(REFERENCE, disturbance=REFERENCE)
    a = normal.forecast(ordinary.fixes[0], ordinary.periods[0])
    b = robust.forecast(changed.fixes[0], changed.periods[0])
    np.testing.assert_array_equal(a.position_m, b.position_m)
    np.testing.assert_array_equal(a.drag_profile_um_s2, b.drag_profile_um_s2)
    assert np.linalg.det(b.region90_m2) > np.linalg.det(a.region90_m2) > 0


def test_one_quantile_protects_both_calibration_worlds_without_an_oracle_switch():
    ordinary = np.column_stack((np.arange(1.0, 21), np.zeros((20, 2))))
    changed = 3 * ordinary
    cal = _both_worlds(np.eye(3), ordinary, changed)
    assert cal["mahalanobis2_cut"] == cal["per_world_cut"]["changed"]
    assert _region(cal, ordinary)["covered"] == 20
    data = _region(cal, changed)
    assert data["covered"] == 19
    np.testing.assert_allclose(data["principal_semiaxes_m"], np.full(3, 57.0))


def test_batch_forecasts_match_public_predictor_from_only_the_measured_prefix():
    pytest.importorskip("torch")
    a = simulate("val", 4, 331)
    predictions = predict_from_fixes(a.fixes, a.periods, REFERENCE)
    assert set(predictions) == {"gravity", "ridge-1", "gru"}
    for name, forecast in predictions.items():
        single = ResidualForecaster(REFERENCE, name).forecast(a.fixes[0], a.periods[0])
        np.testing.assert_allclose(forecast[0], single.position_m, rtol=0, atol=1e-3)
