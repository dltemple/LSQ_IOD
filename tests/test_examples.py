import numpy as np
import pytest

from lsq_iod.examples import run_example


@pytest.mark.parametrize("case, shape", [("radar", (18, 3)), ("optical", (41, 2))])
def test_published_pass_fits_every_sighting(case, shape):
    fit = run_example(case)
    assert fit.converged, fit.message
    assert fit.residuals.shape == shape
    assert fit.weighted_rms < fit.initial_weighted_rms
    if case == "radar":
        # Published range uncertainty is 92.5 m; the converged fit should resolve it.
        assert np.sqrt(np.mean(fit.residuals[:, 2] ** 2)) < 20
    else:
        # The 33rd optical elevation disagrees by more than a degree; retain it.
        assert np.rad2deg(fit.residuals[32, 1]) < -1
