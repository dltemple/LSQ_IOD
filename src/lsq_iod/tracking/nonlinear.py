"""Forecast a Gaussian mixture of orbital states through nonlinear two-body motion."""

import numpy as np

from .kepler import positions

# Three points per standard-normal coordinate match moments through degree five;
# this includes the fourth moments needed for the variance of a quadratic response.
_indices = np.indices((3,) * 6).reshape(6, -1).T
_NODES = np.sqrt(3.0) * (_indices - 1)
_MASS = np.prod(np.array([1 / 6, 2 / 3, 1 / 6])[_indices], axis=1)


def nonlinear_forecast(nominal_state, horizon_s, weights, means, covs):
    """Mean correction (m) to the propagated nominal position and its covariance (m²).

    Each component models a Gaussian 6D Cartesian epoch error in m and m/s.
    Propagate 729 positive-weight quadrature points per active component. Their
    spread about the common forecast mean includes both within-orbit uncertainty
    and disagreement between hypotheses. Moments do not imply Gaussian coverage.
    """
    state = np.asarray(nominal_state, dtype=float)
    w, mu, p = (np.asarray(x, dtype=float) for x in (weights, means, covs))
    if state.shape != (6,) or np.ndim(horizon_s) != 0:
        raise ValueError("expected a nominal six-component state and one forecast horizon")
    if w.ndim != 1 or mu.shape != (w.size, 6) or p.shape != (w.size, 6, 6):
        raise ValueError("each mixture weight needs a six-component mean and covariance")
    if np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("mixture weights must be nonnegative and sum to one")
    active = w > 0
    w, mu, p = w[active], mu[active], p[active]
    variances, axes = np.linalg.eigh((p + p.swapaxes(-1, -2)) / 2)
    # A deterministic component may have zero variance in some or all axes.
    tolerance = 32 * np.finfo(float).eps * np.max(np.abs(variances), axis=1, keepdims=True)
    if np.any(variances < -tolerance):
        raise ValueError("component covariance must be positive semidefinite")
    root = axes * np.sqrt(np.maximum(variances, 0))[:, None, :]
    points = (state + mu)[:, None, :] + _NODES @ root.swapaxes(-1, -2)
    offsets = (positions(points, horizon_s) - positions(state, horizon_s)).reshape(-1, 3)
    mass = ((w / w.sum())[:, None] * _MASS).ravel()
    mean = mass @ offsets
    centered = offsets - mean
    cov = centered.T @ (mass[:, None] * centered)
    return mean, (cov + cov.T) / 2
