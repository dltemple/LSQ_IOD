"""Value one extra observation by its expected squared position error at the forecast."""

from functools import lru_cache
from itertools import product

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import softmax

from .types import Look


@lru_cache(maxsize=3)
def _quadrature(dimension: int):
    """Five-node Gauss-Hermite rule per measured coordinate, for standard normals."""
    nodes, weights = hermgauss(5)
    grid = np.array(list(product(range(len(nodes)), repeat=dimension)))
    return np.sqrt(2) * nodes[grid], np.prod(weights[grid] / np.sqrt(np.pi), axis=1)


def expected_risk(means, covs, weights, look: Look, target, *, observation_maps=None) -> float:
    """Expected trace of the position covariance after this look, in m².

    Integrate over possible readings, updating both the orbit within each
    hypothesis and the odds between hypotheses. A sensor with a latent bias
    can have a different observation map for each hypothesis.
    """
    weights = np.asarray(weights, dtype=float)
    keep = weights > 0
    prior = weights[keep] / weights[keep].sum()
    mu, p = np.asarray(means)[keep], np.asarray(covs)[keep]
    h = look.H if observation_maps is None else np.asarray(observation_maps)[keep]
    ht = h.swapaxes(-1, -2)
    projected = mu @ ht if h.ndim == 2 else (h @ mu[..., None])[..., 0]
    uncertainty = h @ p @ ht + np.diag(look.sigma**2)
    chol = np.linalg.cholesky(uncertainty)
    cross = target @ p @ ht
    gains = np.linalg.solve(uncertainty, cross.transpose(0, 2, 1)).transpose(0, 2, 1)
    conditional_cov = target @ p @ target.T - gains @ cross.transpose(0, 2, 1)
    # By total expectation, branch-conditional covariance needs no quadrature.
    within = prior @ np.trace(conditional_cov, axis1=1, axis2=2)
    if len(prior) == 1:
        return float(within)

    nodes, masses = _quadrature(len(look.sigma))
    readings = (projected[:, None] + nodes @ chol.transpose(0, 2, 1)).reshape(-1, len(look.sigma))
    delta = readings[None, :, :] - projected[:, None, :]
    whitened = np.linalg.solve(chol, delta.transpose(0, 2, 1))
    log_mass = np.log(prior) - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    posterior = softmax(log_mass[:, None] - 0.5 * np.sum(whitened**2, axis=1), axis=0)
    forecasts = (mu @ target.T)[:, None] + delta @ gains.transpose(0, 2, 1)
    center = np.einsum("ks,ksd->sd", posterior, forecasts)
    between = np.sum(posterior * np.sum((forecasts - center) ** 2, axis=2), axis=0)
    return float(within + np.outer(prior, masses).ravel() @ between)


def choose_look(means, covs, weights, offers: tuple[Look, ...], target) -> int:
    """Choose the lowest-risk look, taking the first on a tie. All offers cost one."""
    return int(np.argmin([expected_risk(means, covs, weights, look, target) for look in offers]))
