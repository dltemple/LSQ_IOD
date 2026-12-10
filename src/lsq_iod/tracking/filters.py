"""Causal Gaussian filters for Cartesian errors about an LSQ_IOD reference orbit.

Each sighting's H already includes propagation from epoch zero. Thus clean
measurements refine one epoch state without another state transition. At the
declared possible event, a burn adds velocity uncertainty and a one-off fault
adds the same *projected* uncertainty to the measurement instead.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .types import Sighting

MODE_NAMES = ("nominal", "fault", "burn")
POSITION_STD_M = 150.0
VELOCITY_STD_MPS = 0.75
IMPULSE_STD_MPS = 5.0
_PRIOR = np.diag([POSITION_STD_M**2] * 3 + [VELOCITY_STD_MPS**2] * 3)
_IMPULSE = np.diag([0.0] * 3 + [IMPULSE_STD_MPS**2] * 3)
_HUBER_CUTOFF = 2.5  # RMS whitened innovation per observed component.


@dataclass(frozen=True)
class Bank:
    """Mode-conditioned Gaussian states, in nominal/fault/burn order."""

    means: np.ndarray
    covs: np.ndarray
    log_weights: np.ndarray
    last_time_s: float | None = None
    last_station: int | None = None
    after_surprise: bool = False

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.log_weights)


def start_bank() -> Bank:
    """Start with identical epoch-error priors and equal scenario probabilities."""
    return Bank(np.zeros((3, 6)), np.stack([_PRIOR] * 3), np.full(3, -np.log(3.0)))


def _sensor(look):
    if look.kind == "optical" and len(look.sigma) == 2:
        return (0, 1)
    if look.kind == "radar" and len(look.sigma) == 1:
        return (2,)
    if look.kind == "radar" and len(look.sigma) == 3:
        return (0, 1, 2)
    raise ValueError("expected two optical angles, one radar range, or radar angles and range")


def _whiten(obs):
    sigma = np.asarray(obs.look.sigma, dtype=float)
    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("measurement standard deviations must be finite and positive")
    d = len(_sensor(obs.look))
    h, residual = np.asarray(obs.look.H, dtype=float), np.asarray(obs.residual, dtype=float)
    if sigma.shape != (d,) or residual.shape != (d,) or h.shape != (d, 6):
        raise ValueError("measurement and Jacobian dimensions must match the sensor channels")
    if not np.isfinite(obs.look.time_s) or not np.isfinite(h).all() or not np.isfinite(residual).all():
        raise ValueError("measurements, epochs, and Jacobians must be finite")
    # Mixing metres and radians in one innovation covariance is ill-conditioned.
    return h / sigma[:, None], residual / sigma


def _prepare(bank, obs, surprise):
    if bank.last_time_s is not None and obs.look.time_s < bank.last_time_s:
        raise ValueError("sightings must be chronological")
    if surprise and bank.after_surprise:
        raise ValueError("the impulse can be introduced only once")
    h, y = _whiten(obs)
    covs = bank.covs
    noise = np.stack([np.eye(len(y))] * 3)
    if surprise:
        covs = covs.copy()
        covs[2] += _IMPULSE
        noise[1] += h @ _IMPULSE @ h.T
    innovation = y - bank.means @ h.T
    s = h @ covs @ h.T + noise
    return h, covs, noise, innovation, (s + s.swapaxes(-1, -2)) / 2


def _update(means, covs, h, noise, innovation, s):
    """Gaussian updates and innovation log likelihoods, batched over hypotheses."""
    chol = np.linalg.cholesky(s)
    standardized = np.linalg.solve(chol, innovation[..., None])[..., 0]
    solved = np.linalg.solve(chol, h @ covs)
    gains = np.linalg.solve(chol.swapaxes(-1, -2), solved).swapaxes(-1, -2)
    posterior_means = means + (gains @ innovation[..., None])[..., 0]
    left = np.eye(covs.shape[-1]) - gains @ h
    posterior_covs = left @ covs @ left.swapaxes(-1, -2) + gains @ noise @ gains.swapaxes(-1, -2)
    # Terms common to all hypotheses cancel when normalizing the log weights.
    ll = -0.5 * np.sum(standardized**2, axis=-1) - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    return posterior_means, (posterior_covs + posterior_covs.swapaxes(-1, -2)) / 2, ll


def advance_bank(bank: Bank, obs: Sighting, *, surprise: bool = False) -> Bank:
    """Assimilate only this sighting; return each conditional state and posterior odds."""
    h, covs, noise, innovation, s = _prepare(bank, obs, surprise)
    means, covs, ll = _update(bank.means, covs, h, noise, innovation, s)
    log_weights = bank.log_weights + ll
    return Bank(
        means,
        covs,
        log_weights - logsumexp(log_weights),
        obs.look.time_s,
        obs.look.station,
        bank.after_surprise or surprise,
    )


def robust_fit(history: tuple[Sighting, ...], surprise: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-track Huber innovation filter with the same prior and possible impulse.

    The event allowance is the marginal velocity variance under the bank's
    one-in-three burn prior. Cap the correction above 2.5 RMS innovation sigmas.
    """
    mean, cov = np.zeros(6), _PRIOR.copy()
    for step, obs in enumerate(history):
        h, y = _whiten(obs)
        if step == surprise:
            cov += _IMPULSE / 3
        residual = y - h @ mean
        noise = np.eye(len(y))
        s = h @ cov @ h.T + noise
        white = np.linalg.solve(np.linalg.cholesky(s), residual)
        inflation = max(1.0, np.linalg.norm(white) / (np.sqrt(len(y)) * _HUBER_CUTOFF))
        # Scaling S this way divides the Gaussian correction by the same factor.
        noise += (inflation - 1) * s
        mean, cov, _ = _update(mean, cov, h, noise, residual, inflation * s)
    return mean, cov


def forecast(bank: Bank, forecast_map: np.ndarray, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Forecast mean and covariance, including disagreement between possible orbits."""
    w = bank.weights if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (3,) or not np.all(np.isfinite(w)) or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("three nonnegative mode probabilities must sum to one")
    return linear_forecast(forecast_map, w / w.sum(), bank.means, bank.covs)


def linear_forecast(forecast_map, weights, means, covs) -> tuple[np.ndarray, np.ndarray]:
    """Project each orbit component through a position map, then combine the moments."""
    locations = means @ forecast_map.T
    mean = weights @ locations
    delta = locations - mean
    cov = np.einsum("k,kij->ij", weights, forecast_map @ covs @ forecast_map.T)
    cov += (delta.T * weights) @ delta
    return mean, (cov + cov.T) / 2


# Three modes × three innovations and sigmas; three channel-presence flags;
# three Cartesian viewing directions; time, gap, station change and two phase flags.
FEATURE_DIM = 3 * 3 * 2 + 3 + 3 * 3 + 5


def features(bank_before: Bank, obs: Sighting, *, surprise: bool = False) -> np.ndarray:
    """Encode one available sighting; an absent channel occupies a masked zero slot.

    Directions are rows of H in reference-position space. Station IDs are used
    only to detect a station change so unseen sites need no learned ID embedding.
    """
    h, _, _, innovation, s = _prepare(bank_before, obs, surprise)
    channels = np.array(_sensor(obs.look))
    scales = np.sqrt(np.diagonal(s, axis1=-2, axis2=-1))
    errors, log_scales = np.zeros((2, 3, 3))
    errors[:, channels] = np.arcsinh(innovation / scales)
    log_scales[:, channels] = np.log(scales)
    present = np.zeros(3)
    present[channels] = 1
    directions = np.zeros((3, 3))
    xyz = h[:, :3]
    length = np.linalg.norm(xyz, axis=1, keepdims=True)
    directions[channels] = np.divide(xyz, length, out=np.zeros_like(xyz), where=length > 0)
    dt = 0 if bank_before.last_time_s is None else obs.look.time_s - bank_before.last_time_s
    switched = bank_before.last_station is not None and obs.look.station != bank_before.last_station
    return np.concatenate(
        (
            errors.ravel(),
            log_scales.ravel(),
            present,
            directions.ravel(),
            [obs.look.time_s / 120, dt / 60, switched, surprise, bank_before.after_surprise],
        )
    ).astype(np.float32)
