"""A station bias is an angular offset shared by successive measurements.

Every component has six Cartesian orbit errors at the possible impulse epoch
and two angular bias coordinates. Only persistent components infer the latter.
Their discrete expiry times are marginalized within one reported cause.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, softmax

from .filters import IMPULSE_STD_MPS, POSITION_STD_M, VELOCITY_STD_MPS, _sensor, _update, _whiten
from .planner import expected_risk
from .sim import BIAS_DURATIONS_S
from .types import Look, Sighting

MODE_NAMES = ("nominal", "transient", "burn", "persistent")
_K = 3 + len(BIAS_DURATIONS_S)
FEATURE_DIM = 4 * 3 * 2 + 3 + 3 * 3 + 7


@dataclass(frozen=True)
class BiasBank:
    means: np.ndarray
    covs: np.ndarray
    log_weights: np.ndarray
    last_time_s: float | None = None
    last_station: int | None = None
    alert_time_s: float | None = None
    alert_station: int | None = None


def start() -> BiasBank:
    """Assign equal prior mass to the four causes, not to all duration subcases."""
    diag = np.array([POSITION_STD_M] * 3 + [VELOCITY_STD_MPS] * 3 + [0.0, 0.0]) ** 2
    covs = np.repeat(np.diag(diag)[None], _K, axis=0)
    priors = np.r_[np.ones(3), np.full(_K - 3, 1 / (_K - 3))] / 4
    return BiasBank(np.zeros((_K, 8)), covs, np.log(priors))


def class_weights(bank: BiasBank) -> np.ndarray:
    return softmax(np.r_[bank.log_weights[:3], logsumexp(bank.log_weights[3:])])


def _weights(bank, class_prob):
    if class_prob is None:
        return np.exp(bank.log_weights)
    p = np.asarray(class_prob, dtype=float)
    if p.shape != (4,) or not np.isfinite(p).all() or np.any(p < 0) or not np.isclose(p.sum(), 1):
        raise ValueError("expected four finite nonnegative cause probabilities summing to one")
    return np.r_[p[:3], p[3] * softmax(bank.log_weights[3:])] / p.sum()


def components(bank: BiasBank, class_prob=None):
    """Orbit marginal for each submodel; a learned gate replaces only class odds."""
    return _weights(bank, class_prob), bank.means[:, :6], bank.covs[:, :6, :6]


def _maps(look, alert_time, alert_station):
    h = np.zeros((_K, len(look.sigma), 8))
    h[:, :, :6] = look.H
    if alert_time is not None and look.kind == "optical" and look.station == alert_station:
        elapsed = look.time_s - alert_time
        active = (elapsed >= 0) & (elapsed < np.asarray(BIAS_DURATIONS_S))
        h[3:, :, 6:] = active[:, None, None] * np.eye(2)
    return h


def _prepare(bank, obs, surprise):
    h, y = _whiten(obs)
    look = obs.look
    if bank.last_time_s is not None and look.time_s < bank.last_time_s:
        raise ValueError("sightings must be chronological")
    if surprise and (bank.alert_time_s is not None or look.kind != "optical" or look.time_s < 0):
        raise ValueError("the single alert must be an optical sighting at or after epoch zero")
    alert_time, alert_station = (
        (look.time_s, look.station) if surprise else (bank.alert_time_s, bank.alert_station)
    )
    maps = _maps(look, alert_time, alert_station) / look.sigma[None, :, None]
    noise = np.broadcast_to(np.eye(len(y)), (_K, len(y), len(y))).copy()
    covs = bank.covs
    if surprise:
        covs = covs.copy()
        covs[2, 3:6, 3:6] += np.eye(3) * IMPULSE_STD_MPS**2
        # Match all three anomalous likelihoods on the first sighting. A
        # transient offset disappears; a persistent offset remains an inferred state.
        j = IMPULSE_STD_MPS * look.H[:, 3:]
        covs[3:, 6:, 6:] = j @ j.T
        scaled = IMPULSE_STD_MPS * h[:, 3:]
        noise[1] += scaled @ scaled.T
    projected = (maps @ bank.means[..., None])[..., 0]
    s = maps @ covs @ maps.swapaxes(-1, -2) + noise
    return maps, covs, noise, y - projected, (s + s.swapaxes(-1, -2)) / 2


def step(bank: BiasBank, sighting: Sighting, *, surprise: bool = False) -> BiasBank:
    """Update the orbit and, while active, the pointing bias of the alerted site."""
    maps, covs, noise, residual, s = _prepare(bank, sighting, surprise)
    means, updated, ll = _update(bank.means, covs, maps, noise, residual, s)
    logw = bank.log_weights + ll
    look = sighting.look
    return BiasBank(
        means,
        updated,
        logw - logsumexp(logw),
        look.time_s,
        look.station,
        look.time_s if surprise else bank.alert_time_s,
        look.station if surprise else bank.alert_station,
    )


def token(bank: BiasBank, sighting: Sighting, *, surprise: bool = False) -> np.ndarray:
    """Innovations and their predicted scales by cause, plus known site, geometry and time."""
    _, _, _, residual, s = _prepare(bank, sighting, surprise)
    duration_weights = softmax(bank.log_weights[3:])
    bias_residual = duration_weights @ residual[3:]
    diag = np.diagonal(s, axis1=-2, axis2=-1)
    bias_var = duration_weights @ (diag[3:] + (residual[3:] - bias_residual) ** 2)
    scales = np.sqrt(np.vstack((diag[:3], bias_var)))
    innovation = np.vstack((residual[:3], bias_residual))
    look = sighting.look
    chan = np.asarray(_sensor(look))
    signed, widths = np.zeros((2, 4, 3))
    signed[:, chan] = np.arcsinh(innovation / scales)
    widths[:, chan] = np.log(scales)
    present, directions = np.zeros(3), np.zeros((3, 3))
    present[chan] = 1
    xyz = look.H[:, :3]
    norm = np.linalg.norm(xyz, axis=1, keepdims=True)
    directions[chan] = np.divide(xyz, norm, out=np.zeros_like(xyz), where=norm > 0)
    gap = look.time_s - bank.last_time_s if bank.last_time_s is not None else 0.0
    elapsed = look.time_s - bank.alert_time_s if bank.alert_time_s is not None else 0.0
    context = [
        look.time_s / 120,
        gap / 60,
        bank.last_station is not None and look.station != bank.last_station,
        surprise,
        bank.alert_time_s is not None,
        surprise or look.station == bank.alert_station,
        elapsed / 120,
    ]
    return np.r_[signed.ravel(), widths.ravel(), present, directions.ravel(), context].astype(np.float32)


def choose(bank: BiasBank, offers: tuple[Look, ...], target, class_prob=None) -> int:
    """Choose one future look from its geometry and the bank's current joint uncertainty."""
    if not offers or any(bank.last_time_s is not None and look.time_s <= bank.last_time_s for look in offers):
        raise ValueError("provide at least one look strictly after the latest sighting")
    weights = _weights(bank, class_prob)
    target = np.pad(np.asarray(target), ((0, 0), (0, 2)))
    risks = [
        expected_risk(
            bank.means,
            bank.covs,
            weights,
            look,
            target,
            observation_maps=_maps(look, bank.alert_time_s, bank.alert_station),
        )
        for look in offers
    ]
    return int(np.argmin(risks))


class PersistentBiasTracker:
    """Bayesian tracking for coast, a single outlier, an impulse or a station offset.

    All Jacobians refer to the epoch of the possible impulse. Set surprise=True
    on the first affected optical reading. Forecasts are GCRS position
    corrections to the nominal bound two-body orbit, with covariance in m².
    """

    def __init__(self):
        self.bank = start()

    def observe(self, sighting, *, surprise=False):
        self.bank = step(self.bank, sighting, surprise=surprise)

    @property
    def probabilities(self):
        return class_weights(self.bank)

    def choose(self, offers, position_map):
        return choose(self.bank, offers, position_map)

    def forecast(self, nominal_state, horizon_s):
        from .nonlinear import nonlinear_forecast

        return nonlinear_forecast(nominal_state, horizon_s, *components(self.bank))
