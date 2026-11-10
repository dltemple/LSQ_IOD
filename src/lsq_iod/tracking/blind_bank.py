"""Orbit and station-bias inference without an event flag or a supplied fault site."""

from functools import lru_cache

import numpy as np
from scipy.special import logsumexp

from .blind_sim import DRIFT_RATES, OFFSET_STD_RAD, ONSET_CENTERS_S
from .filters import IMPULSE_STD_MPS, POSITION_STD_M, VELOCITY_STD_MPS, _update, _whiten
from .kepler import positions
from .nonlinear import nonlinear_forecast
from .types import Look, Sighting


@lru_cache(maxsize=512)
def _burn_covariances(state, times):
    """Express an impulse at each candidate epoch as an error in pass-start coordinates.

    For the Cartesian two-body state transition F, symplecticity gives the last
    three columns of its inverse as [-F_rv.T; F_rr.T]. Thus only the derivative
    of *position* at the event is needed. The same map works for eccentric orbits.
    """
    x, t = np.asarray(state), np.asarray(times)
    steps = np.array([1.0] * 3 + [0.01] * 3)
    offsets = np.diag(steps)
    plus = positions((x + offsets)[:, None, :], t)
    minus = positions((x - offsets)[:, None, :], t)
    jac_t = ((plus - minus) / (2 * steps[:, None, None])).swapaxes(0, 1)
    impulse = np.concatenate((-jac_t[:, 3:], jac_t[:, :3]), axis=1) * IMPULSE_STD_MPS
    return impulse @ impulse.swapaxes(-1, -2)


class BlindTracker:
    """Filter a pass with two telescopes (station 0/1) and unbiased radar.

    Each cause has prior probability 1/4. Discrete submodels integrate over
    onset time, telescope, and pointing diffusion rate. Six coordinates track
    the orbit at pass start; two more track the offset of the affected scope.
    Supply only public elapsed times and pass-start measurement Jacobians.
    The default uses the fixed drift variance selected on blind validation
    passes. Supply both DRIFT_RATES to infer the variance as readings arrive.
    `known_onset` is for controlled diagnostics on simulated passes.
    """

    def __init__(self, nominal_state, *, rates=(DRIFT_RATES[1],), known_onset=None):
        self.nominal_state = np.array(nominal_state, dtype=float, copy=True)
        if self.nominal_state.shape != (6,) or not np.isfinite(self.nominal_state).all():
            raise ValueError("expected a finite six-component nominal state")
        rates = np.asarray(rates, dtype=float)
        if rates.ndim != 1 or not rates.size or not np.isfinite(rates).all() or np.any(rates < 0):
            raise ValueError("expected finite nonnegative drift variances in rad²/s")
        times = ONSET_CENTERS_S if known_onset is None else (float(known_onset),)
        if not np.isfinite(times).all() or np.min(times) < 0:
            raise ValueError("onset must be finite and at or after pass start")
        # (cause, onset, site, variance rate). An unobserved future event
        # carries prior mass, but has the clean measurement likelihood.
        rows = [(0, np.inf, -1, 0.0)]
        for epoch in times:
            rows.append((2, epoch, -1, 0.0))
            for site in (0, 1):
                rows.append((1, epoch, site, 0.0))
                rows.extend((3, epoch, site, q) for q in rates)
        cause, self._onset, self._site, self._rates = np.asarray(rows).T
        self._cause = cause.astype(int)
        n = len(rows)
        self._logw = -np.log(4 * np.bincount(self._cause)[self._cause])
        self._means = np.zeros((n, 8))
        prior = np.diag(np.array([POSITION_STD_M] * 3 + [VELOCITY_STD_MPS] * 3 + [0, 0]) ** 2)
        self._covs = np.repeat(prior[None], n, axis=0)
        self._covs[self._cause == 3, 6:, 6:] = np.eye(2) * OFFSET_STD_RAD**2
        self._burn_ids = np.flatnonzero(self._cause == 2)
        self._impulses = _burn_covariances(tuple(self.nominal_state), tuple(times))
        self._last_time = -np.inf
        self._site_times: dict[int, float] = {}

    @property
    def probabilities(self) -> np.ndarray:
        """Posterior for clean, single bad reading, burn, or drift *by now*."""
        cause = np.where(self._onset <= self._last_time, self._cause, 0)
        for site in (0, 1):
            pending = (
                (cause == 1) & (self._site == site) & (self._onset > self._site_times.get(site, -np.inf))
            )
            cause[pending] = 0
        weights = np.bincount(cause, weights=np.exp(self._logw), minlength=4)
        return weights / weights.sum()

    def _advance(self, time):
        if not np.isfinite(time) or time < 0 or time < self._last_time:
            raise ValueError("expected a chronological time in seconds from pass start")
        covs = self._covs.copy()
        epochs = self._onset[self._burn_ids]
        crossed = (self._last_time < epochs) & (epochs <= time)
        covs[self._burn_ids[crossed], :6, :6] += self._impulses[crossed]
        return covs

    def _predict(self, sighting, rate):
        h, y = _whiten(sighting)
        look = sighting.look
        if rate is not None and (np.ndim(rate) != 0 or not np.isfinite(rate) or rate < 0):
            raise ValueError("rate must be a finite nonnegative angular variance in rad²/s")
        covs = self._advance(look.time_s)
        maps = np.zeros((len(covs), len(y), 8))
        maps[:, :, :6] = h
        noise = np.broadcast_to(np.eye(len(y)), (len(covs), len(y), len(y))).copy()
        if look.kind == "optical":
            previous = self._site_times.get(look.station, -np.inf)
            active = (self._site == look.station) & (self._onset <= look.time_s)
            bad = active & (self._cause == 1) & (self._onset > previous)
            noise[bad] += np.diag((OFFSET_STD_RAD / look.sigma) ** 2)
            drift = active & (self._cause == 3)
            maps[drift, :, 6:] = np.diag(1 / look.sigma)
            # Other sites cannot see this bias. Its independent random-walk
            # increments can therefore wait until this telescope is read again.
            dt = look.time_s - np.maximum(self._onset[drift], previous)
            q = self._rates[drift] if rate is None else rate
            inc = q * dt
            covs[drift, 6, 6] += inc
            covs[drift, 7, 7] += inc
        projected = (maps @ self._means[..., None])[..., 0]
        s = maps @ covs @ maps.swapaxes(-1, -2) + noise
        return maps, covs, noise, y - projected, (s + s.swapaxes(-1, -2)) / 2

    def measurement_components(self, look: Look, *, rate=None):
        """Predictive weights, residual means and covariance matrices including sensor noise.

        All outputs use native sensor units. For an optical look, the covariance
        of each active matching drift component is affine in `rate`; other
        components are unchanged. Calling this never consumes a sighting.
        """
        *_, opposite_mean, cov = self._predict(Sighting(look, np.zeros(len(look.sigma))), rate)
        sigma = np.asarray(look.sigma)
        return np.exp(self._logw), -opposite_mean * sigma, cov * np.outer(sigma, sigma)

    def predict_measurement(self, look: Look, *, rate=None):
        """Mean and covariance of the next observed-minus-nominal reading."""
        weights, means, covs = self.measurement_components(look, rate=rate)
        mean = weights @ means
        centered = means - mean
        return mean, np.einsum("i,ijk->jk", weights, covs) + (centered.T * weights) @ centered

    def burn_mask(self, time_s):
        """Which predictive mixture components contain an impulse by this public time."""
        return (self._cause == 2) & (self._onset <= time_s)

    def observe(self, sighting: Sighting, *, rate=None) -> float:
        """Assimilate one reading and return its pre-update mixture log density in native units."""
        maps, covs, noise, residual, s = self._predict(sighting, rate)
        self._means, self._covs, ll = _update(self._means, covs, maps, noise, residual, s)
        logw = self._logw + ll
        norm = logsumexp(logw)
        self._logw = logw - norm
        look = sighting.look
        self._last_time = look.time_s
        if look.kind == "optical":
            self._site_times[look.station] = look.time_s
        return float(norm - np.log(look.sigma).sum() - len(look.sigma) / 2 * np.log(2 * np.pi))

    def forecast(self, horizon_s):
        """Curved two-body position correction and covariance at seconds from pass start."""
        covs = self._advance(horizon_s)
        return nonlinear_forecast(
            self.nominal_state, horizon_s, np.exp(self._logw), self._means[:, :6], covs[:, :6, :6]
        )
