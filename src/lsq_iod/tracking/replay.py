"""Forward prediction on both published passes, using only earlier sightings."""

from dataclasses import replace

import numpy as np

from ..coordinates import station_geometry
from ..eop import elapsed_seconds
from ..examples import load_example
from ..fit import _measure, _propagate, fit_orbit
from .filters import POSITION_STD_M, VELOCITY_STD_MPS, advance_bank, start_bank
from .types import Look, Sighting


def linearize_sightings(mjd_utc, observations, *, reference_state, params, site, sigma, station=0):
    """Put one station's observed angles/range in the tracker's residual coordinates.

    As in fit_orbit, azimuth/elevation are radians, range is metres, and H
    differentiates the same native channels with respect to the six GCRS state
    components at params.Mjd_UTC. A single azimuth residual always takes the
    shortest arc across north. Unlike the synthetic simulator's two tangent
    coordinates, these channels retain the published az/el noise convention.
    """
    times = np.asarray(mjd_utc, dtype=float)
    obs = np.asarray(observations, dtype=float)
    state = np.asarray(reference_state, dtype=float)
    noise = np.asarray(sigma, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all() or np.any(np.diff(times) < 0):
        raise ValueError("sightings must have finite, chronological UTC MJDs")
    if obs.shape not in ((times.size, 2), (times.size, 3)) or not np.isfinite(obs).all():
        raise ValueError("provide one finite (az, el) or (az, el, range) per time")
    if np.any(abs(obs[:, 1]) > np.pi / 2) or (obs.shape[1] == 3 and np.any(obs[:, 2] <= 0)):
        raise ValueError("elevation must be within ±π/2 and range must be positive")
    if noise.shape not in ((obs.shape[1],), obs.shape) or not np.all(np.isfinite(noise) & (noise > 0)):
        raise ValueError("supply a positive finite sigma per channel or per observation cell")
    if state.shape != (6,) or not np.isfinite(state).all():
        raise ValueError("reference_state must contain six finite components at the model epoch")

    epochs, inverse = np.unique(times, return_inverse=True)
    seconds = elapsed_seconds(params.Mjd_UTC, epochs, params.eopdata)
    trajectory = _propagate(state, seconds, params)
    positions, rotations = station_geometry(epochs, site, params.eopdata)
    predicted, jacobians = _measure(trajectory, positions, rotations, obs.shape[1])
    residual = obs - predicted[inverse]
    residual[:, 0] = (residual[:, 0] + np.pi) % (2 * np.pi) - np.pi
    kind = "radar" if obs.shape[1] == 3 else "optical"
    noise = np.broadcast_to(noise, obs.shape)
    return tuple(
        Sighting(Look(float(seconds[j]), station, kind, jacobians[j], noise[i]), residual[i])
        for i, j in enumerate(inverse)
    )


def _directions(readings):
    az, el = readings[:, :2].T
    return np.column_stack((np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)))


def _errors(observed, residual):
    actual = _directions(observed)
    predicted = _directions(observed - residual)
    separation = np.arctan2(
        np.linalg.norm(np.cross(actual, predicted), axis=1), np.sum(actual * predicted, axis=1)
    )
    result = {"sight_line_rms_arcsec": float(3600 * np.rad2deg(np.sqrt(np.mean(separation**2))))}
    if observed.shape[1] == 3:
        result["range_rms_m"] = float(np.sqrt(np.mean(residual[:, 2] ** 2)))
    return result


def replay_published() -> dict:
    """Compare a frozen prefix fit with a nominal filter updated *after* each prediction.

    There is no known burn time or labeled cause in either pass. The bank
    receives no event indicators, so its identical modes reduce to one Gaussian
    update. The future measurement Jacobians depend only on the prefix-fitted
    reference orbit, public timing, and station geometry.
    """
    cases = {}
    for case in ("radar", "optical"):
        times, obs, site, sigma, model = load_example(case)
        cut = int(0.85 * len(times))
        params = replace(model, Mjd_UTC=times[cut - 1])
        fit = fit_orbit(times[:cut], obs[:cut], params=params, site=site, sigma=sigma, max_iterations=30)
        if not fit.converged:
            raise RuntimeError(f"{case} prefix fit failed: {fit.message}")
        sightings = linearize_sightings(
            times[cut:], obs[cut:], reference_state=fit.state, params=params, site=site, sigma=sigma
        )
        bank = start_bank()
        online = []
        for sight in sightings:
            correction = sight.look.H @ bank.means[0]
            error = sight.residual - correction
            error[0] = (error[0] + np.pi) % (2 * np.pi) - np.pi
            online.append(error)
            bank = advance_bank(bank, sight)
        frozen = np.array([look.residual for look in sightings])
        cases[case] = {
            "fit_rows": cut,
            "held_out_rows": len(times) - cut,
            "frozen_prefix": _errors(obs[cut:], frozen),
            "updated_after_each_score": _errors(obs[cut:], np.array(online)),
        }
    return {
        "protocol": "Fit the first 85% of each pass (rounded down). Predict the tail from that fit alone, "
        "or update only after scoring each successive sighting. The latter sees more data.",
        "prior": f"Sequential Cartesian corrections use the synthetic {POSITION_STD_M:g} m, "
        f"{VELOCITY_STD_MPS:g} m/s per-axis prior at the cutoff, not a calibrated pass covariance. "
        "Neither pass labels causes or provides orbital truth. No event is assumed.",
        "cases": cases,
    }
