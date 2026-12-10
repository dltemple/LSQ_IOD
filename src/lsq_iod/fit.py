"""Fit a Cartesian orbit to topocentric angles and optional slant ranges."""

from dataclasses import dataclass, replace
from functools import lru_cache
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .coordinates import CoordinateChanges, station_geometry
from .eop import elapsed_seconds
from .gravity import variable_equations
from .initial import double_r
from .model import AuxParam


@dataclass(frozen=True)
class FitResult:
    """Residuals are observed minus fitted, in input order and native units."""

    epoch_mjd_utc: float
    state: NDArray[np.float64]
    residuals: NDArray[np.float64]
    initial_weighted_rms: float
    weighted_rms: float
    iterations: int
    converged: bool
    message: str
    condition_number: float  # Column-normalized, weighted design matrix.


def _propagate(state, seconds, params):
    """Return (state, column-major STM) at each unique, ordered offset."""
    initial = np.r_[state, np.eye(6).ravel(order="F")]
    trajectory = np.empty((seconds.size, initial.size))
    trajectory[seconds == 0] = initial
    for rows in (np.flatnonzero(seconds < 0)[::-1], np.flatnonzero(seconds > 0)):
        if rows.size == 0:
            continue
        times = seconds[rows]
        solution = solve_ivp(
            lambda t, y: variable_equations(y, t, params),
            (0.0, times[-1]),
            initial,
            t_eval=times,
            method="DOP853",
            rtol=1e-10,
            atol=1e-9,
        )
        if not solution.success:
            raise RuntimeError(f"Orbit propagation failed: {solution.message}")
        trajectory[rows] = solution.y.T
    return trajectory


def _measure(trajectory, stations, rotations, channels):
    values = np.empty((len(trajectory), channels))
    jacobian = np.empty((len(trajectory), channels, 6))
    for i, (y, station, rotate) in enumerate(zip(trajectory, stations, rotations)):
        enu = rotate @ (y[:3] - station)
        distance = np.linalg.norm(enu)
        if np.hypot(*enu[:2]) <= 8 * np.finfo(float).eps * np.linalg.norm(y[:3]):
            raise ValueError("Azimuth is undefined on the station's vertical axis")
        az, el, d_az, d_el = CoordinateChanges.az_el_partials(enu)
        values[i] = (az, el, distance)[:channels]
        partials = np.array([d_az, d_el, enu / distance])[:channels]
        position_stm = y[6:].reshape(6, 6, order="F")[:3]
        jacobian[i] = partials @ rotate @ position_stm
    return values, jacobian


def _seed_from_angles(epochs, first_rows, obs, stations, rotations, seconds, params):
    if epochs.size < 3:
        raise ValueError("Double-R needs three distinct sighting times; supply an initial_state")
    middle = (epochs.size - 1) // 2
    sample = [0, middle, epochs.size - 1]
    az, el = obs[first_rows[sample], :2].T
    enu = np.column_stack((np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)))
    sight_lines = np.einsum("nji,nj->ni", rotations[sample], enu)
    position, velocity = double_r(epochs[sample], sight_lines, stations[sample])
    state = np.r_[position, velocity]
    if seconds[middle] != 0:
        # Double-R returns the middle sighting's state; corrections apply at the requested epoch.
        middle_model = replace(params, Mjd_UTC=epochs[middle])
        state = _propagate(state, np.array([-seconds[middle]]), middle_model)[0, :6]
    return state


def fit_orbit(
    mjd_utc: ArrayLike,
    observations: ArrayLike,
    *,
    site: ArrayLike,
    sigma: ArrayLike,
    params: AuxParam,
    initial_state: ArrayLike | None = None,
    max_iterations: int = 12,
) -> FitResult:
    """Fit one station's measurements to a state at `params.Mjd_UTC`.

    Each observation holds azimuth (clockwise from north) and elevation in
    radians, optionally followed by range in metres. Supply one UTC MJD per row.
    The site is geodetic latitude, east longitude (radians) and WGS84 height
    (metres). Supply one positive standard deviation per channel, or per cell.
    The initial and fitted states are inertial position (m) and velocity (m/s).
    Without an initial_state, Double-R uses the first sighting at the first,
    middle and last distinct epochs. Its default radius assumes low Earth orbit.

    The optimizer can attempt at most `max_iterations` corrections. The
    result counts accepted corrections and reports why optimization stopped.
    Weighted RMS is the root mean square over all residuals divided by sigma.
    A rank-deficient arc raises ValueError. Even full rank does not certify
    that the orbit is unique or well constrained by the observations.
    """
    mjd = np.asarray(mjd_utc, dtype=float)
    obs = np.asarray(observations, dtype=float)
    errors = np.asarray(sigma, dtype=float)
    if mjd.ndim != 1 or not np.all(np.isfinite(mjd)):
        raise ValueError("Provide one finite MJD per observation")
    if obs.ndim != 2 or obs.shape[0] != mjd.size or obs.shape[1] not in (2, 3):
        raise ValueError("Observations must have shape (n, 2) or (n, 3)")
    if obs.size < 6 or not np.all(np.isfinite(obs)):
        raise ValueError("At least six finite scalar measurements are required")
    if np.any(abs(obs[:, 1]) > np.pi / 2) or (obs.shape[1] == 3 and np.any(obs[:, 2] <= 0)):
        raise ValueError("Elevation must be within ±π/2 radians and range must be positive")
    if errors.shape not in ((obs.shape[1],), obs.shape) or not np.all(np.isfinite(errors) & (errors > 0)):
        raise ValueError("Provide a positive, finite sigma per channel or observation cell")
    if index(max_iterations) < 1:
        raise ValueError("max_iterations must be a positive integer")

    # Only the integrator requires unique, ordered epochs. Keep measurements
    # and their individual uncertainties in the caller's original row order.
    epochs, first_rows, rows = np.unique(mjd, return_index=True, return_inverse=True)
    seconds = elapsed_seconds(params.Mjd_UTC, epochs, params.eopdata)
    stations, rotations = station_geometry(epochs, site, params.eopdata)
    if initial_state is None:
        state = _seed_from_angles(epochs, first_rows, obs, stations, rotations, seconds, params)
    else:
        state = np.asarray(initial_state, dtype=float)
        if state.shape != (6,) or not np.all(np.isfinite(state)):
            raise ValueError("Initial state must contain six finite components")

    @lru_cache(maxsize=1)
    def evaluate(trial):
        # SciPy requests the residual and its derivative separately at a state.
        trajectory = _propagate(trial, seconds, params)
        predicted, partials = _measure(trajectory, stations, rotations, obs.shape[1])
        residuals = obs - predicted[rows]
        residuals[:, 0] = (residuals[:, 0] + np.pi) % (2 * np.pi) - np.pi
        return (residuals / errors).ravel(), (-partials[rows] / errors[..., None]).reshape(-1, 6)

    initial_rms = float(np.sqrt(np.mean(evaluate(tuple(state))[0] ** 2)))
    result = least_squares(
        lambda x: evaluate(tuple(x))[0],
        state,
        jac=lambda x: evaluate(tuple(x))[1],
        method="trf",
        x_scale="jac",
        max_nfev=max_iterations + 1,
        ftol=1e-10,
        xtol=1e-12,
        gtol=1e-12,
    )
    column_norms = np.linalg.norm(result.jac, axis=0)
    design = result.jac / np.where(column_norms > 0, column_norms, 1.0)
    rank = np.linalg.matrix_rank(design)
    if rank < 6:
        raise ValueError(f"Observation geometry is rank deficient ({rank} of 6 state components)")
    return FitResult(
        epoch_mjd_utc=params.Mjd_UTC,
        state=result.x,
        residuals=result.fun.reshape(obs.shape) * errors,
        initial_weighted_rms=initial_rms,
        weighted_rms=float(np.sqrt(np.mean(result.fun**2))),
        iterations=result.njev - 1,
        converged=result.success,
        message=result.message,
        condition_number=float(np.linalg.cond(design)),
    )
