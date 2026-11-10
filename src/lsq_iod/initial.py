"""Double-R initial orbit determination from three optical sightings."""

from dataclasses import dataclass

import erfa
import numpy as np
from scipy.integrate import quad

from .constants import Constants
from .coordinates import CoordinateChanges


@dataclass
class _Trial:
    positions: np.ndarray
    velocity: np.ndarray
    times: np.ndarray
    semimajor: float
    anomaly32: float


def _trial(radii, lines, sites):
    """Intersect the rays with a geocentric conic and time its two arcs."""
    if np.any(radii <= 0):
        raise ValueError("trial geocentric radii must be positive")
    projection = np.sum(lines[:2] * sites[:2], axis=1)
    discriminant = projection**2 + radii**2 - np.sum(sites[:2] ** 2, axis=1)
    if np.any(discriminant < 0):
        raise ValueError("a trial radius does not intersect its sight line")
    ranges = np.sqrt(discriminant) - projection
    if np.any(ranges <= 0):
        raise ValueError("a trial position is behind the observer")
    first, middle = sites[:2] + ranges[:, None] * lines[:2]

    normal = np.cross(first, middle)
    norm = np.linalg.norm(normal)
    if norm <= 1e-12 * np.prod(radii):
        raise ValueError("the first two positions do not define an orbital plane")
    normal /= norm
    if abs(lines[2] @ normal) <= 1e-12:
        raise ValueError("the third sight line is parallel to the orbital plane")
    range3 = -(sites[2] @ normal) / (lines[2] @ normal)
    if range3 <= 0:
        raise ValueError("the orbital plane intersects the third ray behind the observer")

    positions = np.array([first, middle, sites[2] + range3 * lines[2]])
    distances = np.linalg.norm(positions, axis=1)
    radial = middle / distances[1]
    transverse = np.cross(normal, radial)
    theta = np.arctan2(positions @ transverse, positions @ radial)
    if theta[2] <= 0:
        raise ValueError("the observations do not describe consecutive short arcs")

    # In this basis p/r = 1 + e_x cos(theta) + e_y sin(theta), with theta2 = 0.
    ends = [0, 2]
    sin_theta = np.sin(theta[ends])
    one_minus_cos = 2 * np.sin(theta[ends] / 2) ** 2
    matrix = np.column_stack((distances[1] / distances[ends] - 1 + one_minus_cos, -sin_theta))
    try:
        p_over_r, e_y = np.linalg.solve(matrix, one_minus_cos)
    except np.linalg.LinAlgError as exc:
        raise ValueError("the three positions do not define a conic") from exc
    p = p_over_r * distances[1]
    if p <= 0:
        raise ValueError("the trial radii do not define a physical conic")
    e_x = p_over_r - 1
    velocity = np.sqrt(Constants.mu / p) * (-e_y * radial + p_over_r * transverse)

    # Measure true anomaly from periapsis, not from the middle sighting.
    eccentricity = np.hypot(e_x, e_y)
    nu = theta + np.arctan2(-e_y, e_x)
    beta = (1 - eccentricity) * (1 + eccentricity)
    semimajor = p / beta if beta != 0 else np.inf
    if beta <= 0 and np.floor((nu[0] + np.pi) / (2 * np.pi)) != np.floor((nu[2] + np.pi) / (2 * np.pi)):
        raise ValueError("the observations cross a conic asymptote")
    if beta > 0:
        anomaly = np.arctan2(np.sqrt(beta) * np.sin(nu), eccentricity + np.cos(nu))
        delta = np.mod(np.diff(anomaly), 2 * np.pi)
        delta_mean = delta - eccentricity * np.diff(np.sin(anomaly))
    elif beta < 0:
        sinh_h = np.sqrt(-beta) * np.sin(nu) / (1 + eccentricity * np.cos(nu))
        delta = np.diff(np.arcsinh(sinh_h))
        delta_mean = eccentricity * np.diff(sinh_h) - delta

    if abs(beta) > 1e-4:
        times = delta_mean * np.sqrt(abs(semimajor) ** 3 / Constants.mu)
    else:
        # Near a parabola M is a difference of nearly equal numbers; use dt/dnu = r²/h.
        scale = np.sqrt(p**3 / Constants.mu)
        times = np.array(
            [
                scale * quad(lambda t: 1 / (1 + e_x * np.cos(t) + e_y * np.sin(t)) ** 2, a, b)[0]
                for a, b in zip(theta[:-1], theta[1:])
            ]
        )
    return _Trial(positions, velocity, times, semimajor, delta[1] if beta != 0 else 0.0)


def double_r(mjd_utc, sight_lines, site_positions, *, initial_radii=None):
    """Estimate position (m) and velocity (m/s) at the middle sighting.

    Provide three increasing epochs (MJD UTC), three inertial unit directions
    *from* the stations, and three geocentric station positions (m) in the
    same inertial frame. Rows correspond to epochs. Each arc must span less
    than half a revolution. The starting geocentric radii (m) select the
    solution branch; the default assumes a low Earth orbit. This is an
    initial two-body estimate, and three noisy angles need not admit a root.
    """
    t = np.asarray(mjd_utc, dtype=float)
    lines = np.asarray(sight_lines, dtype=float)
    sites = np.asarray(site_positions, dtype=float)
    if t.shape != (3,) or not np.isfinite(t).all() or not np.all(np.diff(t) > 0):
        raise ValueError("three finite, strictly increasing epochs are required")
    if lines.shape != (3, 3) or sites.shape != (3, 3) or not np.isfinite([lines, sites]).all():
        raise ValueError("provide three finite sight lines and station positions as (3, 3) arrays")
    lengths = np.linalg.norm(lines, axis=1, keepdims=True)
    if not np.allclose(lengths, 1, rtol=0, atol=1e-8):
        raise ValueError("sight lines must be unit vectors")
    lines = lines / lengths
    radii = np.asarray(initial_radii if initial_radii is not None else [1.1 * Constants.RE] * 2, dtype=float)
    if radii.shape != (2,) or not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError("provide two finite positive initial geocentric radii in metres")

    tai_day, tai_fraction = erfa.utctai(Constants.DJM0, t)
    times = (np.diff(tai_day) + np.diff(tai_fraction)) * Constants.DAYSEC
    orbit = _trial(radii, lines, sites)
    for _ in range(30):
        error = times - orbit.times
        if np.max(np.abs(error)) < 1e-7:
            return orbit.positions[1], orbit.velocity
        steps = 1e-6 * radii
        jacobian = np.column_stack(
            [
                (_trial(radii + offset, lines, sites).times - orbit.times) / step
                for offset, step in zip(np.diag(steps), steps)
            ]
        )
        try:
            correction = np.linalg.solve(jacobian, error)
        except np.linalg.LinAlgError as exc:
            raise ValueError("the two trial radii cannot be distinguished by these observations") from exc

        # A full Newton step can put the target behind the observer or off the conic.
        for _ in range(20):
            try:
                candidate = _trial(radii + correction, lines, sites)
            except ValueError:
                pass
            else:
                if np.linalg.norm(times - candidate.times) < np.linalg.norm(error):
                    radii = radii + correction
                    orbit = candidate
                    break
            correction /= 2
        else:
            break
    raise RuntimeError("Double-R failed to match both flight times; check geometry and initial radii")


def anglesdr(alpha1, alpha2, alpha3, delta1, delta2, delta3, mjd1, mjd2, mjd3, rs1, rs2, rs3):
    """Legacy azimuth/elevation (radians) interface, returning two (3, 1) columns.

    This reconstructs local vertical from each inertial station vector as in
    the original example. For exact terrestrial orientation transform the
    rays at their observation epochs and pass them directly to double_r.
    """
    sites = np.asarray([np.asarray(r, dtype=float).reshape(3) for r in (rs1, rs2, rs3)])
    if not np.isfinite(sites).all() or np.any(np.linalg.norm(sites, axis=1) == 0):
        raise ValueError("finite, nonzero station positions are required for azimuth and elevation")
    coords = CoordinateChanges(Constants)
    directions = []
    for az, el, site in zip((alpha1, alpha2, alpha3), (delta1, delta2, delta3), sites):
        lon, lat, _ = coords.geodetic_to_lla(site)
        directions.append(coords.sezl(lat, lon, coords.los_vector(az, el)).ravel())
    r, v = double_r(
        [mjd1, mjd2, mjd3], directions, sites, initial_radii=np.array([2.01, 2.11]) * Constants.RE
    )
    return r[:, None], v[:, None]


def doubler(
    cc1,
    cc2,
    magrsite1,
    magrsite2,
    magr1in,
    magr2in,
    los1,
    los2,
    los3,
    rsite1,
    rsite2,
    rsite3,
    t1,
    t3,
    direct=1,
):
    """Legacy single-trial diagnostics; dot products are derived from the vectors."""
    sites = np.asarray([rsite1, rsite2, rsite3]).reshape(3, 3)
    lines = np.asarray([los1, los2, los3]).reshape(3, 3)
    radii = np.array([magr1in, magr2in], dtype=float).reshape(2)
    trial = _trial(radii, lines, sites)
    f1, f2 = t1 + trial.times[0], t3 - trial.times[1]
    # Legacy callers receive scalar diagnostics as (1, 1) arrays and positions as columns.
    q = np.hypot(f1, f2)
    r2, r3 = trial.positions[1:]
    return (
        r2[:, None],
        r3[:, None],
        np.atleast_2d(f1),
        np.atleast_2d(f2),
        np.atleast_2d(q),
        *radii,
        np.atleast_2d(trial.semimajor),
        np.atleast_2d(trial.anomaly32),
    )


def _reference_example():
    """Compare the published 1995 radar example to its reference middle state."""
    sites = [
        [5854667.68296576, 962016.48606668, 2333503.82563616],
        [5847642.79913641, 1003838.17247155, 2333502.11460873],
        [5839555.14329522, 1049867.92205892, 2333500.06992337],
    ]
    r, v = anglesdr(
        1.0559084894933,
        1.36310214580757,
        1.97615602688759,
        0.282624656433946,
        0.453434794338875,
        0.586427138011591,
        49746.1101504629,
        49746.1112847221,
        49746.1125347223,
        *sites,
    )
    reference_r = np.array([6147270.33904067, 2498134.81242221, 2872843.19752159])
    reference_v = np.array([3764.44555317821, -2217.47263084317, -6141.28151668348])
    dr = np.linalg.norm(r[:, 0] - reference_r)
    dv = np.linalg.norm(v[:, 0] - reference_v)
    print(f"Middle-state difference from the reference: {dr:.4f} m, {dv:.6f} m/s")
    if not (dr <= 0.05 and dv <= 0.0005):
        raise SystemExit("Reference comparison exceeded tolerance")


if __name__ == "__main__":
    _reference_example()
