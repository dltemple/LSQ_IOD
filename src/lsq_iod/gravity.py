"""Earth gravity and its variational equations in geocentric inertial coordinates."""

import numpy as np
from numpy.polynomial.chebyshev import chebval
from scipy.special import sph_legendre_p_all

from .eop import as_eop_table
from .frames import j2000_eci

# Reference values of the ITG-Grace03s gravity model, in SI units.
GM = 3.986004415e14
REFERENCE_RADIUS = 6_378_136.6


def legendre_polynomials(n: int, m: int, fi):
    """Fully normalized real P_nm(sin(latitude)) and dP_nm/d(latitude).

    SciPy uses colatitude, unit-normalized complex harmonics, and the
    Condon-Shortley phase. Gravity coefficients use geodetic normalization.
    """
    if not 0 <= m <= n:
        raise ValueError("harmonic degree and order must satisfy 0 <= order <= degree")
    poly = sph_legendre_p_all(n, m, np.pi / 2 - fi, diff_n=1)[:, :, : m + 1]
    order = np.arange(m + 1)
    norm = np.sqrt(4 * np.pi * np.where(order == 0, 1, 2)) * (-1.0) ** order
    return poly[0] * norm, -poly[1] * norm


def get_moments(n_max, m_max, d, pnm, dpnm, lon, Cnm, Snm):
    """Partial derivatives of the gravity potential by radius, latitude and longitude."""
    degree = np.arange(n_max + 1)
    order = np.arange(m_max + 1)
    cnm = Cnm[: n_max + 1, : m_max + 1]
    snm = Snm[: n_max + 1, : m_max + 1]
    cos_m, sin_m = np.cos(order * lon), np.sin(order * lon)
    phase = cnm * cos_m + snm * sin_m
    dphase = order * (snm * cos_m - cnm * sin_m)
    scale = (GM / d) * (REFERENCE_RADIUS / d) ** degree
    radial = -((degree + 1) * scale) @ np.sum(pnm * phase, axis=1) / d
    north = scale @ np.sum(dpnm * phase, axis=1)
    east = scale @ np.sum(pnm * dphase, axis=1)
    return radial, north, east


def acceleration_harmonic(r, E, AuxParam):
    """Inertial acceleration (m/s²) for position r (m) and GCRS→ITRS rotation E."""
    x, y, z = E @ np.asarray(r, dtype=float).reshape(3)
    horizontal = np.hypot(x, y)
    distance = np.hypot(horizontal, z)
    if not np.isfinite(distance) or distance == 0:
        raise ValueError("gravity requires a finite, nonzero position")
    lat, lon = np.arctan2(z, horizontal), np.arctan2(y, x)
    degree, order = AuxParam.n_a, AuxParam.m_a
    p, dp = legendre_polynomials(degree, order, lat)
    coeffs = AuxParam.Cnm, AuxParam.Snm
    radial, dlat, dlon = get_moments(degree, order, distance, p, dp, lon, *coeffs)

    sin_lat, cos_lat = z / distance, horizontal / distance
    sin_lon, cos_lon = np.sin(lon), np.cos(lon)
    north = dlat / distance
    if cos_lat > np.sqrt(np.finfo(float).eps):
        east = dlon / horizontal
    else:
        # At a pole longitude is undefined. The perpendicular meridian gives
        # the east derivative without dividing by cos(latitude).
        _, perpendicular, _ = get_moments(degree, order, distance, p, dp, lon + np.pi / 2, *coeffs)
        east = -np.sign(z) * perpendicular / distance
    equatorial = radial * cos_lat - north * sin_lat
    fixed = np.array(
        [
            equatorial * cos_lon - east * sin_lon,
            equatorial * sin_lon + east * cos_lon,
            radial * sin_lat + north * cos_lat,
        ]
    )
    return E.T @ fixed


# The original public function name omitted the 'n' in harmonic.
acceleration_harmoic = acceleration_harmonic


def gravity_gradient(r, U, AuxParam):
    """Inertial Cartesian gravity gradient (s⁻²) by centered one-metre differences."""
    r = np.asarray(r, dtype=float).reshape(3)
    offsets = np.eye(3) * 0.5
    return np.column_stack(
        [
            acceleration_harmonic(r + offset, U, AuxParam) - acceleration_harmonic(r - offset, U, AuxParam)
            for offset in offsets
        ]
    )


def _rotation(t, params):
    table = as_eop_table(params.eopdata)
    day, seconds = table.tai_parts(params.Mjd_UTC)
    return j2000_eci(table.utc_after(day, seconds + t), table)


def acceleration_iers(t, Y, AuxParam):
    """State rate [velocity, acceleration] at elapsed SI seconds t from the fit epoch."""
    state = np.asarray(Y, dtype=float).reshape(6)
    return np.r_[state[3:], acceleration_harmonic(state[:3], _rotation(t, AuxParam), AuxParam)]


def variable_equations(yPhi, x, AuxParam):
    """Propagate a six-component state and its column-major 6 × 6 transition matrix."""
    augmented = np.asarray(yPhi, dtype=float).reshape(42)
    r, v = augmented[:3], augmented[3:6]
    phi = augmented[6:].reshape(6, 6, order="F")
    rotation = _rotation(x, AuxParam)
    a = acceleration_harmonic(r, rotation, AuxParam)
    gradient = gravity_gradient(r, rotation, AuxParam)
    dphi = np.vstack((phi[3:], gradient @ phi[:3]))
    return np.r_[v, a, dphi.ravel(order="F")]


def fraction(x):
    return x - np.floor(x)


def acceleration_point_mass(r, s, GM):
    """Differential third-body acceleration relative to the geocenter (SI units)."""
    d = np.asarray(r) - np.asarray(s)
    return -GM * (d / np.linalg.norm(d) ** 3 + s / np.linalg.norm(s) ** 3)


def chebyshev_3d(t, N, Ta, Tb, Cx, Cy, Cz):
    """Evaluate N Chebyshev coefficients per axis on [Ta, Tb], returning one xyz row."""
    if Tb <= Ta or N < 1 or min(len(Cx), len(Cy), len(Cz)) < N:
        raise ValueError("expected a nonempty interval and N coefficients on every axis")
    tau = (2 * t - Ta - Tb) / (Tb - Ta)
    coefficients = np.column_stack((Cx[:N], Cy[:N], Cz[:N]))
    return chebval(tau, coefficients).reshape(1, 3)
