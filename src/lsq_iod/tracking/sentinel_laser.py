"""Two-way laser range from a Sentinel-3A mass-center orbit and ILRS station metadata."""

import erfa
import numpy as np

from ..constants import Constants as C
from ..eop import as_eop_table
from ..frames import j2000_eci


def _enu(position):
    lon, lat, height = erfa.gc2gd(1, position)  # WGS84
    sl, cl, sp, cp = np.sin(lon), np.cos(lon), np.sin(lat), np.cos(lat)
    east = np.column_stack((-sl, cl, np.zeros_like(sl)))
    north = np.column_stack((-sp * cl, -sp * sl, cp))
    up = np.column_stack((cp * cl, cp * sl, sp))
    return east, north, up, lat, height


def _reflector(state, matrix, lever):
    """Mass center to the mechanical reflector origin in nominal geodetic yaw steering."""
    pos = state[:, :3].copy()
    active = np.any(lever != 0, axis=1)
    if not np.any(active):
        return pos
    rot, body = matrix[active], lever[active]
    r = np.einsum("nij,nj->ni", rot, pos[active])
    v = np.einsum("nij,nj->ni", rot, state[active, 3:]) - np.cross([0.0, 0.0, C.WE], r)
    east, north, up, lat, h = _enu(r)
    # The yaw reference is the motion of the geodetic target point on the ellipsoid.
    d = 1 - C.ESQ * np.sin(lat) ** 2
    prime_vertical = C.RE / np.sqrt(d)
    meridian = prime_vertical * (1 - C.ESQ) / d
    ve = np.sum(v * east, axis=1) * prime_vertical / (prime_vertical + h)
    vn = np.sum(v * north, axis=1) * meridian / (meridian + h)
    track = ve[:, None] * east + vn[:, None] * north
    speed = np.linalg.norm(track, axis=1)
    if np.any(speed < 1e-6):
        raise ValueError("nominal yaw requires a moving ground track")
    x, z = -track / speed[:, None], -up
    y = np.cross(z, x)
    offset = body[:, :1] * x + body[:, 1:2] * y + body[:, 2:] * z
    pos[active] += np.einsum("nji,nj->ni", rot, offset)
    return pos


def _refraction_coefficients(lat, height, p, t, rh, wavelength_nm):
    """Marini–Murray one-way optical group delay, IERS TN32 §9.1, metres."""
    saturation = 0.01 * np.exp(1.2378847e-5 * t**2 - 0.019121316 * t + 33.93711047 - 6343.1645 / t)
    enhancement = 1.00062 + 3.14e-6 * p + 5.6e-7 * (t - 273.15) ** 2
    e = rh / 100 * saturation * enhancement
    cos2 = np.cos(2 * lat)
    a = 0.002357 * p + 0.000141 * e
    k = 1.163 - 0.00968 * cos2 - 0.00104 * t + 0.00001435 * p
    b = 1.084e-8 * p * t * k + 4.734e-8 * p**2 / t * 2 / (3 - 1 / k)
    wavelength_um = wavelength_nm / 1000
    dispersion = 0.9650 + 0.0164 / wavelength_um**2 + 0.000228 / wavelength_um**4
    # Station heights are ellipsoidal; the small geoid-height term is unavailable.
    site = 1 - 0.0026 * cos2 - 0.00031 * height / 1000
    return dispersion / site * (a + b), b / (a + b)


def predict_ranges(state_at, data, indices, *, start_mjd=57785.0):
    """Predict c × round-trip propagation time / 2 in metres, given ground transmit epochs.

    state_at takes UTC seconds since start_mjd and returns (n, 6) GCRS m and m/s.
    The laser flight times and ranges are evaluation labels and are never read here.
    The historical interval must not contain a leap second.
    """
    names = ("predicted_m", "geometric_m", "tropo_m", "shapiro_m", "elevation_deg", "uplink_s", "downlink_s")
    tx_mjd = np.atleast_1d(data["slr_utc_mjd"][indices])
    if not tx_mjd.size:
        return {k: np.empty(0) for k in names}

    def rows(name):
        column = data[name]
        return np.asarray(column[indices]).reshape((len(tx_mjd),) + column.shape[1:])

    if np.any(rows("slr_epoch_event") != 2) or np.any(rows("slr_range_type") != 2):
        raise ValueError("two-way normal points with ground transmit epochs are required")
    if not np.all(rows("slr_station_delay_corrected")):
        raise ValueError("missing station system-delay calibration")
    seconds = (tx_mjd - start_mjd) * C.DAYSEC
    eop = as_eop_table(data["eop"])
    site = rows("station_ecef_m")
    _, _, up, lat, height = _enu(site)
    lever = np.where(rows("slr_com_corrected")[:, None], 0.0, rows("slr_com_to_lrr_body_m"))
    delay_scale, shape = _refraction_coefficients(
        lat,
        height,
        rows("slr_pressure_hpa"),
        rows("slr_temperature_k"),
        rows("slr_humidity_pct"),
        rows("slr_wavelength_nm"),
    )
    correct_trop = ~rows("slr_trop_corrected").astype(bool)
    tx_rot = j2000_eci(tx_mjd, eop)

    def leg(target, orient):
        station = np.einsum("nji,nj->ni", orient, site)
        los = target - station
        rho = np.linalg.norm(los, axis=1)
        zenith = np.einsum("nji,nj->ni", orient, up)
        sine = np.clip(np.sum(los * zenith, axis=1) / rho, -1, 1)
        if np.any(sine <= 0):
            raise ValueError("predicted laser line of sight falls below the station horizon")
        trop = np.where(correct_trop, delay_scale / (sine + shape / (sine + 0.01)), 0.0)
        radii = np.linalg.norm(station, axis=1) + np.linalg.norm(target, axis=1)
        shapiro = (2 * C.GM_Earth / C.CMPS**2) * np.log1p(2 * rho / (radii - rho))
        return rho + trop + shapiro, rho, trop, shapiro, np.degrees(np.arcsin(sine))

    tau_up = np.zeros_like(seconds)
    for _ in range(6):
        bounce = seconds + tau_up
        state = np.asarray(state_at(bounce), dtype=float)
        if state.shape != (len(bounce), 6) or not np.all(np.isfinite(state)):
            raise ValueError("state_at must return one finite GCRS position and velocity per epoch")
        rot = j2000_eci(start_mjd + bounce / C.DAYSEC, eop)
        target = _reflector(state, rot, lever)
        uplink = leg(target, tx_rot)
        next_up = uplink[0] / C.CMPS
        converged = np.max(abs(next_up - tau_up)) < 1e-12
        tau_up = next_up
        if converged:
            break
    else:
        raise ValueError("uplink light time failed to converge")

    tau_down = tau_up
    for _ in range(6):
        rx = seconds + tau_up + tau_down
        downlink = leg(target, j2000_eci(start_mjd + rx / C.DAYSEC, eop))
        next_down = downlink[0] / C.CMPS
        converged = np.max(abs(next_down - tau_down)) < 1e-12
        tau_down = next_down
        if converged:
            break
    else:
        raise ValueError("downlink light time failed to converge")
    averages = [(u + d) * 0.5 for u, d in zip(uplink, downlink)]
    return dict(zip(names, [*averages, tau_up, tau_down]))
