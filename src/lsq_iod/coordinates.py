"""Ground station coordinates, local sight lines and Cartesian frame transforms."""

import erfa
import numpy as np

from .constants import Constants
from .frames import j2000_eci, ltc_matrix
from .model import read_harmonics


def station_geometry(mjd_utc, site, eopdata):
    """Return station positions in GCRS (m) and rotations from GCRS to local ENU.

    One row per UTC epoch. Site coordinates are geodetic latitude (rad), east
    longitude (rad), and height above the WGS84 ellipsoid (m).
    """
    lat, lon, height = site
    if not np.all(np.isfinite(site)) or abs(lat) > np.pi / 2:
        raise ValueError("site must contain a valid latitude, longitude and height")
    site_ecef = erfa.gd2gc(1, lon, lat, height)  # ERFA ellipsoid 1 is WGS84.
    earth_rotation = j2000_eci(np.asarray(mjd_utc, dtype=float), eopdata)
    return earth_rotation.transpose(0, 2, 1) @ site_ecef, ltc_matrix(lat, lon) @ earth_rotation


def _columns(vectors):
    values = np.asarray(vectors)
    if values.shape == (3,):
        return values[:, None]
    if values.ndim == 2 and values.shape[0] == 3:
        return values
    if values.ndim == 2 and values.shape[1] == 3:
        return values.T
    raise ValueError("expected Cartesian vectors with three components")


def _rotate_z(vectors, angle):
    x, y, z = np.moveaxis(np.asarray(vectors), -1, 0)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack(np.broadcast_arrays(c * x - s * y, s * x + c * y, z), axis=-1)


class CoordinateChanges:
    def __init__(self, constants: Constants):
        self.constants = constants

    read_harmonics = staticmethod(read_harmonics)

    @staticmethod
    def ecef2rae(ecef, lla):
        """Range (m), clockwise azimuth and elevation (degrees), as a 3×N array.

        Station latitude and longitude are radians, as in ecef2enu.
        """
        enu, _ = CoordinateChanges.ecef2enu(lla, ecef)
        east, north, up = enu
        return np.vstack(
            (
                np.linalg.norm(enu, axis=0),
                np.rad2deg(np.arctan2(east, north)) % 360,
                np.rad2deg(np.arctan2(up, np.hypot(east, north))),
            )
        )

    @staticmethod
    def ecef2enu(lla_ref, pos_ecef=None, vel_ecef=None, ae=Constants.RE, eSQ=Constants.ESQ):
        """Rotate ECEF columns to ENU at (latitude rad, longitude rad, height m)."""
        lat, lon, alt = np.asarray(lla_ref).reshape(3)
        rotation = CoordinateChanges.uvw2enu_cov(lat, lon)
        if pos_ecef is None:
            return rotation
        origin = CoordinateChanges.llh2ecef(lat, lon, alt, ae, eSQ)
        pos = rotation @ (_columns(pos_ecef) - origin[:, None])
        if vel_ecef is None:
            return pos, rotation
        return pos, rotation @ _columns(vel_ecef), rotation

    @staticmethod
    def llh2ecef(geodetic_latitude, longitude, h=0, ae=Constants.RE, eSQ=Constants.ESQ):
        """Geodetic latitude/longitude (radians), ellipsoid height (m) to ECEF (m)."""
        perigee_radius = ae / np.sqrt(1 - eSQ * np.sin(geodetic_latitude) ** 2)

        return np.array(
            [
                (perigee_radius + h) * np.cos(geodetic_latitude) * np.cos(longitude),
                (perigee_radius + h) * np.cos(geodetic_latitude) * np.sin(longitude),
                (perigee_radius + h - eSQ * perigee_radius) * np.sin(geodetic_latitude),
            ]
        )

    @staticmethod
    def ecef2eci(tepoch_all, ecef_pos, ecef_vel=None, ws=Constants.WE):
        """Uniform Earth rotation since axis alignment (s); vectors end in xyz.

        For the legacy (time, object, xyz) input, return (object, time, xyz).
        For a single object return one row per requested time.
        """
        pos = np.atleast_2d(ecef_pos)
        times = np.asarray(tepoch_all)
        if pos.ndim == 3:
            # Each row is one time and each column is an object.
            if times.ndim == 3 and times.shape[-1] == 1:
                times = times[..., 0]
            elif times.ndim == 1:
                times = times[:, None]
            if np.broadcast_shapes(times.shape, pos.shape[:2]) != pos.shape[:2]:
                raise ValueError("times must match the time and object axes of ecef_pos")
        else:
            times = np.atleast_1d(times).reshape(-1)
        theta = ws * times
        inertial_pos = _rotate_z(pos, theta)
        inertial_vel = None
        if ecef_vel is not None:
            inertial_vel = _rotate_z(np.asarray(ecef_vel) + np.cross([0, 0, ws], pos), theta)
        if inertial_pos.ndim == 3:
            inertial_pos = inertial_pos.swapaxes(0, 1)
            if inertial_vel is not None:
                inertial_vel = inertial_vel.swapaxes(0, 1)
        return inertial_pos, inertial_vel

    @staticmethod
    def eci2ecef(time, eci_data):
        """Rotate rows of inertial position, velocity and acceleration into ECEF.

        This constant-spin approximation takes seconds since axis alignment.
        Use j2000_eci for a rotation at a UTC epoch with polar motion.
        """
        state = np.atleast_2d(eci_data)
        if state.shape[1] == 1:
            state = state.T
        if state.shape[1] not in (3, 6, 9):
            raise ValueError("state rows must contain position, optionally velocity and acceleration")
        omega = np.array([0, 0, Constants.WE])
        theta = -Constants.WE * np.asarray(time).reshape(-1)
        pos = _rotate_z(state[:, :3], theta)
        if state.shape[1] == 3:
            return pos
        vel = _rotate_z(state[:, 3:6], theta) - np.cross(omega, pos)
        if state.shape[1] == 6:
            return np.column_stack((pos, vel))
        acc = (
            _rotate_z(state[:, 6:], theta) - 2 * np.cross(omega, vel) - np.cross(omega, np.cross(omega, pos))
        )
        return np.column_stack((pos, vel, acc))

    @staticmethod
    def enu2rxy(az, elev, enu_in=None):
        corr_el = np.deg2rad(90.0 - elev)
        rot_angle = np.deg2rad(az - 180.0)
        rot_mat_eto_x = np.array(
            [
                [np.cos(rot_angle), -np.sin(rot_angle), 0.0],
                [np.sin(rot_angle), np.cos(rot_angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )

        rot_mat_face_up = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, np.cos(corr_el), np.sin(corr_el)],
                [0.0, -np.sin(corr_el), np.cos(corr_el)],
            ]
        )

        transmat = rot_mat_face_up @ rot_mat_eto_x
        if enu_in is None:
            return transmat
        vector = np.asarray(enu_in)
        if vector.ndim == 2 and vector.shape[0] != 3:
            vector = vector.T
        return transmat @ vector, transmat

    @staticmethod
    def uvw2enu_cov(lat, lon):
        """Rotation from ECEF axes to east, north, up at a geodetic site (radians)."""
        return ltc_matrix(float(np.asarray(lat).squeeze()), float(np.asarray(lon).squeeze()))

    def geodetic_to_lla(self, r, radius_earth=6378137.0, f=1.0 / 298.257223563):
        """ECEF (m) to longitude, latitude (radians) and ellipsoid height (m)."""
        return erfa.gc2gde(radius_earth, f, np.asarray(r, dtype=float).reshape(3))

    def los_vector(self, az, el):
        return np.array([-np.cos(az) * np.cos(el), +np.sin(az) * np.cos(el), +np.sin(el)]).reshape([3, 1])

    def sez_mat(self, lat: float, lon: float):
        """
        computes SEZ to ECEF rotation matrix
        :param lat:
        :param lon:
        :return:
        """
        slat, clat = np.sin(lat), np.cos(lat)
        slon, clon = np.sin(lon), np.cos(lon)

        s = np.array([slat * clon, slat * slon, -clat]).reshape([3, 1])
        e = np.array([-slon, clon, 0]).reshape([3, 1])
        z = np.array([clon * clat, slon * clat, slat]).reshape([3, 1])
        return np.hstack([s, e, z])

    def sezl(self, lat, lon, los_vector):
        return self.sez_mat(lat, lon).dot(los_vector)

    @staticmethod
    def az_el_partials(s):
        """Azimuth/elevation (rad) and their gradients with respect to ENU position."""
        east, north, up = np.asarray(s).reshape(3)
        horizontal = np.hypot(east, north)
        if horizontal == 0:
            raise ValueError("azimuth is undefined on the station's vertical axis")
        az = np.arctan2(east, north) % (2 * np.pi)
        el = np.arctan2(up, horizontal)
        d_az = np.array([north, -east, 0.0]) / horizontal**2
        d_el = np.array([-east * up / horizontal, -north * up / horizontal, horizontal]) / (
            horizontal**2 + up**2
        )
        return az, el, d_az, d_el

    def radec2rv(self, rr: float, rtasc: float, decl: float, drr: float, drtasc: float, ddecl: float):
        """
        This function converts the right ascension and declination values to
        position and velocity vectors of a satellite.
        Uses velocity vector to find the solution of singular cases

        :param rr: radius of the satellite
        :param rtasc: right ascension (radians)
        :param decl: declination (radians)
        :param drr: satellite radius rate (er /tu)
        :param drtasc: right ascension rate
        :param ddecl: declination rate
        :return:
        """
        r, v = np.zeros((3, 1)), np.zeros((3, 1))

        r[0] = rr * np.cos(decl) * np.cos(rtasc)
        r[1] = rr * np.cos(decl) * np.sin(rtasc)
        r[2] = rr * np.sin(decl)

        v[0] = (
            drr * np.cos(decl) * np.cos(rtasc)
            - rr * np.sin(decl) * np.cos(rtasc) * ddecl
            - rr * np.cos(decl) * np.sin(rtasc) * drtasc
        )

        v[1] = (
            drr * np.cos(decl) * np.sin(rtasc)
            - rr * np.sin(decl) * np.sin(rtasc) * ddecl
            + rr * np.cos(decl) * np.cos(rtasc) * drtasc
        )

        v[2] = drr * np.sin(decl) + rr * np.cos(decl) * ddecl

        return r, v


def ra_dec_to_az_el(ra, dec, lat, lon, jd):
    """Mean-of-date RA/Dec to local azimuth/elevation, all angles in degrees.

    The upstream optical example approximates UT1 with its UTC Julian dates.
    Inputs may be scalars or broadcastable arrays.
    """
    sidereal = erfa.gmst82(2400000.5, np.asarray(jd) - 2400000.5)
    hour_angle = sidereal + np.deg2rad(lon) - np.deg2rad(ra)
    az, el = erfa.hd2ae(hour_angle, np.deg2rad(dec), np.deg2rad(lat))
    return np.rad2deg(az), np.rad2deg(el)


def az_el_to_ra_dec(az, el, lat, lon, jd):
    """Inverse horizon conversion. Legacy return units: RA degrees, Dec radians."""
    ha, dec = erfa.ae2hd(np.deg2rad(az), np.deg2rad(el), np.deg2rad(lat))
    sidereal = erfa.gmst82(2400000.5, np.asarray(jd) - 2400000.5)
    return (np.rad2deg(sidereal - ha) + lon) % 360, dec


AzEl2RaDec_vect = az_el_to_ra_dec
RaDec2AzEl_vect = ra_dec_to_az_el
