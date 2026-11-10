import erfa
import numpy as np
from numpy.testing import assert_allclose

from lsq_iod.constants import Constants
from lsq_iod.coordinates import CoordinateChanges, az_el_to_ra_dec, ra_dec_to_az_el


def test_local_horizon_at_the_equator():
    site = (0.0, 0.0, 0.0)
    rae = CoordinateChanges.ecef2rae([Constants.RE, 10.0, 0.0], site)
    assert_allclose(rae[:, 0], [10.0, 90.0, 0.0], atol=1e-12)


def test_fixed_site_has_inertial_velocity_and_centripetal_acceleration():
    spin = np.array([0, 0, Constants.WE])
    fixed = np.array([Constants.RE, 0, 0])
    times = [0, 4500]
    pos, vel = CoordinateChanges.ecef2eci(times, fixed, np.zeros(3))
    assert_allclose(vel, np.cross(spin, pos))
    state = np.column_stack((pos, vel, np.cross(spin, vel)))
    assert_allclose(CoordinateChanges.eci2ecef(times, state), [list(fixed) + [0] * 6] * 2, atol=1e-8)


def test_horizon_quadrants_and_legacy_inverse_units():
    jd = 2451545.0
    meridian = np.rad2deg(erfa.gmst82(jd, 0.0))
    ra = np.array([(meridian + 90) % 360, (meridian - 90) % 360])
    az, el = ra_dec_to_az_el(ra, 10.0, 0.0, 0.0, jd)
    assert_allclose(az, [80, 280], atol=1e-9)
    assert_allclose(el, 0, atol=1e-9)
    recovered_ra, dec_rad = az_el_to_ra_dec(az, el, 0.0, 0.0, jd)
    assert_allclose(recovered_ra, ra)
    assert_allclose(dec_rad, np.deg2rad(10.0))


def test_each_object_rotates_at_the_time_of_its_row():
    times = np.array([0, 300, 600])
    sites = np.array([[6378137, 0, 0], [0, 6378137, 0], [0, 0, 6356752]])
    rows = np.broadcast_to(sites, (3, 3, 3))
    positions, velocities = CoordinateChanges.ecef2eci(times, rows, np.zeros_like(rows))
    for i, site in enumerate(sites):
        pos, vel = CoordinateChanges.ecef2eci(times, site, np.zeros(3))
        assert_allclose(positions[i], pos)
        assert_allclose(velocities[i], vel)
