"""Earth orientation and time helpers. The IAU routines use ERFA's SOFA implementation."""

import erfa
import numpy as np

from .constants import Constants as Const
from .eop import as_eop_table


def j2000_eci(jd, eopdata, jd0=Const.DJM0):
    """Rotation from GCRS (geocentric inertial) to ITRS (Earth fixed).

    `jd0 + jd` is a two-part UTC Julian date, defaulting to an MJD argument.
    Use the transpose to rotate an Earth-fixed position into GCRS. The model
    is IAU 2006/2000A with measured polar motion and UT1; observed celestial
    pole offsets are not applied.
    """
    mjd = jd + ((Const.DJM0 if jd0 is None else jd0) - Const.DJM0)
    table = as_eop_table(eopdata)
    dut1, dat, xp, yp, _, _ = table.at(mjd)
    day, tai_seconds = table.tai_parts(mjd)
    midnight = day + Const.DJM0
    tt = (tai_seconds + Const.TTMTAI) / Const.DAYSEC
    ut1 = (tai_seconds - dat + dut1) / Const.DAYSEC
    return erfa.c2t06a(midnight, tt, midnight, ut1, xp, yp)


def ltc_matrix(lat, lon):
    """Earth-fixed to local east, north, up; geodetic angles in radians."""
    slat, clat, slon, clon = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array(
        [
            [-slon, clon, 0],
            [-slat * clon, -slat * slon, clat],
            [clat * clon, clat * slon, slat],
        ]
    )
