"""Historical SOFA spellings, now provided by ERFA."""

import erfa
import numpy as np

from lsq_iod.constants import Constants as Const
from lsq_iod.eop import iers as iers
from lsq_iod.frames import j2000_eci as j2000_eci
from lsq_iod.frames import ltc_matrix as ltc_matrix


def timediff(ut1_utc, tai_utc):
    """UT1−TAI, UTC−GPS, UT1−GPS, TT−UTC and GPS−UTC, in seconds."""
    ut1_tai = ut1_utc - tai_utc
    gps_utc = tai_utc - 19.0
    return ut1_tai, -gps_utc, ut1_tai + 19.0, tai_utc + Const.TTMTAI, gps_utc


def mjday(year, month, day, hour=0, minute=0, sec=0):
    """UTC calendar date to modified Julian date (ERFA quasi-JD convention)."""
    midnight, fraction = erfa.dtf2d("UTC", year, month, day, hour, minute, sec)
    return (midnight - Const.DJM0) + fraction


def invjday(jd):
    """UTC Julian date to (year, month, day, hour, minute, seconds)."""
    year, month, day, clock = erfa.d2dtf("UTC", 9, Const.DJM0, jd - Const.DJM0)
    return year, month, day, clock["h"], clock["m"], clock["s"] + clock["f"] * 1e-9


def jd2gmst(jd):
    """Greenwich mean sidereal time in degrees, IAU 1982, for a UT1 Julian date."""
    return np.rad2deg(erfa.gmst82(Const.DJM0, jd - Const.DJM0))


def hms2deg(ra=None, dec=None):
    """Convert RA (hours, minutes, seconds) and/or Dec (degrees, minutes, seconds)."""

    def sexagesimal(parts):
        whole, minutes, seconds = parts
        return np.copysign(abs(whole) + minutes / 60 + seconds / 3600, whole)

    if ra is not None and dec is not None:
        return 15 * sexagesimal(ra), sexagesimal(dec)
    if ra is not None:
        return 15 * sexagesimal(ra)
    return sexagesimal(dec) if dec is not None else None


# Keep the module's historical SOFA spellings for callers.
iau_anp = erfa.anp
iau_bpn2xy = erfa.bpn2xy
iau_cal2jd = erfa.cal2jd
iauCp = erfa.cp
iauCr = erfa.cr
iau_eors = erfa.eors
iauEra00 = erfa.era00
iau_fad03 = erfa.fad03
iau_fae03 = erfa.fae03
iau_faf03 = erfa.faf03
iau_fal03 = erfa.fal03
iau_falp03 = erfa.falp03
iauFaom03 = erfa.faom03
iau_fapa03 = erfa.fapa03
iau_fave03 = erfa.fave03
iau_fw2m = erfa.fw2m
iau_gmst06 = erfa.gmst06
iau_gst06 = erfa.gst06
iau_nut06a = erfa.nut06a
iau_obl06 = erfa.obl06
iau_pfw06 = erfa.pfw06
iau_pn06 = erfa.pn06
iau_pnm06a = erfa.pnm06a
iau_pom00 = erfa.pom00
iau_rxr = erfa.rxr
iau_sp00 = erfa.sp00
iauTr = erfa.tr
iau_nut00a = erfa.nut00a
iau_s06 = erfa.s06


def iau_ir(r=None):
    return erfa.ir()


def iau_rx(phi, r):
    r[...] = erfa.rx(phi, r)
    return r


def iau_ry(theta, r):
    r[...] = erfa.ry(theta, r)
    return r


def iau_rz(psi, r):
    r[...] = erfa.rz(psi, r)
    return r


def map_moments(s, fa, max_dim=8):
    angle = s[:, :max_dim] @ fa
    return np.sum(s[:, max_dim] * np.sin(angle) + s[:, max_dim + 1] * np.cos(angle))
