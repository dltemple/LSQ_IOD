"""Physical constants and unit conversions in SI."""

import math


class Constants:
    small = 1e-8
    infinite = 999999.9
    undefined = 999999.1

    pi = math.pi
    twopi = 2 * pi
    halfpi = 0.5 * pi

    r2d = 180 / pi
    d2r = pi / 180

    ft2m = 0.3048
    mile2m = 1609.344
    nm2m = 1852
    mile2ft = 5280
    mileph2kmph = 1.609344
    nmph2kmph = 1.852

    RE = 6378137.0
    F_EARTH = 1.0 / 298.257223563
    WE = 7.2921159e-5
    mu = 3.986004418e14
    eccearth = math.sqrt(2 * F_EARTH - F_EARTH**2)
    ESQ = 2 * F_EARTH - F_EARTH**2
    AP = RE * (1 - F_EARTH)

    AS2R = 4.84813681109536e-06  # arcseconds to radians
    DPI = 3.141592653589793  # pi
    D2PI = 6.283185307179586  # 2pi
    DD2R = 0.017453292519943295  # degrees to radians
    DR2AS = 206264.80624709636  # radians to arcseconds
    DAS2R = 4.84813681109536e-06  # arcseconds to radians
    DS2R = 7.27220521664304e-05  # seconds of time to radians
    TURNAS = 1296000.0  # arcseconds in full circle
    DMAS2R = DAS2R / 1000.0  # milliarcseconds to radians
    DTY = 365.242198781  # length of year in days
    DAYSEC = 86400.0  # seconds in day
    DJY = 365.25  # days in julian year
    DJC = 36525.0  # days in Julian century
    DJM = 365250.0  # days in julian millenium
    DJ00 = 2451545.0  # J2000.0 reference
    DJM0 = 2400000.5  # modified J2000 reference
    DJM00 = 51544.5
    DJM77 = 43144.0
    TTMTAI = 32.184  # TT minus TAI
    DAU = 149597870691.0  # Astronomical unit [m]; DE405;
    CMPS = 299792458.0  # Speed of light (m/s)
    AULT = 499.004782  # Light time for 1 au (s)
    DC = DAYSEC / 499.004782  # Speed of light (AU per day)
    ELG = 6.969290134e-10  # L_G = 1 - d(TT)/d(TCG)
    ELB = 1.550519768e-08  # L_B = 1 - d(TDB)/d(TCB), and TDB (s) at TAI 1977/1/1.0
    TDB0 = -6.55e-05
    # Schwarzschild radius of the Sun (au)
    # = 2 * 1.32712440041e20 / (2.99792458e8)^2 / 1.49597870700e11
    SRS = 1.97412574336e-08

    GM_Earth = 398600.4418e9
    GM_Sun = 132712440041.939400e9
    GM_Moon = GM_Earth / 81.30056907419062
    GM_Mercury = 22031.780000e9
    GM_Venus = 324858.592000e9
    GM_Mars = 42828.375214e9
    GM_Jupiter = 126712764.800000e9
    GM_Saturn = 37940585.200000e9
    GM_Uranus = 5794548.600000e9
    GM_Neptune = 6836527.100580e9
    GM_Pluto = 977.0000000000009e9

    # Solar radiation pressure at 1 AU
    P_Sol = 1367 / CMPS  # [N/m^2] (1367 W/m^2); IERS 96
