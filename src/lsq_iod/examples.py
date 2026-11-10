"""Fit the complete radar and optical passes published in LSQ_IOD."""

from importlib.resources import files

import numpy as np

from .coordinates import ra_dec_to_az_el, station_geometry
from .fit import FitResult, fit_orbit
from .initial import double_r
from .model import AuxParam, read_harmonics


def _read_table(filename: str, **options):
    with files("lsq_iod").joinpath("data", filename).open("r") as stream:
        return np.loadtxt(stream, **options)


def run_example(case: str) -> FitResult:
    """Estimate the inertial state at the middle sighting of a published pass."""
    if case == "radar":
        data = _read_table("geo.csv", delimiter=",", skiprows=1)
        times, observed = data[:, 0], data[:, 1:]
        site = (np.deg2rad(21.5748), np.deg2rad(-158.2706), 300.20)
        sigma = [np.deg2rad(0.0224), np.deg2rad(0.0139), 92.5]
    elif case == "optical":
        jd, ra, dec = _read_table("leo.csv", delimiter=",", skiprows=1).T
        lat, lon = 34.693779, -86.736969
        # The upstream optical reduction interprets RA/Dec with mean sidereal time.
        az, el = ra_dec_to_az_el(ra, dec, lat, lon, jd)
        times = jd - 2400000.5
        observed = np.deg2rad(np.column_stack((az, el)))
        site = (np.deg2rad(lat), np.deg2rad(lon), 199.0)
        sigma = [10 * 15.6 * 4.84814e-6] * 2
    else:
        raise ValueError("case must be 'radar' or 'optical'")

    eop = _read_table("eop.txt").T
    with files("lsq_iod").joinpath("data", "itg_grace03.txt").open("r") as stream:
        cnm, snm = read_harmonics(stream, n_terms=11)

    # Double-R estimates the middle state using only three directions, even for radar.
    sample = [0, (len(times) - 1) // 2, len(times) - 1]
    station, rotations = station_geometry(times[sample], site, eop)
    az, el = observed[sample, :2].T
    enu = np.column_stack((np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)))
    lines_of_sight = np.einsum("nji,nj->ni", rotations, enu)
    position, velocity = double_r(times[sample], lines_of_sight, station)
    params = AuxParam(Mjd_UTC=times[sample[1]], eopdata=eop, Cnm=cnm, Snm=snm, n_a=10, m_a=10)
    return fit_orbit(
        times, observed, initial_state=np.r_[position, velocity], site=site, sigma=sigma, params=params
    )
