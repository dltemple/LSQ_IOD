"""Fit a short inertial navigation arc and propagate it through an observation blackout."""

from importlib.resources import files

import erfa
import numpy as np
from scipy.integrate import solve_ivp

from ..constants import Constants as C
from ..eop import as_eop_table
from ..frames import j2000_eci
from ..gravity import GM, acceleration_harmonic, acceleration_point_mass
from ..model import AuxParam, read_harmonics

START_MJD = 57785.0  # The archived 2017-02-01 UTC arc, with no leap second in these three days.
MODELS = {"degree-10": (10, False), "degree-36": (36, False), "degree-36-empirical": (36, True)}


def _rz(theta):
    t = np.asarray(theta)
    c, s = np.cos(t), np.sin(t)
    out = np.zeros(t.shape + (3, 3))
    out[..., 0, 0] = out[..., 1, 1] = c
    out[..., 0, 1], out[..., 1, 0], out[..., 2, 2] = -s, s, 1
    return out


class EarthForces:
    """Earth-fixed harmonics plus the Sun and Moon. Tables contain no spacecraft observations."""

    step = 300.0

    def __init__(self, eop, *, start_mjd=START_MJD):
        self.eop = as_eop_table(eop)
        self.grid = np.arange(0.0, 3 * C.DAYSEC + self.step, self.step)
        mjd = start_mjd + self.grid / C.DAYSEC
        self.slow = _rz(C.WE * self.grid) @ j2000_eci(mjd, self.eop)
        tt = mjd + (self.eop.at(mjd)[1] + C.TTMTAI) / C.DAYSEC
        self.sun = -erfa.epv00(C.DJM0, tt)[0]["p"] * C.DAU
        self.moon = erfa.moon98(C.DJM0, tt)["p"] * C.DAU
        with files("lsq_iod").joinpath("data", "itg_grace03_36.txt").open() as f:
            cnm, snm = read_harmonics(f, n_terms=37)
        self.params = {n: AuxParam(start_mjd, self.eop, cnm, snm, n, n) for n in (10, 36)}

    def acceleration(self, t, position, n):
        i = max(0, min(int(t // self.step), len(self.grid) - 2))
        weight = (t - self.grid[i]) / self.step
        orient = _rz(-C.WE * t) @ (self.slow[i] + weight * (self.slow[i + 1] - self.slow[i]))
        sun = self.sun[i] + weight * (self.sun[i + 1] - self.sun[i])
        moon = self.moon[i] + weight * (self.moon[i + 1] - self.moon[i])
        return (
            acceleration_harmonic(position, orient, self.params[n])
            + acceleration_point_mass(position, sun, C.GM_Sun)
            + acceleration_point_mass(position, moon, C.GM_Moon)
        )


def initial_state(t, position, origin):
    """One-sided navigation seed at the cutoff. Both fitted position and velocity use only past fixes."""
    tail = t >= t[-1] - 300.001
    x = (t[tail] - origin) / 300.0
    if len(x) < 5 or np.any(t > origin + 1e-5):
        raise ValueError("need five past navigation fixes and no future observations")
    p = np.polynomial.polynomial.polyfit(x, position[tail], 4)
    return np.r_[p[0], p[1] / 300]


def osculating_period(state):
    r, v = state[:3], state[3:]
    a = 1 / (2 / np.linalg.norm(r) - v @ v / GM)
    if not np.isfinite(a) or a <= 0:
        raise ValueError("the navigation prefix did not identify a bound orbit")
    return float(2 * np.pi * np.sqrt(a**3 / GM))


def _integrate(
    state, origin, duration, env, degree, parameter, *, partials=False, empirical=False, max_step=90.0
):
    # Parameter is in micrometres/s²; scaled design columns condition the prefix fit.
    scales = np.array([1.0, 1.0, 1.0, 0.001, 0.001, 0.001])
    dimensions = 6 + int(empirical)
    z = np.zeros((6, dimensions))
    z[:, :6] = np.diag(scales)
    y0 = np.r_[state, z.ravel()] if partials else state

    def ode(t, y):
        r, v = y[:3], y[3:6]
        u = v / np.linalg.norm(v)
        acc = env.acceleration(origin + t, r, degree) + 1e-6 * parameter * u
        if not partials:
            return np.r_[v, acc]
        phi = y[6:].reshape(6, dimensions)
        norm = np.linalg.norm(r)
        # A monopole variational Jacobian preconditions differential corrections.
        # The trajectory/residual always uses the full force model at every iteration.
        grad = GM / norm**3 * (3 * np.outer(r, r) / norm**2 - np.eye(3))
        g = grad @ phi[:3]
        if empirical:
            g[:, -1] += 1e-6 * u
        return np.r_[v, acc, np.vstack((phi[3:], g)).ravel()]

    result = solve_ivp(
        ode, (0.0, duration), y0, method="DOP853", rtol=2e-11, atol=1e-9, max_step=max_step, dense_output=True
    )
    if not result.success or result.sol is None:
        raise RuntimeError(f"Orbit integration failed: {result.message}")
    return result.sol


def fit_prefix(times, positions, origin, env, model):
    """Least squares on one hour of navigation positions; never accepts a future fix."""
    degree, empirical = MODELS[model]
    state = initial_state(times, positions, origin)
    param = 0.0
    dt = times - origin
    for _ in range(6):
        past = _integrate(
            state, origin, float(dt.min()), env, degree, param, partials=True, empirical=empirical
        )
        pred = past(dt).T
        error = (positions - pred[:, :3]).ravel()
        design = pred[:, 6:].reshape(len(dt), 6, -1)[:, :3].reshape(len(dt) * 3, -1)
        if empirical:
            # One metre positional weighting, weak 3 µm/s² zero-centred prior.
            design = np.vstack((design, np.r_[np.zeros(6), 1 / 3]))
            error = np.r_[error, -param / 3]
        delta, _, rank, _ = np.linalg.lstsq(design, error, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("rank-deficient navigation fit")
        state += delta[:6] * [1, 1, 1, 0.001, 0.001, 0.001]
        if empirical:
            param += delta[-1]
        if np.max(np.abs(delta)) < 5e-4:
            break
    else:
        raise RuntimeError(f"{model} navigation fit did not converge")
    return state, float(param)


def propagate(state, origin, duration, env, model, parameter=0.0, *, max_step=90.0):
    sol = _integrate(state, origin, duration, env, MODELS[model][0], parameter, max_step=max_step)
    return lambda t: sol(np.asarray(t) - origin).T
