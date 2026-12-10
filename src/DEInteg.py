"""Compatibility entry point for the original state-first ODE callback."""

import numpy as np
from scipy.integrate import solve_ivp


def sign_(a: float, b: float):
    return np.abs(a) if b >= 0 else -np.abs(a)


def DEInteg(func, t, tout, relerr, abserr, n_eqn, y, AuxParam):
    """Integrate func(y, t, AuxParam) to tout; preserve flat or column state shape."""
    state = np.asarray(y, dtype=float)
    if n_eqn < 1 or state.shape not in ((n_eqn,), (n_eqn, 1)):
        raise ValueError("y must be a vector or column with n_eqn components")
    if not (
        np.isfinite(relerr)
        and np.isfinite(abserr)
        and relerr >= 0
        and abserr >= 0
        and (relerr > 0 or abserr > 0)
    ):
        raise ValueError("tolerances must be finite and nonnegative, with at least one positive")
    if t == tout:
        return state.copy()
    if abserr == 0 and np.any(state == 0):
        raise ValueError("a zero state component requires a positive absolute tolerance")

    def derivative(time, flat_state):
        return np.asarray(func(flat_state.reshape(state.shape), time, AuxParam)).reshape(n_eqn)

    solution = solve_ivp(
        derivative,
        (t, tout),
        state.ravel(),
        method="DOP853",
        rtol=relerr,
        atol=abserr,
        t_eval=[tout],
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1].reshape(state.shape)
