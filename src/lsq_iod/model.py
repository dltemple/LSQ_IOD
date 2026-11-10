"""Inputs shared by one orbit propagation."""

from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from operator import index

import numpy as np

from .eop import EarthOrientationTable, as_eop_table


@dataclass(frozen=True)
class AuxParam:
    """A GCRS state epoch, daily orientation, and normalized gravity coefficients."""

    Mjd_UTC: float
    eopdata: np.ndarray | EarthOrientationTable
    Cnm: np.ndarray
    Snm: np.ndarray
    n_a: int = 10
    m_a: int = 10

    def __post_init__(self):
        if not np.isscalar(self.Mjd_UTC) or not np.isfinite(self.Mjd_UTC):
            raise ValueError("the state epoch must be one finite UTC MJD")
        degree, order = index(self.n_a), index(self.m_a)
        if not 0 <= order <= degree:
            raise ValueError("harmonic degree and order must satisfy 0 <= order <= degree")
        for name in ("Cnm", "Snm"):
            coeffs = np.array(getattr(self, name), dtype=float, copy=True)
            if coeffs.ndim != 2 or coeffs.shape[0] <= degree or coeffs.shape[1] <= order:
                raise ValueError(f"{name} does not cover degree {degree} and order {order}")
            if not np.all(np.isfinite(coeffs[: degree + 1, : order + 1])):
                raise ValueError(f"{name} must contain finite coefficients")
            coeffs.setflags(write=False)
            object.__setattr__(self, name, coeffs)
        table = as_eop_table(self.eopdata)
        table.tai_parts(self.Mjd_UTC)  # Fail before starting an integration outside EOP coverage.
        object.__setattr__(self, "eopdata", table)


def read_harmonics(fname="data/ITG-Grace03s.txt", n_terms: int = 71):
    """Read degree-ordered, fully normalized n, m, C, S columns."""
    if n_terms < 1:
        raise ValueError("n_terms must be positive")
    degree, order = np.tril_indices(n_terms)
    with nullcontext(fname) if hasattr(fname, "read") else open(fname) as stream:
        lines = (line for line in stream if line.strip() and not line.lstrip().startswith("#"))
        rows = np.loadtxt(islice(lines, degree.size), usecols=(0, 1, 2, 3), ndmin=2)
    if not np.array_equal(rows[:, :2], np.column_stack((degree, order))):
        raise ValueError("missing or out-of-order harmonic coefficients")
    cnm = np.zeros((n_terms, n_terms))
    snm = np.zeros_like(cnm)
    cnm[degree, order], snm[degree, order] = rows[:, 2:].T
    return cnm, snm
