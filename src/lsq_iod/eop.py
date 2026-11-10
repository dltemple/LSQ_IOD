"""Daily Earth orientation and UTC elapsed time from IERS EOP records."""

import numpy as np

from .constants import Constants


class EarthOrientationTable:
    """Validated 13 × N IERS records. Dates are UTC MJD at midnight.

    Separate observing arcs may use disjoint runs of daily records. No value
    is extrapolated across a gap. Dates after 1972 use integer leap seconds.
    """

    def __init__(self, data):
        self.data = np.array(data, dtype=float, copy=True)
        if self.data.ndim != 2 or self.data.shape[0] != 13 or self.data.shape[1] == 0:
            raise ValueError("EOP data must have shape (13, number of daily records)")
        self.data.setflags(write=False)
        self.days = self.data[3]
        self.dat = self.data[12]  # TAI - UTC, seconds
        if not np.all(np.isfinite(self.data[[3, 4, 5, 6, 8, 9, 12]])):
            raise ValueError("EOP dates, offsets and angles must be finite")
        if np.any(self.days != np.floor(self.days)) or np.any(np.diff(self.days) <= 0):
            raise ValueError("EOP dates must be strictly increasing integer MJDs")
        self.day_seconds = np.full_like(self.days, Constants.DAYSEC)
        steps = np.diff(self.days)
        self.day_seconds[:-1] += np.where(steps == 1, np.diff(self.dat), 0)
        self.tai_midnights = (self.days - self.days[0]) * Constants.DAYSEC + self.dat

    def _bracket(self, mjd, interpolate=True):
        mjd = np.asarray(mjd, dtype=float)
        if not np.all(np.isfinite(mjd)):
            raise ValueError("UTC MJD must be finite")
        day = np.floor(mjd)
        i = np.minimum(self.days.searchsorted(day), self.days.size - 1)
        j = np.minimum(i + 1, self.days.size - 1)
        fraction = mjd - day
        if np.any(self.days[i] != day) or (
            interpolate and np.any((fraction != 0) & (self.days[j] != day + 1))
        ):
            raise ValueError("UTC epoch outside daily EOP coverage or in a gap")
        return i, j, fraction

    def at(self, mjd, interpolate=True):
        """UT1−UTC, TAI−UTC (seconds); x, y, dPsi, dEpsilon (radians)."""
        i, j, fraction = self._bracket(mjd, interpolate)
        lo, hi = self.data[:, i], self.data[:, j]
        weight = fraction if interpolate else 0.0
        # UT1 - TAI is continuous across a leap; UT1 - UTC jumps at midnight.
        dut1 = lo[6] + weight * (hi[6] - lo[6] - (hi[12] - lo[12]))
        angles = (lo[[4, 5, 8, 9]] + weight * (hi[[4, 5, 8, 9]] - lo[[4, 5, 8, 9]])) * Constants.DAS2R
        return dut1, lo[12], *angles

    def tai_parts(self, mjd):
        """Integer UTC day and continuous TAI seconds relative to its midnight."""
        i, _, fraction = self._bracket(mjd)
        return self.days[i], fraction * self.day_seconds[i] + self.dat[i]

    def utc_after(self, day, tai_seconds):
        """UTC MJD at the given continuous TAI seconds from a UTC day origin."""
        t = (day - self.days[0]) * Constants.DAYSEC + tai_seconds
        i = np.clip(self.tai_midnights.searchsorted(t, side="right") - 1, 0, self.days.size - 1)
        # Keep the small offset separate from the possibly decades-long lookup key.
        offset = (day - self.days[i]) * Constants.DAYSEC + tai_seconds - self.dat[i]
        return self.days[i] + offset / self.day_seconds[i]


def as_eop_table(data):
    return data if isinstance(data, EarthOrientationTable) else EarthOrientationTable(data)


def iers(eop0, mjd_utc, interp=True):
    """Look up daily EOP values, interpolating unless `interp=False`."""
    return as_eop_table(eop0).at(mjd_utc, interp)


def elapsed_seconds(start_mjd, end_mjd, eopdata):
    """Elapsed SI seconds between UTC MJDs; end_mjd may be an array."""
    table = as_eop_table(eopdata)
    start_day, start_seconds = table.tai_parts(start_mjd)
    end_day, end_seconds = table.tai_parts(end_mjd)
    return (end_day - start_day) * Constants.DAYSEC + (end_seconds - start_seconds)
