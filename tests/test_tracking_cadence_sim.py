import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from lsq_iod.constants import Constants
from lsq_iod.coordinates import station_geometry
from lsq_iod.gravity import GM
from lsq_iod.tracking.blind_sim import _blind_orbits, simulate_blind
from lsq_iod.tracking.cadence_sim import EARLY_TIME_S, simulate_cadence
from lsq_iod.tracking.kepler import positions


def _same_reading(a, b):
    assert (a.look.time_s, a.look.station, a.look.kind) == (b.look.time_s, b.look.station, b.look.kind)
    for x, y in ((a.residual, b.residual), (a.look.H, b.look.H), (a.look.sigma, b.look.sigma)):
        assert_array_equal(x, y)


def test_early_appointment_leaves_free_and_late_readings_unchanged_even_without_routine_radar():
    before = simulate_blind("train", 3, 577)
    all_sensors = simulate_cadence("train", 3, 577)
    no_radar = simulate_cadence("train", 3, 577, no_routine_radar=True)
    for base, full, stress in zip(before, all_sensors, no_radar, strict=True):
        assert_array_equal(base.nominal_state, full.base.nominal_state)
        assert_array_equal(base.truth, full.base.truth)
        assert (base.choice, base.onset_s, base.orbit_id) == (
            full.base.choice,
            full.base.onset_s,
            full.base.orbit_id,
        )
        for a, b in zip(base.history + base.outcomes, full.base.history + full.base.outcomes, strict=True):
            _same_reading(a, b)
        assert tuple(s.look.station for s in full.early) == (0, 1, 2)
        assert all(s.look.time_s == EARLY_TIME_S for s in full.early)
        optical = tuple(s for s in base.history if s.look.kind == "optical")
        assert stress.base.choice == base.choice
        for a, b in zip(
            optical + base.outcomes + full.early,
            stress.base.history + stress.base.outcomes + stress.early,
            strict=True,
        ):
            _same_reading(a, b)
    for clean, glitch, burn, drift in np.reshape(all_sensors, (-1, 4)):
        for c, g, b, d in zip(clean.early, glitch.early, burn.early, drift.early, strict=True):
            assert c.look is g.look is b.look is d.look
            assert_array_equal(c.residual, g.residual)
            if c.look.station != drift.base.bias_station:
                assert_array_equal(c.residual, d.residual)


def test_early_measurement_records_the_shared_piecewise_burn_trajectory():
    seed = 197
    orbit, _, eop = next(_blind_orbits("val", 1, seed))
    clean, _, burn, _ = simulate_cadence("val", 1, seed)
    onset = clean.base.onset_s

    def advance(state, duration):
        def derivative(_, x):
            return np.r_[x[3:], -GM * x[:3] / np.linalg.norm(x[:3]) ** 3]

        return solve_ivp(derivative, (0, duration), state, method="DOP853", rtol=1e-13, atol=1e-9).y[:, -1]

    unburned = advance(orbit.initial, EARLY_TIME_S)
    kicked = advance(orbit.initial, onset)
    kicked[3:] += orbit.impulse
    burned = advance(kicked, EARLY_TIME_S - onset)
    nominal = positions(clean.base.nominal_state, EARLY_TIME_S)
    for site, ordinary, impulsive in zip(orbit.sites, clean.early, burn.early, strict=True):
        ground, frame = station_geometry(np.array([orbit.epoch + EARLY_TIME_S / Constants.DAYSEC]), site, eop)
        ray = nominal - ground[0]
        ray /= np.linalg.norm(ray)
        east = frame[0, 0] - (frame[0, 0] @ ray) * ray
        east /= np.linalg.norm(east)
        tangent = np.stack((east, np.cross(ray, east)))
        if ordinary.look.kind == "optical":
            u, v = unburned[:3] - ground[0], burned[:3] - ground[0]
            expected = np.arctan2(tangent @ v, ray @ v) - np.arctan2(tangent @ u, ray @ u)
            atol = 2e-12
        else:
            expected = np.linalg.norm(burned[:3] - ground[0]) - np.linalg.norm(unburned[:3] - ground[0])
            atol = 1e-6
        assert ray @ frame[0, 2] > np.sin(np.deg2rad(5))
        assert_allclose(impulsive.residual - ordinary.residual, expected, rtol=0, atol=atol)


def test_early_pointing_offset_follows_the_bridge_between_original_sightings():
    innovation = []
    for clean, glitch, _, drift in np.reshape(simulate_cadence("val", 64, seed=2147), (-1, 4)):
        site = drift.base.bias_station
        times, offsets = [], []
        for c, g, d in zip(clean.base.history, glitch.base.history, drift.base.history, strict=True):
            if c.look.station == site and c.look.time_s > drift.base.onset_s:
                if not times:
                    times.append(drift.base.onset_s)
                    offsets.append(g.residual - c.residual)
                times.append(c.look.time_s)
                offsets.append(d.residual - c.residual)
        j = np.searchsorted(times, EARLY_TIME_S)
        a, b = EARLY_TIME_S - times[j - 1], times[j] - EARLY_TIME_S
        mean = (b * offsets[j - 1] + a * offsets[j]) / (a + b)
        sd = np.sqrt(drift.base.drift_rate * a * b / (a + b))
        inserted = drift.early[site].residual - clean.early[site].residual
        innovation.extend((inserted - mean) / sd)
    assert abs(np.mean(innovation)) < 0.25
    assert_allclose(np.mean(np.square(innovation)), 1, rtol=0.3)
