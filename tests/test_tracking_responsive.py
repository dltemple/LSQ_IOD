import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from lsq_iod.constants import Constants
from lsq_iod.coordinates import station_geometry
from lsq_iod.gravity import GM
from lsq_iod.tracking.blind_bank import BlindTracker
from lsq_iod.tracking.blind_sim import _blind_orbits
from lsq_iod.tracking.cadence_sim import simulate_cadence
from lsq_iod.tracking.responsive import HISTORICAL_ALARM, RadarRequest, request_slot, simulate_responsive


def test_responsive_offers_preserve_original_measurements_and_truth():
    old = simulate_cadence("train", 2, 2871)
    new = simulate_responsive("train", 2, 2871)
    for baseline, responsive in zip(old, new, strict=True):
        ep, base = responsive.base, baseline.base
        assert (ep.orbit_id, ep.mode, ep.choice, ep.onset_s) == (
            base.orbit_id,
            base.mode,
            base.choice,
            base.onset_s,
        )
        assert_array_equal(ep.truth, base.truth)
        for a, b in zip(
            ep.history + ep.outcomes + (responsive.at_90,),
            base.history + base.outcomes + (baseline.early[2],),
            strict=True,
        ):
            assert (a.look.time_s, a.look.station, a.look.kind) == (
                b.look.time_s,
                b.look.station,
                b.look.kind,
            )
            assert_array_equal(a.look.sigma, b.look.sigma)
            assert_array_equal(a.look.H, b.look.H)
            assert_array_equal(a.residual, b.residual)
        assert set(responsive.slots) == {i for i, s in enumerate(ep.history) if 24 <= s.look.time_s <= 155}
        for i, observation in responsive.slots.items():
            assert observation.look.time_s == ep.history[i].look.time_s + 6.0
            assert observation.look.time_s < ep.history[i + 1].look.time_s
            assert observation.look.kind == "radar" and observation.look.station == 2


def test_potential_ranges_share_noise_and_follow_the_actual_orbit():
    seed = 883
    orbit, _, eop = next(_blind_orbits("train", 1, seed))
    coast, glitch, burn, drift = simulate_responsive("train", 1, seed)
    times = np.array([s.look.time_s for s in coast.slots.values()])
    onset = coast.base.onset_s

    def derivative(_, x):
        return np.r_[x[3:], -GM * x[:3] / np.linalg.norm(x[:3]) ** 3]

    def advance(start, end, state):
        return solve_ivp(
            derivative, (start, end), state, method="DOP853", rtol=1e-13, atol=1e-9, dense_output=True
        ).sol

    ordinary_orbit = advance(0, times.max(), orbit.initial)
    jumped = ordinary_orbit(onset)
    jumped[3:] += orbit.impulse
    after = advance(onset, times.max(), jumped)
    pos = ordinary_orbit(times)[:3].T
    maneuvered = pos.copy()
    maneuvered[times > onset] = after(times[times > onset])[:3].T
    station, frame = station_geometry(orbit.epoch + times / Constants.DAYSEC, orbit.sites[2], eop)
    nominal_pos = advance(0, times.max(), coast.base.nominal_state)(times)[:3].T
    rays = nominal_pos - station
    assert (
        np.einsum("ij,ij->i", rays, frame[:, 2]) > np.sin(np.deg2rad(5)) * np.linalg.norm(rays, axis=1)
    ).all()
    delta = np.linalg.norm(maneuvered - station, axis=1) - np.linalg.norm(pos - station, axis=1)
    for d, i in zip(delta, coast.slots, strict=True):
        a, g, b, f = (p.slots[i] for p in (coast, glitch, burn, drift))
        assert a.look is g.look is b.look is f.look
        assert_array_equal(a.residual, g.residual)
        assert_array_equal(a.residual, f.residual)
        assert_allclose(b.residual - a.residual, d, rtol=0, atol=1e-6)


def test_request_respects_open_windows_alarm_latch_and_inclusive_evidence_threshold():
    assert request_slot([24, 29.9], [0.6, 0.8], 1.5) == -1
    assert request_slot([29.9, 30], [0, 0.2], 3) == 1
    # After all five opportunities the prior odds are 1/3; posterior odds of 1 meet a 3× rule.
    assert request_slot([78], [0.5], 3) == 0
    assert request_slot([78, 155], [0.48, 0.5], 3) == 1
    assert request_slot([78, 155.1], [0.48, 0.7], 3) == -1
    assert request_slot([12, 78], [HISTORICAL_ALARM, 0.5], 3) == -1
    assert request_slot([78, 90], [HISTORICAL_ALARM, 0.55], 3) == -1


def test_online_request_matches_first_prefix_crossing_and_fires_once():
    seen = set()
    for entry in simulate_responsive("train", 5, 7103):
        ep = entry.base
        bank = BlindTracker(ep.nominal_state)
        times, probs = [], []
        for sight in ep.history:
            bank.observe(sight)
            times.append(sight.look.time_s)
            probs.append(bank.probabilities[2])
        for ratio in (1.5, 3, 6):
            first = request_slot(times, probs, ratio)
            stream = RadarRequest(ep.nominal_state, odds_ratio=ratio)
            issued = [
                (i, t) for i, sight in enumerate(ep.history) if (t := stream.observe(sight)) is not None
            ]
            assert issued == ([] if first == -1 else [(first, entry.slots[first].look.time_s)])
            seen.add(first != -1)
    assert seen == {False, True}
