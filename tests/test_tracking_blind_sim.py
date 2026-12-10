from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp

from lsq_iod.gravity import GM
from lsq_iod.tracking.blind_sim import ONSET_CENTERS_S, _maneuver_positions, simulate_blind
from lsq_iod.tracking.kepler import positions


def test_burn_occurs_between_readings_on_a_continuous_two_body_trajectory():
    def rhs(_, x):
        return np.r_[x[3:], -GM * x[:3] / np.linalg.norm(x[:3]) ** 3]

    initial = np.array([7.1e6, 20, -100, 0.5, 7.1e3, 2.4e3])
    dv = np.array([3.0, -4.0, 2.0])
    onset = 53.7
    t = np.array([0, 24, 53.7, 60, 92, 6000.0])
    first = solve_ivp(rhs, (0, onset), initial, t_eval=t[:3], method="DOP853", rtol=2e-13, atol=1e-9)
    after = first.y[:, -1].copy()
    after[3:] += dv
    second = solve_ivp(rhs, (onset, t[-1]), after, t_eval=t[3:], method="DOP853", rtol=2e-13, atol=1e-9)
    coast = positions(initial, t)
    burn = _maneuver_positions(initial, t, coast, onset, dv)
    assert_array_equal(burn[:3], coast[:3])
    assert_allclose(burn, np.vstack((first.y[:3].T, second.y[:3].T)), rtol=0, atol=1e-3)


def test_matched_worlds_hide_the_event_and_purchase_only_one_reading():
    episodes = simulate_blind("train", 32, 17)
    draws = episodes[::4]
    assert len({e.orbit_id for e in draws}) == 32
    assert set(e.bias_station for e in draws) == {0, 1}
    assert max(np.bincount([e.choice for e in draws])) - min(np.bincount([e.choice for e in draws])) == 1
    assert not {e.orbit_id for e in draws} & {e.orbit_id for e in simulate_blind("val", 2, 17)}
    standardized_steps = []
    for clean, outlier, burn, drift in np.reshape(episodes, (-1, 4)):
        assert [p.mode for p in (clean, outlier, burn, drift)] == [0, 1, 2, 3]
        assert len({p.orbit_id for p in (clean, outlier, burn, drift)}) == 1
        assert len({p.onset_s for p in (clean, outlier, burn, drift)}) == 1
        radius = np.linalg.norm(clean.nominal_state[:3])
        assert_allclose(clean.horizon_s - clean.cutoff_s, 2 * np.pi * np.sqrt(radius**3 / GM))
        assert_array_equal(outlier.truth, clean.truth)
        assert_array_equal(drift.truth, clean.truth)
        assert not np.array_equal(burn.truth, clean.truth)
        assert any(abs(center - clean.onset_s) <= 2 for center in ONSET_CENTERS_S)
        seen = clean.sightings()
        other = (clean.choice + 1) % 3
        unused = list(clean.outcomes)
        unused[other] = replace(unused[other], residual=np.full_like(unused[other].residual, np.nan))
        anonymized = replace(clean, outcomes=tuple(unused), mode=2, onset_s=-1000, truth=burn.truth)
        assert len(seen) == 18 and all(a is b for a, b in zip(seen, anonymized.sightings(), strict=True))
        assert np.all(np.diff([s.look.time_s for s in seen]) > 0)
        assert seen[0].look.time_s == 0 and seen[-1].look.time_s <= clean.cutoff_s
        offsets, times = [], []
        for c, o, b, d in zip(seen, outlier.sightings(), burn.sightings(), drift.sightings(), strict=True):
            assert c.look is o.look is b.look is d.look
            if c.look.time_s <= clean.onset_s:
                assert_array_equal(b.residual, c.residual)
            if c.look.station == clean.bias_station and c.look.time_s > clean.onset_s:
                if offsets:
                    assert_array_equal(o.residual, c.residual)
                else:
                    assert not np.array_equal(o.residual, c.residual)
                offsets.append(d.residual - c.residual)
                times.append(c.look.time_s)
            else:
                assert_array_equal(o.residual, c.residual)
                assert_array_equal(d.residual, c.residual)
        assert len(times) >= 3
        standardized_steps.extend(
            np.diff(offsets, axis=0) / np.sqrt(drift.drift_rate * np.diff(times)[:, None])
        )
    # Diffusion is specified per second and per coordinate, independent of cadence.
    assert_allclose(np.mean(np.square(standardized_steps)), 1, rtol=0.2)


def test_stresses_change_only_the_named_part_of_the_same_pass():
    seed = 1728
    base = simulate_blind("val", 1, seed)
    for stress in ("no-radar", "long-gaps", "unseen-drift", "constant"):
        variant = simulate_blind("val", 1, seed, stress=stress)
        for e, v in zip(base, variant, strict=True):
            assert_array_equal(e.nominal_state, v.nominal_state)
            assert_array_equal(e.truth, v.truth)
            assert (e.onset_s, e.bias_station, e.choice) == (v.onset_s, v.bias_station, v.choice)
            if stress in ("no-radar", "long-gaps"):
                if stress == "no-radar":
                    assert all(s.look.kind == "optical" for s in v.history + v.outcomes)
                else:
                    assert np.max(np.diff([s.look.time_s for s in v.history])) > 45
                assert len(v.history) < len(e.history)
                old = {(s.look.time_s, s.look.station): s for s in e.history + e.outcomes}
                for s in v.history + v.outcomes:
                    assert_array_equal(s.residual, old[s.look.time_s, s.look.station].residual)
            elif e.mode < 3:
                for a, b in zip(e.history + e.outcomes, v.history + v.outcomes, strict=True):
                    assert_array_equal(a.residual, b.residual)
        if stress in ("constant", "unseen-drift"):
            clean, drift = variant[0], variant[3]
            offsets = np.stack(
                [
                    b.residual - a.residual
                    for a, b in zip(clean.history, drift.history, strict=True)
                    if a.look.station == drift.bias_station and a.look.time_s > drift.onset_s
                ]
            )
            assert np.allclose(offsets, offsets[0], rtol=0, atol=1e-15) == (stress == "constant")
