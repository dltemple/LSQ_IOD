import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from lsq_iod.constants import Constants
from lsq_iod.gravity import GM
from lsq_iod.tracking.sim import BIAS_DURATIONS_S, simulate_bias


def test_same_first_surprise_then_a_station_local_temporary_offset():
    sites = set()
    durations_seen = set()
    offsets = []
    for coast, single, burn, bias in np.reshape(simulate_bias("train", 40, seed=19), (-1, 4)):
        assert [coast.mode, single.mode, burn.mode, bias.mode] == [0, 1, 2, 3]
        assert len({ep.orbit_id for ep in (coast, single, burn, bias)}) == 1
        for ep in (single, bias):
            assert_array_equal(ep.truth, coast.truth)
        assert np.linalg.norm(burn.truth - coast.truth) > 0

        alert = coast.surprise
        first = coast.history[alert]
        station = first.look.station
        sites.add(station)
        offset = burn.history[alert].residual - first.residual
        offsets.append(offset)
        assert np.linalg.norm(offset) > 0
        for ep in (single, bias):
            for obs, matched in zip(ep.history[: alert + 1], burn.history[: alert + 1], strict=True):
                assert_array_equal(obs.residual, matched.residual)
        assert set(obs.look.station for obs in coast.history[alert + 1 :]) == {0, 1}
        assert tuple((look.station, look.kind) for look in coast.offers) == (
            (station, "optical"),
            (1 - station, "optical"),
            (2, "radar"),
        )
        assert all(look.time_s > coast.history[-1].look.time_s for look in coast.offers)

        durations = set(BIAS_DURATIONS_S)
        for i, (c, f, m, b) in enumerate(
            zip(
                coast.history + coast.outcomes,
                single.history + single.outcomes,
                burn.history + burn.outcomes,
                bias.history + bias.outcomes,
                strict=True,
            )
        ):
            assert c.look is f.look is m.look is b.look
            if i != alert:
                assert_array_equal(f.residual, c.residual)
            changed = not np.array_equal(b.residual, c.residual)
            elapsed = c.look.time_s - first.look.time_s
            durations = {d for d in durations if changed == (c.look.station == station and 0 <= elapsed < d)}
            if changed:
                assert_allclose(b.residual - c.residual, offset, atol=1e-15, rtol=0)
        assert durations  # Every switched-on sample belongs to one shared, contiguous interval.
        if len(durations) == 1:
            durations_seen.update(durations)

    assert sites == {0, 1}
    assert durations_seen == set(BIAS_DURATIONS_S)
    # The bias directions span both tangent coordinates, rather than a fixed injected axis.
    assert np.linalg.matrix_rank(offsets) == 2


def test_bias_split_has_separate_orbits_and_the_published_forecast_epoch():
    ids = set()
    for split, ranges in (
        ("train", [(480, 520), (620, 660), (760, 800)]),
        ("val", [(525, 550), (665, 690), (805, 830)]),
        ("test", [(555, 590), (695, 730), (835, 870)]),
    ):
        episodes = simulate_bias(split, 4, seed=41)
        new_ids = {ep.orbit_id for ep in episodes}
        assert len(new_ids) == 4 and not ids & new_ids
        ids.update(new_ids)
        for ep in episodes[::4]:
            radius = np.linalg.norm(ep.nominal_state[:3])
            altitude = (radius - Constants.RE) / 1000
            assert any(lo <= altitude <= hi for lo, hi in ranges)
            assert_allclose(ep.horizon_s, 2 * np.pi * np.sqrt(radius**3 / GM), atol=1e-10, rtol=0)
            assert_allclose(np.linalg.norm(ep.nominal_state[3:]), np.sqrt(GM / radius))
            assert_array_equal(
                ep.nominal_state,
                next(x.nominal_state for x in episodes if x.orbit_id == ep.orbit_id and x.mode == 2),
            )
