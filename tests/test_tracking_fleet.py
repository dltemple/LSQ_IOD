from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import entr
from scipy.stats import norm

from lsq_iod.constants import Constants
from lsq_iod.coordinates import station_geometry
from lsq_iod.eop import as_eop_table
from lsq_iod.tracking.fleet import CLASSICAL, FleetAllocator, range_value, simulate_fleet
from lsq_iod.tracking.fleet_experiment import _policies, load_models, measure, pair_scenes
from lsq_iod.tracking.kepler import positions
from lsq_iod.tracking.sim import _circular_map


def test_four_tracks_are_visible_from_one_absolute_radar_epoch_and_have_noncolliding_optical_times():
    with files("lsq_iod").joinpath("data", "eop.txt").open() as f:
        eop = as_eop_table(np.loadtxt(f).T)
    scenes = list(simulate_fleet("train", 8, 432))
    assert len({s.scene_id for s in scenes}) == 8
    for scene in scenes:
        station, frame = station_geometry(
            np.array([scene.epoch_mjd + 90 / Constants.DAYSEC]), scene.sites[2], eop
        )
        times = [s.look.time_s for ep in scene.passes for s in ep.history]
        assert len(times) == len(set(times)) == 68
        assert len({tuple(ep.nominal_state) for ep in scene.passes}) == 4
        for ep, radar in zip(scene.passes, scene.radar, strict=True):
            ray = positions(ep.nominal_state, 90) - station[0]
            ray /= np.linalg.norm(ray)
            assert ray @ frame[0, 2] > np.sin(np.deg2rad(5))
            assert np.allclose(radar.look.H, ray[None] @ _circular_map(ep.nominal_state, np.array([90.0]))[0])
            assert radar.look.station == 2 and radar.look.time_s == 90
            assert all(s.look.kind == "optical" for s in ep.history)


def test_binary_range_information_matches_direct_integral():
    w = np.array([0.65, 0.35])
    m = np.array([-0.5, 0.9])
    var = np.ones(2)
    info, op = range_value(w, m, var, np.array([False, True]), alarm_threshold=0.75)

    def integrand(y):
        density = w * norm.pdf(y, m)
        posterior = density / density.sum()
        return density.sum() * sum(entr(posterior))

    expected = float(sum(entr(w))) - quad(integrand, -12, 12, epsabs=1e-12)[0]
    assert info == pytest.approx(expected, abs=1e-8)
    # For equal variances log posterior odds are affine in the observed range.
    threshold = (np.log(3 * w[0] / w[1]) + 0.5 * (m[1] ** 2 - m[0] ** 2)) / (m[1] - m[0])
    exact_op = w[1] * norm.sf(threshold - m[1])
    assert op == pytest.approx(exact_op, abs=0.025)
    same, _ = range_value(w, np.zeros(2), var, [False, True])
    assert same == pytest.approx(0, abs=1e-14)


def test_public_allocator_is_permutation_equivariant_and_doesnt_see_unpurchased_measurements():
    scene = next(simulate_fleet("val", 1, 182))
    tracks = scene.public_tracks()
    permutation = (2, 0, 3, 1)
    policies = [FleetAllocator(policy=p) for p in CLASSICAL[1:]]
    with pytest.raises(ValueError, match="metadata only"):
        policies[0].choose((replace(tracks[0], offer=scene.radar[0]), *tracks[1:]), turn=0)
    for allocator in policies:
        selected = allocator.choose(tracks, turn=0)
        assert selected == permutation[allocator.choose(tuple(tracks[i] for i in permutation), turn=0)]


def test_locked_gru_buys_exactly_the_track_scored_by_batch_replay():
    pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1] / "docs/tracking/observatory/fleet/reference"
    scene = next(simulate_fleet("val", 1, 183))
    data, records = measure([scene])
    choices, rows = _policies(data, records, load_models(root))
    policy = FleetAllocator(root, "gru")
    tracks = scene.public_tracks()
    index = policy.choose(tracks, turn=0)
    assert index == choices["gru"][0]
    assert [r["paid"] for r in rows["gru"]] == [i == index for i in range(4)]
    assert policy.choose(tuple(reversed(tracks)), turn=0) == 3 - index


def test_scene_bootstrap_weights_burns_including_zero_and_multiple_burn_scenes():
    a = []
    b = []
    for scene, nburn in enumerate((0, 1, 3)):
        for track in range(4):
            r = {
                "scene": scene,
                "track": track,
                "orbit": 4 * scene + track,
                "mode": 2 if track < nburn else 0,
                "onset_s": 5.0,
                "times": [0.0, 10.0, 30.0],
                "burn_p": [0, 0, 1] if track < nburn else [0, 0, 0],
                "paid": track == 0,
                "free_digest": "same",
                "error_m": 100.0,
            }
            a.append(r)
            b.append(
                {**r, "paid": track == 1, "burn_p": [0, 1, 1] if scene == 1 and track == 0 else r["burn_p"]}
            )
    c = {"threshold": 0.5}
    pair = pair_scenes(a, b, c, c)
    assert pair["saving_s"] == 5  # One track saves 20 s; total denominator is four burns, not three scenes.
    assert pair["paired95_s"] == pytest.approx([0, 20])
    with pytest.raises(ValueError, match="exactly one"):
        pair_scenes(a, [{**r, "paid": True} for r in b], c, c)
