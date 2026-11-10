import json
from pathlib import Path

import numpy as np
import pytest

from lsq_iod.tracking.radial_transfer import decision as radial_decision
from lsq_iod.tracking.sentinel import Archive
from lsq_iod.tracking.transfer_experiment import MODELS, _laser_rows, corrections_for, decision, summarize
from lsq_iod.tracking.transfer_orbit import FEATURES, corrected_trajectory, encode_prefix

FEB = Path(__file__).resolve().parents[1] / "docs/tracking/observatory"


def test_earlier_hour_recovers_reference_fit_after_corrupting_every_later_fix():
    arc = Archive(FEB / "sentinel-data")
    cutoff = 86400.0
    x, state, period = encode_prefix(*arc.prefix(cutoff), cutoff, arc.env, arc.start_mjd)
    stored = json.loads((FEB / "sentinel/reference/test-origins.json").read_text())[0]
    assert len(FEATURES) == 22 and x.shape == (12, 22) and np.isfinite(x).all()
    assert np.isclose(period, stored["period_s"])
    np.testing.assert_allclose(state, stored["models"]["degree-36"]["cutoff_state"], rtol=0, atol=1e-5)
    arc.positions[arc.times > cutoff] += 3e6
    second = encode_prefix(*arc.prefix(cutoff), cutoff, arc.env, arc.start_mjd)
    for a, b in zip((x, state, period), second, strict=True):
        np.testing.assert_array_equal(a, b)
    times, positions = arc.prefix(cutoff)
    with pytest.raises(ValueError, match="hour ending"):
        encode_prefix(
            np.r_[times, cutoff + 30], np.vstack([positions, positions[-1]]), cutoff, arc.env, arc.start_mjd
        )


def test_a_moving_frame_correction_preserves_cutoff_and_its_velocity_is_the_position_derivative():
    def circular(t):
        t = np.atleast_1d(t)
        w = 1e-3
        a = 7e6
        return np.column_stack(
            [
                a * np.cos(w * t),
                a * np.sin(w * t),
                0 * t,
                -a * w * np.sin(w * t),
                a * w * np.cos(w * t),
                0 * t,
            ]
        )

    fix = corrected_trajectory(circular, np.array([8.0, -12.0, 2.0]), 0.0, 6000.0)
    np.testing.assert_allclose(fix(0), circular(0), rtol=0, atol=1e-8)
    t = np.array([3200.0, 6000.0])
    y = fix(t)
    np.testing.assert_allclose(
        (fix(t + 0.025)[:, :3] - fix(t - 0.025)[:, :3]) / 0.05, y[:, 3:], rtol=0, atol=2e-5
    )
    assert np.linalg.norm(y[-1, :3] - circular(6000)[0, :3]) == pytest.approx(np.sqrt(212))


def test_optical_assignment_and_prediction_do_not_consume_the_measured_round_trip():
    arc = Archive(FEB / "sentinel-data")
    row = json.loads((FEB / "sentinel/reference/test-origins.json").read_text())[0]
    state = np.array(row["models"]["degree-36"]["cutoff_state"])

    def score():
        return _laser_rows(
            arc,
            "s3a/2017-02-01",
            row["origin_s"],
            state,
            row["period_s"],
            {"physics": np.zeros(3), "shift": np.array([0.2, -0.5, 0.1])},
        )

    before = score()
    arc.data["slr_tof_s"][:] = 42
    arc.data["slr_range_m"] += 70
    after = score()
    assert before and len(before) == len(after)
    for old, new in zip(before, after, strict=True):
        assert (new["index"], new["predicted_m"]) == (old["index"], old["predicted_m"])
        for m in old["errors_m"]:
            assert new["errors_m"][m] == pytest.approx(old["errors_m"][m] - 70)


def test_promotion_fails_when_position_gains_cost_independent_range_accuracy():
    radii = dict.fromkeys(MODELS, 2.0)
    pos = [
        {
            "target_utc": f"2019-09-0{d}",
            "errors_rtn_m": {m: [1.0 if m == "physics" else 0.5, 0.0, 0.0] for m in MODELS},
        }
        for d in (1, 2)
    ]
    ranges = [{"errors_m": {m: 1.0 if m == "physics" else 1.2 for m in MODELS}}]
    group = summarize(pos, ranges, radii)
    ships = {k: group for k in ("s3a", "s3b")}
    blocks = {f"{k}/2019-{m:02}-01": group for k in ships for m in (9, 11)}
    out = decision("ridge", ships, blocks)
    assert group["paired95_pct"]["ridge"] == pytest.approx([50.0, 50.0])
    assert not out["pass"] and out["recommended"] == "physics"
    assert not out["per_spacecraft"]["s3b"]["laser_within_five_percent"]


def test_radial_ablation_keeps_the_original_weights_and_two_physical_coordinates():
    settings = FEB.parent / "transfer/reference"
    x = np.random.default_rng(412).normal(size=(4, 12, len(FEATURES)))
    full = corrections_for(x, settings, radial_only=False)
    projected = corrections_for(x, settings, radial_only=True)
    assert list(projected) == ["physics", "ridge", "gru"]
    for m, c in projected.items():
        np.testing.assert_array_equal(c[:, 0], full[m][:, 0])
        np.testing.assert_array_equal(c[:, 1:], np.zeros((len(x), 2)))


def test_radial_rule_prefers_ridge_and_separately_requires_adequate_interval_coverage():
    radii = dict.fromkeys(("physics", "ridge", "gru"), 2.0)
    pos = [
        {
            "target_utc": f"2020-02-0{d}",
            "errors_rtn_m": {m: [1.0 if m == "physics" else 0.4, 0.0, 0.0] for m in radii},
        }
        for d in (1, 2)
    ]
    laser = [{"errors_m": dict.fromkeys(radii, 1.0)}]
    group = summarize(pos, laser, radii, radii)
    ships = {k: group for k in ("s3a", "s3b")}
    blocks = {f"{s}/2020-{m:02}-01": group for s in ships for m in (2, 6, 10)}
    good = radial_decision(ships, blocks)
    assert good["qualifies"] == {"ridge": True, "gru": True} and good["recommended"] == "ridge"
    assert not good["neural_win"]
    too_narrow = {k: 0.1 for k in radii}
    ships["s3b"] = summarize(pos, laser, radii, too_narrow)
    assert radial_decision(ships, blocks)["recommended"] == "physics"
