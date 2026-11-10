import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from lsq_iod.frames import j2000_eci
from lsq_iod.tracking.sentinel_data import _crd_sessions, _laser, prepare


def _session(release, tof, month, bad=0):
    return f"""H2 EXMP 1234 1 3 3
H3 sentinel3a 1601101 8010 41335 0 1
H4 1 2017 {month} 1 23 59 58 2017 02 02 00 00 08 {release} 0 0 0 1 0 2 {bad}
c0 0 532.1 std
20 86398.0 900 280 35 0
20 8.0 910 290 45 0
11 3.0 {tof} std 2 15 6 20
h8
"""


def test_normal_points_keep_highest_release_handle_midnight_and_use_two_way_time():
    raw = _session(0, 0.005, "2") + _session(1, 0.006, "02") + _session(3, 0.007, "03")
    sessions = _crd_sessions(raw, date(2017, 2, 1), date(2017, 2, 4))
    result = _laser(sessions, lambda *_: (np.ones(3), np.zeros(3)))
    np.testing.assert_allclose(result["slr_utc_mjd"], [57786 + 3 / 86400], rtol=0, atol=1e-11)
    assert result["slr_sod"].tolist() == ["12340103"]
    assert result["slr_pressure_hpa"].tolist() == [905]
    assert result["slr_range_m"][0] == pytest.approx(0.006 * 299792458 / 2)
    assert result["slr_release"].tolist() == [1]
    assert _crd_sessions(_session(1, 0.006, "02", bad=2), date(2017, 2, 1), date(2017, 2, 4)) == []


def test_conflicting_laser_releases_at_the_same_epoch_are_not_silently_mixed():
    with pytest.raises(ValueError, match="conflicting equal releases"):
        _crd_sessions(_session(0, 0.005, "2") + _session(0, 0.006, "2"), date(2017, 2, 1), date(2017, 2, 4))


def test_same_epoch_observations_of_the_two_spacecraft_remain_distinct():
    first = _session(0, 0.005, "2")
    second = _session(0, 0.006, "2").replace("sentinel3a 1601101 8010 41335", "sentinel3b 1803901 8011 43437")
    for target, expected in ((1601101, 0.005), (1803901, 0.006)):
        sessions = _crd_sessions(first + second, date(2017, 2, 1), date(2017, 2, 4), target_id=target)
        ranges = _laser(sessions, lambda *_: (np.ones(3), np.zeros(3)))
        assert ranges["slr_tof_s"].tolist() == [expected]


def test_sentinel_3b_uses_its_dated_mass_history_and_its_own_reflector_origin():
    folder = Path(__file__).resolve().parents[1] / "docs/tracking/transfer/data/s3b"
    for start, x in (("2019-09-01", 1.491), ("2019-11-01", 1.492)):
        with np.load(folder / f"{start}.npz", allow_pickle=False) as d:
            center = d["slr_com_body_m"]
            np.testing.assert_allclose(np.unique(center, axis=0), [[x, 0.213, 0.012]])
            origin = center + d["slr_com_to_lrr_body_m"]
            np.testing.assert_allclose(np.unique(origin, axis=0), [[1.134030, 0.637905, 0.801180]])


def test_calendar_and_source_digests_are_verified_before_normalizing(tmp_path):
    source = Path(__file__).resolve().parents[1] / "docs/tracking/observatory/sentinel-data/sources.json"
    with pytest.raises(ValueError, match="manifest does not match the selected dates"):
        prepare(tmp_path, tmp_path / "out.npz", start=date(2017, 8, 1), manifest=source)
    original = json.loads(source.read_text())
    (tmp_path / next(iter(original))).write_bytes(b"unrelated file, correct name")
    with pytest.raises(ValueError, match="pinned size/SHA-256"):
        prepare(tmp_path, tmp_path / "out.npz", start=date(2017, 2, 1), manifest=source)
    with pytest.raises(ValueError, match="leap second"):
        prepare(tmp_path, tmp_path / "out.npz", start=date(2016, 12, 30))


def test_archived_orbits_and_laser_returns_have_overlapping_time_coverage():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/tracking/observatory/sentinel-data/sentinel3a-20170201-03.npz"
    )
    with np.load(path, allow_pickle=False) as d:
        t = d["orbit_utc_mjd"]
        assert len(t) == 8638 and len(d["slr_utc_mjd"]) == 577
        assert t[0] < d["slr_utc_mjd"].min() < d["slr_utc_mjd"].max() < t[-1]
        assert len(np.unique(d["slr_station"])) == 11
        assert np.unique(d["slr_epoch_event"]).tolist() == [2]
        assert np.all(d["slr_station_delay_corrected"]) and not np.any(d["slr_trop_corrected"])
        np.testing.assert_allclose(d["slr_range_m"], d["slr_tof_s"] * 299792458 / 2)
        diff = np.diff(t) * 86400
        np.testing.assert_allclose(diff, np.round(diff / 30) * 30, atol=2e-6)
        assert np.max(diff) == pytest.approx(60, abs=2e-6)


def test_august_operational_fixture_recovers_the_native_celestial_position_at_utc_midnight():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/tracking/observatory/sentinel-data-august/sentinel3a-20170801-03.npz"
    )
    with np.load(path, allow_pickle=False) as d:
        mjd = d["orbit_utc_mjd"][0]
        assert mjd == 57966.0
        inertial = j2000_eci(mjd, d["eop"]).T @ d["orbit_ecef_m"][0]
    # TU Graz operational file, GPS MJD 57966.000208333333350907, 18 seconds ahead of UTC.
    np.testing.assert_allclose(
        inertial, [-1584102.427841257, 5585842.595143361, 4219771.509912645], rtol=0, atol=1e-4
    )
