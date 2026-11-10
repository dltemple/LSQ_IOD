from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

from lsq_iod.constants import Constants as C
from lsq_iod.frames import j2000_eci
from lsq_iod.tracking.sentinel_laser import predict_ranges


def _station():
    eop = np.zeros((13, 3))
    eop[3] = [57784, 57785, 57786]
    eop[12] = 37
    return {
        "slr_utc_mjd": np.array([57785.0]),
        "slr_epoch_event": np.array([2]),
        "slr_range_type": np.array([2]),
        "station_ecef_m": np.array([[C.RE, 0, 0]]),
        "slr_com_to_lrr_body_m": np.zeros((1, 3)),
        "slr_com_corrected": np.array([True]),
        "slr_trop_corrected": np.array([True]),
        "slr_station_delay_corrected": np.array([True]),
        "slr_pressure_hpa": np.array([1013.25]),
        "slr_temperature_k": np.array([288.15]),
        "slr_humidity_pct": np.array([50.0]),
        "slr_wavelength_nm": np.array([532.0]),
        "eop": eop,
    }


def _line(p, v):
    def state_at(t):
        return np.column_stack((p + t[:, None] * v, np.broadcast_to(v, (len(t), 3))))

    return state_at


def test_station_transmit_and_receive_light_cones_for_a_moving_target_use_no_observed_range():
    data = _station()
    site = data["station_ecef_m"][0]
    rot0 = j2000_eci(57785.0, data["eop"]).T
    p = rot0 @ (site + [850_000.0, 1_150_000.0, 150_000.0])
    v = rot0 @ [1200.0, -6900.0, 2000.0]

    def path(r1, r2):
        rho = np.linalg.norm(r1 - r2)
        r = np.linalg.norm(r1) + np.linalg.norm(r2)
        return rho + 2 * C.GM_Earth / C.CMPS**2 * np.log((r + rho) / (r - rho))

    # Independent scalar roots; the reception station rotates during both flight legs.
    up = brentq(lambda t: C.CMPS * t - path(rot0 @ site, p + t * v), 0, 0.1)
    target = p + v * up

    def rx(t):
        return j2000_eci(57785 + (up + t) / C.DAYSEC, data["eop"]).T @ site

    down = brentq(lambda t: C.CMPS * t - path(target, rx(t)), 0, 0.1)
    out = predict_ranges(_line(p, v), data, [0])
    assert out["uplink_s"][0] == pytest.approx(up, abs=5e-13)
    assert out["downlink_s"][0] == pytest.approx(down, abs=5e-13)
    assert out["predicted_m"][0] == pytest.approx(C.CMPS * (up + down) / 2, abs=0.0001)
    assert abs(out["predicted_m"][0] - np.linalg.norm(p - rot0 @ site)) > 10
    assert 0.001 < out["shapiro_m"][0] < 0.004
    data.update(slr_tof_s=np.array([np.nan]), slr_range_m=np.array([1e12]))
    np.testing.assert_array_equal(out["predicted_m"], predict_ranges(_line(p, v), data, [0])["predicted_m"])


def test_station_weather_and_nadir_offset_follow_crd_correction_flags():
    d = _station()
    rotate = j2000_eci(57785.0, d["eop"]).T
    p = rotate @ [C.RE + 815_000.0, 0.0, 0.0]
    v = rotate @ [0.0, 0.0, 7500.0]
    state = _line(p, v)
    d["slr_com_to_lrr_body_m"][0] = [0.0, 0.0, 1.0]
    corrected = predict_ranges(state, d, [0])
    assert corrected["tropo_m"][0] == 0
    d["slr_com_corrected"][0] = False
    d["slr_trop_corrected"][0] = False
    raw = predict_ranges(state, d, [0])
    assert raw["geometric_m"][0] - corrected["geometric_m"][0] == pytest.approx(-1.0, abs=5e-5)
    assert raw["elevation_deg"][0] > 89.99
    assert raw["tropo_m"][0] == pytest.approx(2.46, abs=0.02)
    np.testing.assert_allclose(raw["predicted_m"], raw["geometric_m"] + raw["tropo_m"] + raw["shapiro_m"])
    d["slr_pressure_hpa"][0] = 800
    assert predict_ranges(state, d, [0])["tropo_m"][0] < raw["tropo_m"][0] - 0.4


def test_unsupported_receive_epoch_and_uncalibrated_station_are_rejected():
    data = _station()
    data["slr_epoch_event"][0] = 0
    with pytest.raises(ValueError, match="ground transmit"):
        predict_ranges(None, data, [0])
    data["slr_epoch_event"][0] = 2
    data["slr_station_delay_corrected"][0] = False
    with pytest.raises(ValueError, match="system-delay"):
        predict_ranges(None, data, [0])


def test_first_day_gps_geometry_reproduces_independent_laser_ranges():
    path = (
        Path(__file__).resolve().parents[1]
        / "docs/tracking/observatory/sentinel-data/sentinel3a-20170201-03.npz"
    )
    with np.load(path, allow_pickle=False) as d:
        take = d["orbit_utc_mjd"] < 57786.0
        mjd = d["orbit_utc_mjd"][take]
        pos = np.einsum("nji,nj->ni", j2000_eci(mjd, d["eop"]), d["orbit_ecef_m"][take])
        orbit = make_interp_spline((mjd - 57785.0) * C.DAYSEC, pos, k=5)
        ix = np.flatnonzero(d["slr_utc_mjd"] < 57786.0)
        pred = predict_ranges(lambda t: np.column_stack((orbit(t), orbit(t, 1))), d, ix)
        error = d["slr_range_m"][ix] - pred["predicted_m"]
    assert len(error) == 130
    assert np.sqrt(np.mean(error**2)) < 0.1
