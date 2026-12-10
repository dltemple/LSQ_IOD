"""Check the held-out laser arcs against navigation on both sides of each return.

This reference-only calculation intentionally uses an independent ERFA rotation, quintic position
interpolator and two Brent light-time roots. It is not the one-revolution forecasting path.
"""

import argparse
import gzip
import hashlib
import json
from datetime import date
from pathlib import Path

import erfa
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
C = 299792458.0
GM = 398600441500000.0
E2 = 2 / 298.257223563 - 1 / 298.257223563**2


def axes(position):
    lon, lat, height = erfa.gc2gd(1, position)
    east = np.array([-np.sin(lon), np.cos(lon), 0])
    up = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return east, np.cross(up, east), up, lat, height


def check(sat, first, raw_dir, native):
    with np.load(HERE / sat / f"{first}.npz", allow_pickle=False) as f:
        data = dict(f)
    start = (first - date(1858, 11, 17)).days
    tx_epochs = (data["slr_utc_mjd"] - start) * 86400
    eop = data["eop"]

    def rotation(seconds):
        fraction = np.asarray(seconds) / 86400
        day = start + fraction
        xp, yp = (np.interp(day, eop[3], eop[k]) * np.pi / 648000 for k in (4, 5))
        ut1 = np.interp(day, eop[3], eop[6])
        return erfa.c2t06a(
            2400000.5 + start, fraction + 69.184 / 86400, 2400000.5 + start, fraction + ut1 / 86400, xp, yp
        )

    if native:
        rows = []
        sources = json.loads((HERE / sat / f"{first}.sources.json").read_text())
        for day in range(1, 4):
            path = raw_dir / sat / str(first) / f"kin-{first.replace(day=day)}.txt.gz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != sources[path.name]["sha256"]:
                raise ValueError(f"{path.name} does not match the pinned GNSS source")
            with gzip.open(path, "rt") as stream:
                rows.append(np.loadtxt(stream, skiprows=6, usecols=(0, 1, 2, 3)))
        pos = np.concatenate(rows)
        seconds, nav = (pos[:, 0] - start) * 86400 - 18, pos[:, 1:]
    else:
        seconds = np.rint((data["orbit_utc_mjd"] - start) * 86400)
        nav = np.einsum("nij,ni->nj", rotation(seconds), data["orbit_ecef_m"])
    spline = make_interp_spline(seconds, nav, k=5)

    def reflector(epoch, lever):
        rot = rotation(epoch)
        pos = spline(epoch)
        fixed = rot @ pos
        velocity = rot @ spline(epoch, nu=1) - np.cross([0, 0, 7.292115e-5], fixed)
        east, north, up, lat, height = axes(fixed)
        factor = 1 - E2 * np.sin(lat) ** 2
        prime, meridian = 6378137 / np.sqrt(factor), 6378137 * (1 - E2) / factor**1.5
        track = (velocity @ east) * prime / (prime + height) * east
        track += (velocity @ north) * meridian / (meridian + height) * north
        x, z = -track / np.linalg.norm(track), -up
        return pos + rot.T @ np.column_stack((x, np.cross(z, x), z)) @ lever

    def predicted_range(k, tx):
        site = data["station_ecef_m"][k]
        _, _, up, lat, height = axes(site)
        p, t, rh, lam = (
            data["slr_" + name][k]
            for name in ("pressure_hpa", "temperature_k", "humidity_pct", "wavelength_nm")
        )
        lam /= 1000
        water = 0.01 * np.exp(1.2378847e-5 * t**2 - 0.019121316 * t + 33.93711047 - 6343.1645 / t)
        water *= (1.00062 + 3.14e-6 * p + 5.6e-7 * (t - 273.15) ** 2) * rh / 100
        a = 0.002357 * p + 0.000141 * water
        kappa = 1.163 - 0.00968 * np.cos(2 * lat) - 0.00104 * t + 0.00001435 * p
        b = 1.084e-8 * p * t * kappa + 4.734e-8 * p**2 / t * 2 / (3 - 1 / kappa)
        mm = (0.965 + 0.0164 / lam**2 + 0.000228 / lam**4) / (
            1 - 0.0026 * np.cos(2 * lat) - 0.00031 * height / 1000
        )
        lever = np.zeros(3) if data["slr_com_corrected"][k] else data["slr_com_to_lrr_body_m"][k]

        def path(target, rot):
            station = rot.T @ site
            delta = target - station
            length = np.linalg.norm(delta)
            sine = up @ (rot @ delta) / length
            air = (
                0 if data["slr_trop_corrected"][k] else mm * (a + b) / (sine + b / ((a + b) * (sine + 0.01)))
            )
            total = np.linalg.norm(station) + np.linalg.norm(target)
            return length + air + 2 * GM / C**2 * np.log((total + length) / (total - length))

        tx_rot = rotation(tx)
        uplink = brentq(lambda t: C * t - path(reflector(tx + t, lever), tx_rot), 0, 0.05, xtol=1e-15)
        target = reflector(tx + uplink, lever)
        downlink = brentq(lambda t: C * t - path(target, rotation(tx + uplink + t)), 0, 0.05, xtol=1e-15)
        return C * (uplink + downlink) / 2

    records: list[dict] = []
    unsupported = []
    for k, tx in enumerate(tx_epochs):
        i = int(np.searchsorted(seconds, tx))
        left = max(0, min(i - 4, len(seconds) - 8))
        if i == 0 or i >= len(seconds) or (not native and max(np.diff(seconds[left : left + 8])) > 90):
            unsupported.append(k)
            continue
        calculated = predicted_range(k, tx)
        records.append(
            {
                "index": k,
                "station": str(data["slr_station"][k]),
                "utc_day": 1 + int(tx // 86400),
                "bracket_seconds": float(seconds[i] - seconds[i - 1]),
                "observed_minus_reference_m": float(data["slr_tof_s"][k] * C / 2 - calculated),
            }
        )

    def summary(selected):
        errors = np.asarray([r["observed_minus_reference_m"] for r in selected])
        return {"n": len(errors), "rms_m": float(np.sqrt(np.mean(errors**2))), "bias_m": float(errors.mean())}

    return {
        "all": summary(records),
        "by_station": {
            s: summary([r for r in records if r["station"] == s])
            for s in sorted({r["station"] for r in records})
        },
        "by_day": {d: summary([r for r in records if r["utc_day"] == d]) for d in (1, 2, 3)},
        "unsupported_indices": unsupported,
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root", required=True, type=Path, help="the original files verified by rebuild.py"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--year", type=int, choices=(2019, 2020), default=2019)
    args = parser.parse_args()
    result = {}
    for spacecraft in ("s3a", "s3b"):
        for month in (9, 11) if args.year == 2019 else (2, 6, 10):
            first = date(args.year, month, 1)
            result[f"{spacecraft}/{first}"] = {
                label: check(spacecraft, first, args.raw_root, native)
                for label, native in (("grid_30s", False), ("native", True))
            }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
