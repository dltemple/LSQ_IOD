"""Reduce three calendar days of archived Sentinel-3 GNSS orbits and ILRS laser measurements."""

import argparse
import gzip
import hashlib
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypedDict

import erfa
import numpy as np

from ..frames import j2000_eci

_MJD0 = date(1858, 11, 17)
_START = date(2017, 2, 1)
_DAYS = 3
_DAY = 86400
_C = 299792458.0
# ILRS COSPAR IDs and mechanical LRR origins (m), GMV-CPOD-TN-0027 v2.0, Table 3-8.
_SPACECRAFT = {
    "s3a": ("sentinel3a", 1601101, (1.134030, 0.647905, 0.801180)),
    "s3b": ("sentinel3b", 1803901, (1.134030, 0.637905, 0.801180)),
}


class _Session(TypedDict):
    start: datetime
    station: tuple[str, str, int]
    release: int
    flags: tuple[int, ...]
    config: dict[str, float]
    met: list[list[float]]
    points: list[tuple[float, float, str, int]]


def _mjd(d):
    return (d - _MJD0).days


def _sinex_date(s):
    y, day, seconds = map(int, s.split(":"))
    if (y, day, seconds) == (0, 0, 0):
        return None
    return _mjd(date(y + (1900 if y >= 60 else 2000), 1, 1)) + day - 1 + seconds / _DAY


def _block(path, name):
    in_block = False
    for line in path.read_text(encoding="latin1").splitlines():
        if line.startswith("+" + name):
            in_block = True
        elif line.startswith("-" + name):
            break
        elif in_block and line.startswith(" ") and line.strip():
            yield line.split()


def _covers(t, begin, end):
    return (begin is None or begin <= t) and (end is None or t < end)


def _station_models(coordinate_file, eccentricity_file):
    intervals = {}
    for v in _block(coordinate_file, "SOLUTION/EPOCHS"):
        intervals[tuple(v[:3])] = tuple(_sinex_date(d) for d in v[4:6])
    estimates: dict[tuple[str, ...], dict[str, tuple[float, float | None]]] = {}
    for v in _block(coordinate_file, "SOLUTION/ESTIMATE"):
        name = v[1]
        if name in {"STAX", "STAY", "STAZ", "VELX", "VELY", "VELZ"}:
            estimates.setdefault(tuple(v[2:5]), {})[name] = (float(v[8]), _sinex_date(v[5]))
    ecc = list(_block(eccentricity_file, "SITE/ECCENTRICITY"))

    def evaluate(sod, mjd):
        keys = [k for k, interval in intervals.items() if k[0] == sod[:4] and _covers(mjd, *interval)]
        if len(keys) != 1:
            raise ValueError(f"expected one valid station solution for {sod} at {mjd}, found {keys}")
        params = estimates[keys[0]]
        xyz = np.array([params["STA" + axis][0] for axis in "XYZ"])
        vel = np.array([params["VEL" + axis][0] for axis in "XYZ"])
        ref = params["STAX"][1]
        if ref is None or any(p[1] != ref for p in params.values()):
            raise ValueError("station parameters have inconsistent reference epochs")
        rows = [
            v
            for v in ecc
            if v[0] == sod[:4] and v[-1] == sod and _covers(mjd, _sinex_date(v[4]), _sinex_date(v[5]))
        ]
        if len(rows) != 1 or rows[0][6] != "XYZ":
            raise ValueError(f"expected one dated station XYZ eccentricity for {sod} at {mjd}")
        delta = np.array(rows[0][7:10], dtype=float)
        return xyz + (mjd - ref) / 365.25 * vel + delta, delta

    return evaluate


def _crd_sessions(text, start, stop, *, target_id=1601101):
    """Choose the highest release of a dated normal-point session, retaining all its returns."""
    sessions: dict[tuple[datetime, str], _Session] = {}
    station = None
    target = False
    current: _Session | None = None
    for line in text.splitlines():
        a = line.split()
        if not a:
            continue
        tag = a[0].lower()
        if tag == "h2":
            station = (a[1], a[2] + f"{int(a[3]):02d}{int(a[4]):02d}", int(a[5]))
        elif tag == "h3":
            target = int(a[2]) == target_id
        elif tag == "h4":
            year, month, day, hour, minute, second = map(int, a[2:8])
            start_time = datetime(year, month, day, hour, minute, second)
            current = None
            if target and start <= start_time.date() < stop and int(a[1]) == 1:
                if station is None or station[2] not in (3, 4, 7) or int(a[20]) != 2:
                    raise ValueError("expected two-way CRD normal points in a documented UTC realization")
                current = {
                    "start": start_time,
                    "station": station,
                    "release": int(a[14]),
                    "flags": tuple(map(int, a[15:22])),
                    "config": {},
                    "met": [],
                    "points": [],
                }
        elif current is not None:
            if tag == "c0":
                current["config"][a[3]] = float(a[2])
            elif tag == "20":
                current["met"].append([float(s) for s in a[1:5]])
            elif tag == "11":
                if int(a[4]) != 2:
                    raise ValueError("expected ground transmit epochs (CRD event 2)")
                current["points"].append((float(a[1]), float(a[2]), a[3], int(a[4])))
            elif tag == "h8":
                key = (current["start"], current["station"][1])
                prev = sessions.get(key)
                if prev is not None and prev["release"] == current["release"] and prev != current:
                    raise ValueError("conflicting equal releases of a CRD session")
                if prev is None or prev["release"] < current["release"]:
                    sessions[key] = current
                current = None
    return [v for _, v in sorted(sessions.items()) if v["flags"][-1] == 0]


def _laser(sessions, station_model):
    data: dict[str, list[Any]] = {}
    seen = set()
    for i, sess in enumerate(sessions):
        begin = sess["start"]
        met = np.array(sess["met"], dtype=float)
        if not met.size:
            raise ValueError("missing session meteorology")
        # CRD timestamps are seconds of UTC day and may roll over in a session.
        start_seconds = begin.hour * 3600 + begin.minute * 60 + begin.second
        met[:, 0] += np.where(met[:, 0] < start_seconds - _DAY / 2, _DAY, 0)
        met = met[np.argsort(met[:, 0])]
        for raw, tof, config, event in sess["points"]:
            t = raw + (_DAY if raw < start_seconds - _DAY / 2 else 0)
            mjd = _mjd(begin.date()) + t / _DAY
            label, sod, scale = sess["station"]
            unique = (sod, mjd, config)
            if unique in seen:
                raise ValueError("overlapping CRD sessions contain the same station measurement")
            seen.add(unique)
            xyz, ecc = station_model(sod, mjd)
            pressure, temperature, humidity = (float(np.interp(t, met[:, 0], met[:, k])) for k in (1, 2, 3))
            trop, com, amplitude, system, spacecraft, kind, quality = sess["flags"]
            row = {
                "slr_utc_mjd": mjd,
                "slr_tof_s": tof,
                "slr_range_m": tof * _C / 2,
                "slr_station": sod[:4],
                "slr_station_name": label,
                "slr_sod": sod,
                "slr_session": i,
                "station_ecef_m": xyz,
                "station_eccentricity_m": ecc,
                "slr_pressure_hpa": pressure,
                "slr_temperature_k": temperature,
                "slr_humidity_pct": humidity,
                "slr_wavelength_nm": sess["config"][config],
                "slr_epoch_event": event,
                "slr_range_type": kind,
                "slr_utc_realization": scale,
                "slr_trop_corrected": bool(trop),
                "slr_com_corrected": bool(com),
                "slr_receive_amplitude_corrected": bool(amplitude),
                "slr_station_delay_corrected": bool(system),
                "slr_spacecraft_delay_corrected": bool(spacecraft),
                "slr_quality_alert": quality,
                "slr_release": sess["release"],
            }
            for name, value in row.items():
                data.setdefault(name, []).append(value)
    order = np.argsort(np.asarray(data["slr_utc_mjd"]), kind="stable")
    return {k: np.asarray(v)[order] for k, v in data.items()}


def _earth_orientation(path, start, stop):
    records = []
    for line in path.read_text().splitlines():
        day = int(float(line[7:15]))
        if start - 1 <= day <= stop + 1:
            date_utc = _MJD0 + timedelta(days=day)
            # Use Bulletin B final x/y, UT1-UTC and dX/dY; LOD comes from Bulletin A.
            records.append(
                [
                    date_utc.year,
                    date_utc.month,
                    date_utc.day,
                    day,
                    float(line[134:144]),
                    float(line[144:154]),
                    float(line[154:165]),
                    float(line[79:86]) / 1000,
                    0.0,
                    0.0,
                    float(line[165:175]) / 1000,
                    float(line[175:185]) / 1000,
                    erfa.dat(date_utc.year, date_utc.month, date_utc.day, 0.0),
                ]
            )
    if len(records) != stop - start + 3:
        raise ValueError("incomplete daily EOP coverage")
    return np.array(records).T


def _orbit_points(path, product):
    with gzip.open(path, "rt") as f:
        if product == "tvgogo-v3":
            if "ECEF, Geodetic Datum: IGS14" not in f.readline() or "MJD GPS time" not in f.readline():
                raise ValueError("expected TVGOGO v3 ECEF IGS14 positions at GPS epochs")
            return np.loadtxt(f, usecols=(0, 1, 2, 3))
        if product != "operational":
            raise ValueError(f"unknown orbit product: {product}")
        if f.readline().strip() != "groops instrument version=20200123" or f.readline().strip() != "# ORBIT":
            raise ValueError("expected GROOPS operational orbit instrument version 20200123")
        if f.readline().split() != ["-6", "1"] or "data0: pos x [m]" not in f.readline():
            raise ValueError("expected a single GROOPS Cartesian position arc in metres")
        f.readline()  # separator
        count = int(f.readline().strip())
        points = np.loadtxt(f, usecols=(0, 1, 2, 3))
        if len(points) != count:
            raise ValueError("incomplete GROOPS orbit arc")
        return points


def prepare(
    source: Path,
    output: Path,
    *,
    start: date = _START,
    manifest: Path | None = None,
    product="tvgogo-v3",
    satellite="s3a",
):
    """Normalize a fixed three-day slice without selecting observations by residual."""
    if satellite not in _SPACECRAFT:
        raise ValueError(f"unsupported Sentinel spacecraft: {satellite}")
    target_name, target_id, reflector = _SPACECRAFT[satellite]
    stop = start + timedelta(days=_DAYS)
    dates = [start + timedelta(days=i) for i in range(_DAYS)]
    orbit_files = [source / f"kin-{d}.txt.gz" for d in dates]
    crd_files = sorted({source / f"{target_name}_{d:%Y%m}.npt" for d in dates})
    mass_filename = f"{satellite}.mhf"
    if manifest is not None:
        inputs = json.loads(manifest.read_text())
        expected = {p.name for p in orbit_files + crd_files} | {
            "finals2000A.all",
            "slrf2014b.snx",
            "ecc_xyz.snx",
            mass_filename,
        }
        if set(inputs) != expected:
            raise ValueError("manifest does not match the selected dates and reference files")
        for name, entry in inputs.items():
            raw = (source / name).read_bytes()
            if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"source does not match pinned size/SHA-256: {name}")
    tai_offsets = {float(erfa.dat(d.year, d.month, d.day, 0.0)) for d in [*dates, stop]}
    if len(tai_offsets) != 1:
        raise ValueError("this integer-second reduction cannot span a UTC leap second")
    gps_minus_utc = tai_offsets.pop() - 19.0
    full = np.concatenate([_orbit_points(path, product) for path in orbit_files])
    seconds = np.rint((full[:, 0] - _mjd(start)) * _DAY - gps_minus_utc).astype(int)
    utc = full[:, 0] - gps_minus_utc / _DAY
    if np.any(np.diff(seconds) <= 0) or np.max(abs((utc - _mjd(start)) * _DAY - seconds)) > 2e-6:
        raise ValueError("GPS reference epochs are not unique chronological integer seconds")
    sample = (seconds >= 0) & (seconds < _DAYS * _DAY) & (seconds % 30 == 0)
    sessions = _crd_sessions("\n".join(p.read_text() for p in crd_files), start, stop, target_id=target_id)
    if not sessions:
        raise ValueError(f"no eligible CRD sessions for {target_name} (COSPAR {target_id})")
    station_model = _station_models(source / "slrf2014b.snx", source / "ecc_xyz.snx")
    data = _laser(sessions, station_model)
    mass = np.loadtxt(source / mass_filename)
    mass_mjd = np.array(
        [_mjd(date(*map(int, row[:3]))) + (row[3] * 3600 + row[4] * 60 + row[5]) / _DAY for row in mass]
    )
    index = np.searchsorted(mass_mjd, data["slr_utc_mjd"], side="right") - 1
    if np.any(index < 0) or np.any(np.diff(mass_mjd) <= 0):
        raise ValueError("no dated mass-center record for the selected laser epochs")
    com = mass[index, 7:10]
    eop = _earth_orientation(source / "finals2000A.all", _mjd(start), _mjd(stop))
    positions = full[sample, 1:]
    if product == "operational":
        positions = np.einsum("nij,nj->ni", j2000_eci(utc[sample], eop), positions)
    data.update(
        orbit_utc_mjd=utc[sample],
        orbit_ecef_m=positions,
        eop=eop,
        slr_com_body_m=com,
        slr_com_to_lrr_body_m=np.array(reflector) - com,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **data)
    return {
        "dates_utc": [str(d) for d in dates],
        "original_orbit_positions": len(full),
        "retained_orbit_positions": int(np.count_nonzero(sample)),
        "observed_normal_points": len(data["slr_utc_mjd"]),
        "sessions": len(sessions),
        "stations": sorted(set(data["slr_station"].tolist())),
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--product", choices=("tvgogo-v3", "operational"), default="tvgogo-v3")
    parser.add_argument("--satellite", choices=tuple(_SPACECRAFT), default="s3a")
    parser.add_argument(
        "--start", type=date.fromisoformat, default=_START, help="first UTC date (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--manifest", type=Path, help="verify the eight original files against their SHA-256s"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.source,
                args.output,
                start=args.start,
                manifest=args.manifest,
                product=args.product,
                satellite=args.satellite,
            ),
            indent=2,
        )
    )
