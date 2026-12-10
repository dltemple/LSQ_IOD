"""Verify the portable research exhibit, including its scientific numbers, with just Python 3.10+."""

import argparse
import gzip
import hashlib
import json
import math
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def close(got, expected, where, abs_tol=1e-8):
    if not math.isclose(got, expected, rel_tol=1e-10, abs_tol=abs_tol):
        raise ValueError(f"{where}: calculated {got}, recorded {expected}")


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    norm = math.hypot(*a)
    return tuple(v / norm for v in a)


def orbit(folder):
    result = read(folder / "results.json")
    records = read(folder / "records.json")
    methods = result["models"]
    positions = defaultdict(list)
    ranges = defaultdict(list)
    seen_positions, seen_laser = set(), set()
    for r in records["origins"]:
        identity = (r["sat"], r["origin_utc"])
        if identity in seen_positions or r["last_fix_s"] > r["origin_s"]:
            raise ValueError(f"duplicate origin or future input: {identity}")
        seen_positions.add(identity)
        state = r["physics_terminal"]
        rad = unit(state[:3])
        norm = unit(cross(rad, state[3:]))
        frame = (rad, cross(norm, rad), norm)
        delta = [a - b for a, b in zip(state[:3], r["reference_m"], strict=True)]
        raw = [sum(a * b for a, b in zip(axis, delta, strict=True)) for axis in frame]
        for m in methods:
            correction = r["corrections_rtn_m"][m]
            if "radial_radius_m" in result and correction[1:] != [0.0, 0.0]:
                raise ValueError(f"a radial correction changed the orbital plane: {identity}")
            e = [v + d for v, d in zip(raw, correction, strict=True)]
            for a, b in zip(e, r["errors_rtn_m"][m], strict=True):
                close(a, b, identity)
            for group in (r["sat"], r["sat"] + "/" + r["block"]):
                positions[group, m].append((math.hypot(*e), abs(e[0])))
    for r in records["laser"]:
        identity = (r["sat"], r["block"], r["index"])
        if identity in seen_laser or not 3600 <= r["lead_s"] < 7200:
            raise ValueError(f"duplicate laser point or wrong lead: {identity}")
        seen_laser.add(identity)
        for m in methods:
            residual = r["predicted_m"][m] - r["observed_m"]
            close(residual, r["errors_m"][m], identity)
            for group in (r["sat"], r["sat"] + "/" + r["block"]):
                ranges[group, m].append(residual)
    for group, entry in (result["blocks"] | result["spacecraft"]).items():
        for m, stats in entry["models"].items():
            p, rad = zip(*positions[group, m], strict=True)
            obs = ranges[group, m]
            close(len(p), stats["n"], group)
            close(len(obs), stats["laser_n"], group)
            for seq, stat in ((p, "rmse_m"), (rad, "radial_rmse_m"), (obs, "laser_rmse_m")):
                if seq:
                    close(math.sqrt(math.fsum(v * v for v in seq) / len(seq)), stats[stat], (group, m, stat))
            close(sum(v <= stats["radius_m"] for v in p), stats["hits"], group)
            if "radial_radius_m" in stats:
                close(sum(v <= stats["radial_radius_m"] for v in rad), stats["radial_hits"], group)
    print(
        f"{folder.parent.name}: {len(seen_positions)} one-orbit positions, {len(seen_laser)} independent laser ranges"
    )


def coast():
    root = HERE / "coast"
    ref = root / "reference"
    data = root / "data"
    summary = read(ref / "coast-results.json")
    lock = read(ref / "coast-lock.json")
    series = defaultdict(dict)
    for item in read(data / "test.json")["files"]:
        raw = gzip.decompress((data / item["name"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise ValueError(item["name"])
        records = json.loads(raw)
        for row in records.get("data", records.get("predictions", [])):
            if row["v"] not in (None, ""):
                series[item["station"], item["product"]][datetime.fromisoformat(row["t"])] = float(row["v"])
    total = 0
    hour = timedelta(hours=1)
    for station, scores in summary["stations"].items():
        water, tides = (series[station, key] for key in ("hourly_height", "predictions"))
        errors = defaultdict(list)
        for t in sorted(water):
            try:
                historical = [water[t - hour * j] - tides[t - hour * j] for j in range(23, -1, -1)]
                lead = t + 6 * hour
                level, tide = water[lead], tides[lead]
            except KeyError:
                continue
            reg = lock["intercept_m"] + sum(
                (x - c) * w / s
                for x, c, w, s in zip(
                    historical, lock["center_m"], lock["ridge_m"], lock["scale_m"], strict=True
                )
            )
            for m, d in (("tide", 0.0), ("persistence", historical[-1]), ("ridge", reg)):
                errors[m].append(tide + d - level)
        for m, err in errors.items():
            stats = scores["methods"][m]
            close(len(err), stats["n"], (station, m))
            close(100 * math.sqrt(math.fsum(e * e for e in err) / len(err)), stats["rmse_cm"], (station, m))
            close(sum(abs(e) <= lock["radius90_m"][m] for e in err), stats["hits90"], (station, m))
        total += len(errors["ridge"])
    print(f"coast: {total} six-hour forecasts reconstructed from the NOAA gauge and tide records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh-manifest",
        action="store_true",
        help="after a deliberate change, fingerprint the files staged in this exhibit",
    )
    refresh = parser.parse_args().refresh_manifest
    if not refresh:
        files = read(HERE / "manifest.json")["files"]
        for name, digest in files.items():
            if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"file differs from the published exhibit: {name}")
        print(f"{len(files)} research files match their SHA-256 fingerprints")
    orbit(HERE / "reference")
    orbit(HERE / "radial/reference")
    coast()
    if refresh:
        unstaged = subprocess.run(["git", "diff", "--quiet", "--", ".", ":(exclude)manifest.json"], cwd=HERE)
        if unstaged.returncode:
            raise ValueError("stage the intended exhibit changes before refreshing their fingerprints")
        paths = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=HERE).decode().split("\0")
        files = {
            k: hashlib.sha256((HERE / k).read_bytes()).hexdigest()
            for k in paths
            if k and k != "manifest.json"
        }
        (HERE / "manifest.json").write_text(
            json.dumps({"algorithm": "sha256", "files": files}, indent=2) + "\n"
        )
        print(f"Recorded {len(files)} research files")


if __name__ == "__main__":
    main()
