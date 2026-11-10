"""Evaluate the saved forecasts against original, unthinned GPS fixes in the celestial frame."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

HERE = Path(__file__).resolve().parent


def check(raw_root, reference):
    records = json.loads((reference / "records.json").read_text())["origins"]
    results = json.loads((reference / "results.json").read_text())
    by_block = defaultdict(list)
    for r in records:
        by_block[f"{r['sat']}/{r['block']}"].append(r)
    losses = defaultdict(list)
    largest = 0.0
    for key, rows in sorted(by_block.items()):
        inputs = json.loads((HERE / (key + ".sources.json")).read_text())
        chunks = []
        for name in sorted(k for k in inputs if k.startswith("kin-")):
            path = raw_root / key / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != inputs[name]["sha256"]:
                raise ValueError(f"raw GNSS source differs: {path}")
            with gzip.open(path, "rt") as f:
                chunks.append(np.loadtxt(f, skiprows=6, usecols=(0, 1, 2, 3)))
        original = np.concatenate(chunks)
        mjd = (date.fromisoformat(key.split("/")[1]) - date(1858, 11, 17)).days
        t = (original[:, 0] - mjd) * 86400 - 18.0  # GPS minus UTC on these 2019/2020 dates
        for r in rows:
            stamp = r["origin_s"] + r["period_s"]
            i = max(0, min(len(t) - 8, int(np.searchsorted(t, stamp)) - 4))
            ix = slice(i, i + 8)
            if not t[i] <= stamp <= t[i + 7]:
                raise ValueError("no local bracket in the original GPS observations")
            truth = make_interp_spline(t[ix] - stamp, original[ix, 1:], k=5)(0.0)
            largest = max(largest, float(np.linalg.norm(truth - r["reference_m"])))
            state = np.asarray(r["physics_terminal"])
            rr = state[:3] / np.linalg.norm(state[:3])
            nn = np.cross(rr, state[3:])
            nn /= np.linalg.norm(nn)
            error = np.stack([rr, np.cross(nn, rr), nn]) @ (state[:3] - truth)
            for m, correction in r["corrections_rtn_m"].items():
                losses[r["sat"], m].append(error + correction)
    groups = {}
    for (s, m), values in losses.items():
        a = np.asarray(values)
        norm = np.linalg.norm(a, axis=1)
        model = {
            "n": len(a),
            "rmse_m": float(np.sqrt(np.mean(norm**2))),
            "radial_rmse_m": float(np.sqrt(np.mean(a[:, 0] ** 2))),
            "sphere_hits": int((norm <= results["radius_m"][m]).sum()),
        }
        if "radial_radius_m" in results:
            model["radial_hits"] = int((np.abs(a[:, 0]) <= results["radial_radius_m"][m]).sum())
        groups.setdefault(s, {})[m] = model
    return {
        "source": "native GPS epochs, local eight-sample quintic interpolation, original eligible origins",
        "largest_target_difference_from_30s_m": largest,
        "spacecraft": groups,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="source cache prepared by rebuild.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    both = {
        str(y): check(args.raw_root, root)
        for y, root in ((2019, HERE.parent / "reference"), (2020, HERE.parent / "radial/reference"))
    }
    args.output.write_text(json.dumps(both, indent=2, allow_nan=False) + "\n")
