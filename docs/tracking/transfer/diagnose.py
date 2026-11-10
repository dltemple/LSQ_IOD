"""Describe a sealed predictor's input dependence and sensitivity to individual dates or stations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lsq_iod.tracking.transfer_models import predict
from lsq_iod.tracking.transfer_orbit import extract_block


def _span(values):
    return dict(
        zip(("minimum", "median", "maximum"), np.percentile(values, [0, 50, 100]).tolist(), strict=True)
    )


def input_swaps(prefix_path, reference):
    with np.load(prefix_path, allow_pickle=False) as d:
        keep = np.isfinite(d["y"]).all(1)
        x, y = d["x"][keep], d["y"][keep]

    def score(candidate):
        return {
            m: float(np.sqrt(np.mean(np.sum((v - y) ** 2, axis=1))))
            for m, v in predict(candidate, reference).items()
        }

    base = score(x)
    out = {}
    for group, cols in (
        ("innovation_and_count", slice(0, 10)),
        ("orbital_geometry", slice(10, None)),
        ("all", slice(None)),
    ):
        errors = {m: [] for m in base}
        for shift in range(1, len(x)):
            perm = x.copy()
            perm[:, :, cols] = np.roll(x[:, :, cols], shift, axis=0)
            for m, v in score(perm).items():
                errors[m].append(v)
        out[group] = {m: _span(v) for m, v in errors.items()}
    return {"origins": len(x), "shifts": len(x) - 1, "unchanged_rmse_m": base, "swapped_rmse_m": out}


def omit_groups(rows, labels, model):
    def loss(row, m):
        if "errors_m" in row:
            return row["errors_m"][m] ** 2
        return sum(v * v for v in row["errors_rtn_m"][m])

    raw = np.asarray([[loss(r, "physics"), loss(r, model)] for r in rows])
    labels = np.array(labels)
    result = {}
    for key in np.unique(labels):
        a = raw[labels == key]
        b = raw[labels != key]
        group_rms = np.sqrt(a.mean(0))
        others = np.sqrt(b.mean(0)) if len(b) else None
        result[str(key)] = {
            "n": len(a),
            "physics_rms_m": float(group_rms[0]),
            "selected_rms_m": float(group_rms[1]),
            "gain_pct_omitting_group": float(100 * (1 - others[1] / others[0]))
            if others is not None
            else None,
        }
    return result


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here / "data")
    parser.add_argument("--reference", type=Path, default=here / "reference")
    parser.add_argument("--july-prefixes", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("choose a new output file")
    with TemporaryDirectory() as tmp:
        july = args.july_prefixes or Path(tmp) / "july.npz"
        if not args.july_prefixes:
            extract_block((args.data / "s3a/2019-07-01.npz", july))
        swaps = input_swaps(july, args.reference)
    records = json.loads((args.reference / "records.json").read_text())
    selected = json.loads((args.reference / "lock.json").read_text())["selected"]
    out = {"selected": selected, "july": swaps, "test": {}}
    for sat in ("s3a", "s3b"):
        pos = [r for r in records["origins"] if r["sat"] == sat]
        laser = [r for r in records["laser"] if r["sat"] == sat]
        out["test"][sat] = {
            "position_by_target_day": omit_groups(pos, [r["target_utc"][:10] for r in pos], selected),
            "range_by_station": omit_groups(laser, [r["station"] for r in laser], selected),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
