"""Rebuild the registered three-day archives from the original bytes listed in their manifests."""

import argparse
import gzip
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from lsq_iod.tracking.sentinel_data import prepare

HERE = Path(__file__).resolve().parent


def restore_inputs(folder, manifest, fetch):
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest.items():
        target = folder / name
        if target.exists():
            continue  # prepare verifies the size and digest of every cached file.
        frozen = HERE / "reference" / (name + ".gz")
        if frozen.is_file():
            raw = gzip.decompress(frozen.read_bytes())
        elif fetch:
            with urlopen(expected["url"], timeout=60) as response:
                raw = response.read(expected["bytes"] + 1)
        else:
            raise FileNotFoundError(f"{target} is missing; supply the original file or pass --fetch")
        if len(raw) != expected["bytes"] or hashlib.sha256(raw).hexdigest() != expected["sha256"]:
            raise ValueError(f"{name} differs from the pinned source; no replacement was written")
        target.write_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root", type=Path, required=True, help="input cache, arranged by spacecraft/date"
    )
    parser.add_argument("--output", type=Path, required=True, help="directory for verified rebuilt fixtures")
    parser.add_argument("--satellite", choices=("s3a", "s3b"))
    parser.add_argument("--year", type=int, choices=(2019, 2020), help="initial transfer or radial follow-up")
    parser.add_argument("--start", type=date.fromisoformat, help="first UTC date of one registered block")
    parser.add_argument(
        "--fetch", action="store_true", help="download only missing daily orbits and laser files"
    )
    args = parser.parse_args()
    matches = 0
    for path in sorted(HERE.glob(f"{args.satellite or 's3?'}/{args.start or '*'}.sources.json")):
        sat, first = path.parent.name, date.fromisoformat(path.name.split(".")[0])
        if args.year is not None and first.year != args.year:
            continue
        source = args.raw_root / sat / first.isoformat()
        restore_inputs(source, json.loads(path.read_text()), args.fetch)
        expected = json.loads(path.with_name(f"{first}.metadata.json").read_text())["sha256"]
        dest = args.output / sat / f"{first}.npz"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as scratch:
            rebuilt = Path(scratch) / dest.name
            result = prepare(
                source, rebuilt, start=first, manifest=path, product="operational", satellite=sat
            )
            if result["sha256"] != expected:
                raise ValueError(f"{sat} {first}: rebuilt fixture differs from the registered digest")
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
                raise ValueError(f"refusing to replace an unrelated file at {dest}")
            rebuilt.replace(dest)
        matches += 1
        print(f"{sat} {first} {expected}", flush=True)
    if not matches:
        parser.error("no registered blocks match this spacecraft/date")


if __name__ == "__main__":
    main()
