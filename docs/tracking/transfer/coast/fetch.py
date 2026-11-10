"""Download the fixed historical NOAA CO-OPS queries; verify their original bytes when a manifest is supplied."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def fetch(folder: Path, phase: str, expected: Path | None):
    pairs = [("9414290", 2019)] if phase == "development" else [("9414290", 2020), ("9413450", 2020)]
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    prior = {r["name"]: r for r in json.loads(expected.read_text())["files"]} if expected else {}
    for station, year in pairs:
        for begin, end in (("0101", "0630"), ("0701", "1231")):
            for product in ("hourly_height", "predictions"):
                query = {
                    "station": station,
                    "begin_date": f"{year}{begin} 00:00",
                    "end_date": f"{year}{end} 23:00",
                    "product": product,
                    "datum": "MLLW",
                    "units": "metric",
                    "time_zone": "gmt",
                    "format": "json",
                    "application": "lsq_iod_research",
                }
                if product == "predictions":
                    query["interval"] = "h"
                url = API + "?" + urlencode(query)
                name = f"{station}-{year}{begin}-{year}{end}-{product}.json.gz"
                with urlopen(url, timeout=55) as response:
                    raw = response.read()
                answer = json.loads(raw)
                key = "data" if product == "hourly_height" else "predictions"
                if key not in answer or not answer[key]:
                    raise ValueError(f"{name}: {answer.get('error', 'missing product')}")
                record = {
                    "name": name,
                    "station": station,
                    "year": year,
                    "product": product,
                    "url": url,
                    "uncompressed_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                if expected and record != prior.get(name):
                    raise ValueError(f"{name}: original reply differs from the published manifest")
                (folder / name).write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
                records.append(record)
                print(f"{name}: {len(answer[key])} records", flush=True)
    if expected and len(prior) != len(records):
        raise ValueError("manifest and requested archive differ")
    (folder / f"{phase}.json").write_text(json.dumps({"files": records}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["development", "test"])
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--verify", type=Path, help="check each decompressed HTTP reply against this manifest"
    )
    args = parser.parse_args()
    fetch(args.folder, args.phase, args.verify)
