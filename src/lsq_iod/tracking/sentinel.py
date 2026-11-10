"""Historical one-revolution position forecasts and independent Sentinel-3A laser residuals."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ..frames import j2000_eci
from .blind_experiment import write_json
from .sentinel_physics import (
    MODELS,
    START_MJD,
    EarthForces,
    fit_prefix,
    initial_state,
    osculating_period,
    propagate,
)

DAY = 86400.0
SHORT_HORIZONS = {"10min": 600.0, "30min": 1800.0, "60min": 3600.0}


def _utc(seconds, start_mjd=START_MJD):
    return (
        datetime(1858, 11, 17, tzinfo=timezone.utc) + timedelta(days=float(start_mjd), seconds=float(seconds))
    ).isoformat(timespec="seconds")


class Archive:
    def __init__(self, data_dir):
        path = Path(data_dir)
        if path.is_dir():
            matches = sorted(path.glob("sentinel3a-*.npz"))
            if len(matches) != 1:
                raise ValueError(
                    "provide one normalized Sentinel-3A arc or a directory containing exactly one"
                )
            path = matches[0]
        with np.load(path, allow_pickle=False) as f:
            self.data = dict(f)
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        mjd = self.data["orbit_utc_mjd"]
        self.start_mjd = float(np.floor(mjd[0]))
        self.env = EarthForces(self.data["eop"], start_mjd=self.start_mjd)
        seconds = (mjd - self.start_mjd) * DAY
        self.times = np.rint(seconds)
        if np.max(np.abs(seconds - self.times)) > 0.002 or np.any(np.diff(self.times) <= 0):
            raise ValueError("expected the published chronological whole-second navigation grid")
        rotations = j2000_eci(mjd, self.env.eop)
        self.positions = np.einsum("nji,nj->ni", rotations, self.data["orbit_ecef_m"])
        self.laser_times = (self.data["slr_utc_mjd"] - self.start_mjd) * DAY

    def prefix(self, origin):
        use = (self.times >= origin - 3600) & (self.times <= origin)
        t = self.times[use]
        if len(t) < 90 or t[0] > origin - 3510 or t[-1] < origin - 90 or np.max(np.diff(t)) > 300:
            return None
        return t, self.positions[use]

    def reference(self, times):
        """Evaluation only: local eight-fix interpolation of the kinematic reference in GCRS."""
        rows = []
        for t in np.atleast_1d(times):
            i = int(np.searchsorted(self.times, t))
            if (
                t < self.times[0]
                or t > self.times[-1]
                or (0 < i < len(self.times) and self.times[i] - self.times[i - 1] > 90)
            ):
                raise ValueError("no bracketed kinematic reference at this time")
            left = max(0, min(i - 4, len(self.times) - 8))
            window = slice(left, left + 8)
            if np.max(np.diff(self.times[window])) > 90:
                raise ValueError("reference interpolation would cross a gap")
            x = (self.times[window] - t) / 120.0
            coef = np.polynomial.polynomial.polyfit(x, self.positions[window], 7)
            rows.append(np.r_[coef[0], coef[1] / 120.0])
        return np.asarray(rows)


def _rtn(reference):
    r, v = reference[:3], reference[3:]
    radial = r / np.linalg.norm(r)
    normal = np.cross(r, v)
    normal /= np.linalg.norm(normal)
    return np.stack((radial, np.cross(normal, radial), normal))


def _origin(archive, hour, phase):
    origin = float(3600 * hour)
    prefix = archive.prefix(origin)
    if prefix is None:
        return {"origin_s": origin, "excluded": "insufficient prior navigation coverage"}, []
    times, positions = prefix
    period = osculating_period(initial_state(times, positions, origin))
    if (phase == "calibration" and origin + period >= DAY) or origin + period >= 3 * DAY:
        return {"origin_s": origin, "excluded": "one-revolution target outside phase"}, []
    horizons = {**SHORT_HORIZONS, "revolution": period}
    targets = {}
    for key, lead in horizons.items():
        try:
            targets[key] = archive.reference([origin + lead])[0]
        except ValueError:
            continue
    row = {
        "origin_s": origin,
        "origin_utc": _utc(origin, archive.start_mjd),
        "target_utc": _utc(origin + period, archive.start_mjd),
        "period_s": period,
        "prefix_n": len(times),
        "first_fix_s": float(times[0]),
        "last_fix_s": float(times[-1]),
        "models": {},
    }
    forecasts = {}
    for model in MODELS:
        state, parameter = fit_prefix(times, positions, origin, archive.env, model)
        forecast = propagate(state, origin, 7201.0, archive.env, model, parameter)
        errors = {}
        for key, target in targets.items():
            delta = forecast(origin + horizons[key])[:3] - target[:3]
            errors[key] = {"error_m": float(np.linalg.norm(delta)), "rtn_m": (_rtn(target) @ delta).tolist()}
        row["models"][model] = {
            "cutoff_state": state.tolist(),
            "empirical_um_s2": parameter,
            "errors": errors,
        }
        forecasts[model] = forecast
    return row, _range_rows(archive, row, forecasts) if phase != "calibration" else []


def _range_rows(archive, row, forecasts=None):
    from .sentinel_laser import predict_ranges

    origin = row["origin_s"]
    idx = np.flatnonzero((archive.laser_times >= origin + 3600) & (archive.laser_times < origin + 7200))
    if not len(idx):
        return []
    laser: list[dict] = [
        {
            "index": int(i),
            "station": str(archive.data["slr_station"][i]),
            "session": int(archive.data["slr_session"][i]),
            "tx_s": float(archive.laser_times[i]),
            "lead_s": float(archive.laser_times[i] - origin),
            "observed_m": float(archive.data["slr_range_m"][i]),
            "errors_m": {},
        }
        for i in idx
    ]
    for model, values in row["models"].items():
        forecast = (
            forecasts[model]
            if forecasts is not None
            else propagate(
                np.array(values["cutoff_state"]),
                origin,
                7201.0,
                archive.env,
                model,
                values["empirical_um_s2"],
            )
        )
        measured = predict_ranges(forecast, archive.data, idx, start_mjd=archive.start_mjd)
        for i, record in enumerate(laser):
            record["errors_m"][model] = float(measured["predicted_m"][i] - record["observed_m"])
    return laser


_archive = None


def _init_worker(data_dir):
    global _archive
    _archive = Archive(data_dir)


def _worker(task):
    return _origin(_archive, *task)


def _collect(data_dir, phase, workers):
    hours = {"calibration": range(1, 24), "test": range(24, 72), "replication": range(1, 72)}[phase]
    tasks = [(h, phase) for h in hours]
    if workers == 1:
        arc = Archive(data_dir)
        outputs = [_origin(arc, *t) for t in tasks]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(str(data_dir),)
        ) as pool:
            outputs = list(pool.map(_worker, tasks))
    return [r for r, _ in outputs], [s for _, rows in outputs for s in rows]


def _distribution(x):
    v = np.asarray(x, dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": len(v),
        "rms_m": float(np.sqrt(np.mean(v**2))),
        "median_abs_m": float(np.median(np.abs(v))),
        "bias_m": float(v.mean()),
        "p95_abs_m": float(np.quantile(np.abs(v), 0.95)),
    }


def _position_summary(rows, model, radius=None, *, target_day=None):
    result = {}
    for horizon in ("10min", "30min", "60min", "revolution"):
        col = [
            r["models"][model]["errors"][horizon]
            for r in rows
            if "models" in r
            and horizon in r["models"][model]["errors"]
            and (
                target_day is None
                or int((r["origin_s"] + SHORT_HORIZONS.get(horizon, r["period_s"])) // DAY) == target_day
            )
        ]
        if not col:
            result[horizon] = {"n": 0}
            continue
        errors = np.array([v["error_m"] for v in col])
        rtn = np.array([v["rtn_m"] for v in col])
        stats = {
            "n": len(col),
            "rmse_m": float(np.sqrt(np.mean(errors**2))),
            "median_m": float(np.median(errors)),
            "rtn_rmse_m": np.sqrt(np.mean(rtn**2, axis=0)).tolist(),
        }
        if horizon == "revolution" and radius is not None:
            stats.update(
                radius90_m=radius,
                hits90=int((errors <= radius).sum()),
                coverage90=float((errors <= radius).mean()),
            )
        result[horizon] = stats
    return result


def fit_and_lock(output: Path, data_dir: Path, *, workers=1):
    arc = Archive(data_dir)
    if arc.start_mjd != START_MJD:
        raise ValueError("only February 1 may select the model and calibrate its uncertainty")
    rows, _ = _collect(data_dir, "calibration", workers)
    scores = {m: _position_summary(rows, m) for m in MODELS}
    winner = min(MODELS, key=lambda m: scores[m]["revolution"]["rmse_m"])
    radii = {}
    for m in MODELS:
        x = sorted(
            r["models"][m]["errors"]["revolution"]["error_m"]
            for r in rows
            if "revolution" in r.get("models", {}).get(m, {}).get("errors", {})
        )
        radii[m] = x[min(len(x), int(np.ceil(0.90 * (len(x) + 1)))) - 1]
    lock = {
        "selected": winner,
        "scores": scores,
        "radii_m": radii,
        "data_sha256": arc.digest,
        "calibration_day": "2017-02-01",
        "forecast_origins_excluded": [r for r in rows if "excluded" in r],
    }
    write_json(output / "calibration-origins.json", rows)
    lock["origins_sha256"] = hashlib.sha256((output / "calibration-origins.json").read_bytes()).hexdigest()
    write_json(output / "sentinel-lock.json", lock)
    print("Frozen calibration:", winner, scores[winner]["revolution"], flush=True)
    return lock


def score_locked(output, data_dir, settings, *, workers=1, replication=False):
    from .sentinel_laser import predict_ranges

    path = Path(settings) / "sentinel-lock.json"
    lock_bytes = path.read_bytes()
    lock = json.loads(lock_bytes)
    lock_digest = hashlib.sha256(lock_bytes).hexdigest()
    arc = Archive(data_dir)
    if replication:
        registry = json.loads((path.parent / "replication-fixtures.json").read_text())
        registered = registry["arcs"].get(_utc(0, arc.start_mjd)[:10])
        if registered is None:
            raise ValueError("the registered follow-ups begin on May 1 or August 1, 2017")
        if registered["fixture_sha256"] != arc.digest:
            raise ValueError("navigation or laser fixture differs from the registered product")
        if lock_digest != registry["february_lock_sha256"]:
            raise ValueError("the external replication requires the February calibration lock")
        cal_ranges = []
    else:
        if arc.digest != lock["data_sha256"]:
            raise ValueError("kinematic or laser fixture differs from the calibration lock")
        cal_path = Path(settings) / "calibration-origins.json"
        if hashlib.sha256(cal_path.read_bytes()).hexdigest() != lock["origins_sha256"]:
            raise ValueError("stored first-day fits do not match the lock")
        cal_ranges = [
            v for r in json.loads(cal_path.read_text()) if "models" in r for v in _range_rows(arc, r)
        ]
        write_json(output / "calibration-ranges.json", cal_ranges)
    rows, laser = _collect(data_dir, "replication" if replication else "test", workers)
    reference_laser = []
    for i in range(len(arc.laser_times)):
        try:
            arc.reference([arc.laser_times[i]])
        except ValueError:
            continue
        geometry = predict_ranges(arc.reference, arc.data, np.array([i]), start_mjd=arc.start_mjd)
        reference_laser.append(
            {
                "index": i,
                "station": str(arc.data["slr_station"][i]),
                "reference_minus_observed_m": float(geometry["predicted_m"][0] - arc.data["slr_range_m"][i]),
                "tropo_m": float(geometry["tropo_m"][0]),
                "elevation_deg": float(geometry["elevation_deg"][0]),
            }
        )
    by_day: dict[str, dict] = {}
    first_day = 0 if replication else 1
    for j in range(first_day, 3):
        ranges = [r for r in laser if j * DAY <= r["tx_s"] < (j + 1) * DAY]
        by_day[_utc(j * DAY, arc.start_mjd)[:10]] = {
            "positions": {m: _position_summary(rows, m, lock["radii_m"][m], target_day=j) for m in MODELS},
            "laser": {m: _distribution([r["errors_m"][m] for r in ranges]) for m in MODELS},
            "slr_sessions": len({r["session"] for r in ranges}),
            "slr_stations": len({r["station"] for r in ranges}),
        }
    by_station = {}
    for site in sorted({r["station"] for r in laser}):
        selected = [r for r in laser if r["station"] == site]
        by_station[site] = {m: _distribution([r["errors_m"][m] for r in selected]) for m in MODELS}
    eligible = np.flatnonzero(arc.laser_times >= first_day * DAY)
    missing = sorted(set(map(int, eligible)) - {r["index"] for r in laser})
    result = {
        "selected": lock["selected"],
        "fixture_sha256": arc.digest,
        "evaluation": "external replication" if replication else "chronological split",
        "navigation_product": registered["product"] if replication else "TU Graz TVGOGO v3",
        "lock_sha256": lock_digest,
        "days": by_day,
        "positions": {m: _position_summary(rows, m, lock["radii_m"][m]) for m in MODELS},
        "laser": {m: _distribution([r["errors_m"][m] for r in laser]) for m in MODELS},
        "laser_by_station": by_station,
        "reference_only_geometry": _distribution([r["reference_minus_observed_m"] for r in reference_laser]),
        "orbit_fixes": len(arc.times),
        "archive_normal_points": len(arc.laser_times),
        "calibration_laser": {m: _distribution([r["errors_m"][m] for r in cal_ranges]) for m in MODELS},
        "calibration_date_normal_points": int((arc.laser_times < first_day * DAY).sum()),
        "test_date_normal_points": len(eligible),
        "excluded_test_range_indices": missing,
        "test_range_lead_s": [
            min((r["lead_s"] for r in laser), default=None),
            max((r["lead_s"] for r in laser), default=None),
        ],
        "excluded_forecasts": [r for r in rows if "excluded" in r],
    }
    write_json(output / "test-origins.json", rows)
    write_json(output / "test-ranges.json", laser)
    write_json(output / "reference-range-geometry.json", reference_laser)
    write_json(output / "sentinel-results.json", result)
    print(
        "Daily one-revolution position RMSE and laser range RMS (metres):",
        [
            (
                d,
                q["positions"][lock["selected"]]["revolution"].get("rmse_m"),
                q["laser"][lock["selected"]].get("rms_m"),
            )
            for d, q in by_day.items()
        ],
        flush=True,
    )
    return result


def run(output: Path, *, data_dir: Path, settings=None, workers=1, replication=False):
    if workers not in (1, 2, 3, 4):
        raise ValueError("choose one to four local workers")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if replication and settings is None:
        raise ValueError("use the frozen February settings for the external replication")
    if settings is None:
        fit_and_lock(output, data_dir, workers=workers)
    return score_locked(
        output, data_dir, output if settings is None else settings, workers=workers, replication=replication
    )
