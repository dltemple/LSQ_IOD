"""Six-hour hindcasts from a published harmonic tide and the preceding day's gauge residuals."""

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .blind_experiment import write_json

STATIONS = {"9414290": "San Francisco", "9413450": "Monterey"}
PENALTIES = (1.0, 0.1, 0.01, 0.001)
HISTORY, LEAD = 24, 6


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_year(data, station, year):
    phase = "development" if year == 2019 else "test"
    files = json.loads((data / f"{phase}.json").read_text())["files"]
    begin = np.datetime64(f"{year}-01-01", "h")
    hours = np.arange(begin, np.datetime64(f"{year + 1}-01-01", "h"), np.timedelta64(1, "h"))
    values = {p: np.full(len(hours), np.nan) for p in ("hourly_height", "predictions")}
    seen = {p: np.zeros(len(hours), dtype=bool) for p in values}
    entries = [r for r in files if r["station"] == station and r["year"] == year]
    if len(entries) != 4:
        raise ValueError(f"expected both NOAA products in both calendar halves: {station}/{year}")
    for r in entries:
        product = r["product"]
        raw = gzip.decompress((data / r["name"]).read_bytes())
        if len(raw) != r["uncompressed_bytes"] or hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError(f"NOAA data differ from the manifest: {r['name']}")
        reply = json.loads(raw)
        if product == "hourly_height" and reply["metadata"]["id"] != station:
            raise ValueError("water-level station differs from the manifest")
        rows = reply["data" if product == "hourly_height" else "predictions"]
        times = np.array([v["t"] for v in rows], dtype="datetime64[s]")
        seconds = (times - begin).astype("timedelta64[s]").astype(np.int64)
        ix = seconds // 3600
        if (
            np.any(seconds % 3600)
            or np.any((ix < 0) | (ix >= len(hours)))
            or np.any(np.diff(ix) <= 0)
            or np.any(seen[product][ix])
        ):
            raise ValueError("NOAA timestamps must be unique UTC hours within their declared year")
        seen[product][ix] = True
        values[product][ix] = [float(v["v"]) if v["v"] not in (None, "") else np.nan for v in rows]
    return hours, values["hourly_height"], values["predictions"]


@dataclass
class Cases:
    origin: np.ndarray
    target: np.ndarray
    history: np.ndarray
    tide: np.ndarray
    observed: np.ndarray
    counts: dict


def _cases(hours, observed, tide):
    """Use complete observed histories and targets. The five intervening observations are never needed."""
    if len(hours) < HISTORY + LEAD or np.any(np.diff(hours) != np.timedelta64(1, "h")):
        raise ValueError("expected a contiguous UTC hour grid spanning the history and forecast")
    origin = np.arange(HISTORY - 1, len(hours) - LEAD)
    target = origin + LEAD
    x = np.lib.stride_tricks.sliding_window_view(observed[:-LEAD] - tide[:-LEAD], HISTORY)
    past = np.isfinite(x).all(axis=1)
    truth = np.isfinite(observed[target]) & np.isfinite(tide[target])
    ok = past & truth
    counts = {
        "grid_hours": len(hours),
        "missing_observed_hours": int((~np.isfinite(observed)).sum()),
        "missing_tide_hours": int((~np.isfinite(tide)).sum()),
        "warmup_hours": HISTORY - 1,
        "target_outside_hours": LEAD,
        "interior_origins": len(origin),
        "missing_prefix": int((~past).sum()),
        "missing_target_after_complete_prefix": int((past & ~truth).sum()),
        "eligible": int(ok.sum()),
    }
    return Cases(hours[origin[ok]], hours[target[ok]], x[ok], tide[target[ok]], observed[target[ok]], counts)


def forecast(history, target_tide, lock):
    """Forecast water level in metres. Inputs are the 24 observed residuals and the six-hour harmonic tide."""
    x, tide = np.asarray(history, dtype=float), np.asarray(target_tide, dtype=float)
    if (
        x.shape != (tide.size, HISTORY)
        or tide.ndim != 1
        or not np.isfinite(x).all()
        or not np.isfinite(tide).all()
    ):
        raise ValueError("provide one tide per complete 24-hour residual history in metres")
    correction = (x - lock["center_m"]) / lock["scale_m"] @ lock["ridge_m"] + lock["intercept_m"]
    return {"tide": tide.copy(), "persistence": tide + x[:, -1], "ridge": tide + correction}


def _rmse_cm(errors_m):
    return float(100 * np.sqrt(np.mean(errors_m**2)))


def fit_and_lock(data: Path, output: Path):
    """Use 2019 San Francisco only: ten months to fit, one to select a penalty, one to calibrate."""
    data, output = Path(data), Path(output)
    lock_path = output / "coast-lock.json"
    if lock_path.exists():
        raise ValueError("choose an output without an existing coastal lock")
    t, obs, tide = _load_year(data, "9414290", 2019)
    months = t.astype("datetime64[M]").astype(int) % 12 + 1
    train, val, cal = (
        _cases(t[mask], obs[mask], tide[mask]) for mask in (months <= 10, months == 11, months == 12)
    )
    if not (len(train.origin) and len(val.origin) and len(cal.origin) >= 9):
        raise ValueError("insufficient 2019 support for the coastal train, validation or calibration split")
    x = train.history
    y = train.observed - train.tide
    center, scale = x.mean(0), np.maximum(x.std(0), 1e-8)
    x = (x - center) / scale
    mean = float(y.mean())
    gram, xy = x.T @ x, x.T @ (y - mean)
    coeffs, errors = {}, {}
    for p in PENALTIES:
        beta = np.linalg.solve(gram + len(y) * p * np.eye(HISTORY), xy)
        coeffs[p] = beta
        errors[p] = _rmse_cm(val.tide + (val.history - center) / scale @ beta + mean - val.observed)
    best = min(PENALTIES, key=lambda p: errors[p])
    lock = {
        "training_station": "9414290",
        "development_sha256": _sha(data / "development.json"),
        "history_hours": HISTORY,
        "lead_hours": LEAD,
        "penalty": best,
        "validation_ridge_rmse_cm": {str(k): v for k, v in errors.items()},
        "center_m": center.tolist(),
        "scale_m": scale.tolist(),
        "intercept_m": mean,
        "ridge_m": coeffs[best].tolist(),
        "split_counts": {"train": train.counts, "validation": val.counts, "calibration": cal.counts},
    }
    predictions = forecast(cal.history, cal.tide, lock)
    rank = int(np.ceil(0.90 * (len(cal.observed) + 1)))
    lock["calibration_rank"] = rank
    lock["radius90_m"] = {k: float(np.sort(abs(v - cal.observed))[rank - 1]) for k, v in predictions.items()}
    output.mkdir(parents=True, exist_ok=True)
    write_json(lock_path, lock)
    return lock


def _metrics(predicted, observed, radius):
    error = predicted - observed
    return {
        "n": len(error),
        "rmse_cm": _rmse_cm(error),
        "bias_cm": float(100 * error.mean()),
        "hits90": int((abs(error) <= radius).sum()),
        "coverage90": float(np.mean(abs(error) <= radius)),
        "interval_width_cm": 200 * radius,
    }


def _paired_months(method, control, month):
    groups = np.unique(month)
    sums = np.array([[np.sum(e[month == m] ** 2) for e in (method, control)] for m in groups])
    rng = np.random.default_rng(20201117)
    draw = sums[rng.integers(len(groups), size=(4000, len(groups)))].sum(axis=1)
    gain = 100 * (1 - np.sqrt(draw[:, 0] / draw[:, 1]))
    return {
        "gain_percent": float(100 * (1 - np.sqrt(sums[:, 0].sum() / sums[:, 1].sum()))),
        "month_cluster_95_percent": np.quantile(gain, [0.025, 0.975]).tolist(),
        "utc_target_months": len(groups),
    }


def score_locked(output: Path, data: Path, settings: Path):
    lock_path = settings / "coast-lock.json"
    lock = json.loads(lock_path.read_text())
    if lock["development_sha256"] != _sha(data / "development.json"):
        raise ValueError("2019 NOAA source manifest differs from the coastal lock")
    stations = {}
    for station, name in STATIONS.items():
        cases = _cases(*_load_year(data, station, 2020))
        pred = forecast(cases.history, cases.tide, lock)
        month = cases.target.astype("datetime64[M]")
        scores = {k: _metrics(v, cases.observed, lock["radius90_m"][k]) for k, v in pred.items()}
        by_month = {}
        for m in np.unique(month):
            mask = month == m
            by_month[str(m)] = {
                k: _metrics(v[mask], cases.observed[mask], lock["radius90_m"][k]) for k, v in pred.items()
            }
        comparisons = {
            k: _paired_months(pred["ridge"] - cases.observed, pred[k] - cases.observed, month)
            for k in ("tide", "persistence")
        }
        stations[station] = {
            "name": name,
            "support": cases.counts,
            "methods": scores,
            "ridge_vs": comparisons,
            "target_months": by_month,
        }
        np.savez_compressed(
            output / f"forecasts-{station}-2020.npz",
            origin_utc=cases.origin,
            target_utc=cases.target,
            observed_m=cases.observed,
            **{f"{k}_m": v for k, v in pred.items()},
        )
    result = {
        "lead_hours": LEAD,
        "settings_sha256": _sha(lock_path),
        "test_manifest_sha256": _sha(data / "test.json"),
        "stations": stations,
        "omit_same_utc_month": {},
        "passes_two_station_rule": all(
            s["ridge_vs"]["persistence"]["gain_percent"] >= 5 and s["methods"]["ridge"]["coverage90"] >= 0.85
            for s in stations.values()
        ),
    }
    for omitted in sorted(set.union(*[set(s["target_months"]) for s in stations.values()])):
        sums = np.array(
            [
                [
                    sum(
                        m[k]["n"] * m[k]["rmse_cm"] ** 2
                        for month, m in s["target_months"].items()
                        if month != omitted
                    )
                    for k in ("ridge", "persistence")
                ]
                for s in stations.values()
            ]
        )
        result["omit_same_utc_month"][omitted] = {
            "pooled_gain_percent": float(100 * (1 - np.sqrt(sums[:, 0].sum() / sums[:, 1].sum()))),
            "station_gain_percent": {
                site: float(100 * (1 - np.sqrt(ridge / persistence)))
                for site, (ridge, persistence) in zip(stations, sums, strict=True)
            },
        }
    write_json(output / "coast-results.json", result)
    return result


def run(output: Path, *, data: Path, settings: Path | None = None):
    """Replay both 2020 sites offline, optionally repeating the 2019 fit first."""
    output, data = Path(output), Path(data)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if settings is None:
        fit_and_lock(data, output)
        settings = output
    result = score_locked(output, data, Path(settings))
    for site in result["stations"].values():
        scores = site["methods"]
        print(
            f"{site['name']}: {site['support']['eligible']} forecasts; ridge {scores['ridge']['rmse_cm']:.2f} cm RMS"
        )
    return result
