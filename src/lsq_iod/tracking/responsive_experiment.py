"""Test a single radar request made after a change in the blind burn odds."""

import copy
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .blind_bank import BlindTracker
from .blind_experiment import write_json
from .blind_metrics import calibrate
from .blind_sim import DRIFT_RATES
from .cadence_experiment import HISTORICAL, _free_digest, _observe, _select, score_exposure
from .cadence_metrics import pair, summarize
from .responsive import request_slot, simulate_responsive

RATIOS = {"odds-6": 6.0, "odds-3": 3.0, "odds-1.5": 1.5}
CAL, VAL, TESTS = 820451, 820421, (820473, 820487)


def clock_slot(orbit, distribution):
    """Independent of readings and cause. Paired worlds use exactly the same clock appointment."""
    slots = np.array(sorted(int(x) for x in distribution))
    frequencies = np.array([distribution[str(i)] for i in slots])
    rng = np.random.default_rng(np.random.SeedSequence([671043, int(orbit)]))
    return int(rng.choice(slots, p=frequencies / frequencies.sum()))


def evaluate(episodes, output, seed, *, clock=None, clock_only=False):
    result = defaultdict(list)
    suffix = "-clock" if clock_only else ""
    with gzip.GzipFile(
        filename=str(output / f"radar-{seed}{suffix}.jsonl.gz"), mode="wb", mtime=0, compresslevel=3
    ) as gz:
        for ep in episodes:
            base = ep.base
            tracker = BlindTracker(base.nominal_state, rates=(DRIFT_RATES[1],))
            free, banks = [], []
            for sight in base.history:
                free.append(_observe(tracker, sight))
                banks.append(copy.deepcopy(tracker))
            times, burn, _ = zip(*free, strict=True)
            slots = (
                {}
                if clock_only
                else {
                    "ordinary": -3,
                    "late-range": -1,
                    "fixed-90": -2,
                    **{k: request_slot(times, burn, r) for k, r in RATIOS.items()},
                }
            )
            if clock is not None:
                slots["clock-matched"] = clock_slot(base.orbit_id, clock)
            digest = _free_digest(base.history)
            exposures = {}
            payload = {}
            for policy, slot in slots.items():
                if slot == -3:
                    paid = base.outcomes[base.choice]
                elif slot == -1:
                    paid = base.outcomes[2]
                elif slot == -2:
                    paid = ep.at_90
                else:
                    paid = ep.slots[slot]
                key = (paid.look.time_s, paid.look.station)
                if key not in exposures:
                    end = int(np.searchsorted(times, paid.look.time_s))
                    exposures[key] = score_exposure(
                        base, banks[end - 1], free[:end], base.history[end:], paid, digest
                    )
                record = {**exposures[key], "request_slot": int(slot)}
                result[policy].append(record)
                payload[policy] = record
            gz.write(
                (
                    json.dumps(
                        {"free_times": times, "free_burn_p": burn, "policies": payload},
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                ).encode()
            )
    return result


def fit_and_lock(output: Path):
    print("Calibrating and selecting the responsive radar rule on separate development orbits.", flush=True)
    calibration_eps = simulate_responsive("val", 256, CAL)
    rows = evaluate(calibration_eps, output, CAL)
    cals = {k: calibrate(v) for k, v in rows.items()}
    del rows
    val_eps = simulate_responsive("val", 128, VAL)
    rows = evaluate(val_eps, output, VAL)
    scores = {k: summarize(v, cals[k]) for k, v in rows.items()}
    winner, qualified = _select(scores, list(RATIOS))
    clock = dict(sorted(Counter(str(r["request_slot"]) for r in rows[winner]).items()))
    matched = evaluate(calibration_eps, output, CAL, clock=clock, clock_only=True)["clock-matched"]
    cals["clock-matched"] = calibrate(matched)
    lock = {
        "selected": winner,
        "ratio": RATIOS[winner],
        "qualified": qualified,
        "calibration": cals,
        "validation": scores,
        "validation_slot_counts": clock,
        "calibration_seed": CAL,
        "validation_seed": VAL,
    }
    write_json(output / "radar-lock.json", lock)
    print(f"Locked radar rule: {winner}, eligible on validation: {qualified}", flush=True)
    return lock


def score_locked(output, settings):
    path = Path(settings) / "radar-lock.json"
    lock = json.loads(path.read_text())
    winner = lock["selected"]
    cals = lock["calibration"]
    result = {"selected": winner, "lock_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tests": {}}
    for seed in TESTS:
        print(f"Responsive radar: 512 new orbit groups, seed {seed}", flush=True)
        rows = evaluate(
            simulate_responsive("test", 512, seed), output, seed, clock=lock["validation_slot_counts"]
        )
        scores = {k: summarize(v, cals[k]) for k, v in rows.items()}

        def contrast(a, b, common=False):
            return pair(
                rows[a], rows[b], HISTORICAL if common else cals[a], HISTORICAL if common else cals[b]
            )

        controls = {k: contrast(k, winner) for k in ("ordinary", "fixed-90", "late-range", "clock-matched")}
        schedules = {}
        for k in (*RATIOS, "clock-matched"):
            schedules[k] = {
                "requested": sum(r["request_slot"] >= 0 for r in rows[k]),
                "by_mode": [
                    sum(r["request_slot"] >= 0 and r["mode"] == m for r in rows[k]) for m in range(4)
                ],
                "median_paid_s": float(np.median([r["paid_s"] for r in rows[k]])),
                "slots": dict(Counter(str(r["request_slot"]) for r in rows[k])),
            }
        result["tests"][str(seed)] = {
            "scores": scores,
            "vs_ordinary": {k: contrast("ordinary", k) for k in rows if k != "ordinary"},
            "selected_vs_controls": controls,
            "selected_common_threshold": {k: contrast(k, winner, True) for k in controls},
            "request_counts": schedules,
        }
        print(
            f"{winner} saved {controls['ordinary']['saving_s']:.2f} s vs ordinary; "
            f"{controls['fixed-90']['saving_s']:.2f} s vs fixed radar.",
            flush=True,
        )
    confirmed = lock["qualified"] and all(
        x["selected_vs_controls"]["ordinary"]["passed"]
        and x["selected_vs_controls"]["fixed-90"]["beats_simple"]
        for x in result["tests"].values()
    )
    result.update(promoted=confirmed, default_policy=winner if confirmed else "ordinary")
    write_json(output / "radar-results.json", result)
    return result


def run(output: Path, *, settings=None):
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if settings is None:
        fit_and_lock(output)
    result = score_locked(output, output if settings is None else settings)
    print(f"Responsive radar decision: {result['default_policy']}. Results: {output.resolve()}")
    return result
