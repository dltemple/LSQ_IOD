"""Train and replay the one-of-four observation allocation study."""

import copy
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark import Prediction, score
from .blind_experiment import write_json
from .blind_metrics import calibrate
from .cadence import HISTORICAL_ALARM
from .cadence_experiment import _free_digest, _observe
from .cadence_metrics import pass_cost, summarize
from .fleet import CLASSICAL, POLICIES, _best, encode, simulate_fleet

TRAIN, CAL, VAL, TESTS, STRESS = 941101, 941123, 941137, (941153, 941167), 941191
SEEDS = (173, 317, 563)
_COMMON = {"threshold": HISTORICAL_ALARM, "radius_scale": 1.0}


def measure(scenes):
    """Compute both feasible per-track paths once; simulation truth is used only in scoring."""
    features, records = [], []
    for scene in scenes:
        tracks, tokens = [], []
        for index, (view, ep, radar) in enumerate(
            zip(scene.public_tracks(), scene.passes, scene.radar, strict=True)
        ):
            bank, prefix, feat, public_scores = encode(view)
            suffix = ep.history[len(prefix) :]
            alternatives = []
            digest = _free_digest(ep.history)
            for take in (False, True):
                trial = copy.deepcopy(bank)
                future = (radar, *suffix) if take else suffix
                events = prefix + [_observe(trial, s) for s in future]
                t, p, ll = zip(*events, strict=True)
                mean, cov = trial.forecast(ep.horizon_s)
                error = score(Prediction(mean, cov, None), ep.truth)
                alternatives.append(
                    {
                        "scene": scene.scene_id,
                        "orbit": ep.orbit_id,
                        "track": index,
                        "mode": ep.mode,
                        "onset_s": ep.onset_s,
                        "free_digest": digest,
                        "times": t,
                        "burn_p": p,
                        "loglik": ll,
                        "paid": take,
                        **{k: error[k] for k in ("error_m", "mahalanobis2", "radius90_m")},
                    }
                )
            tokens.append(feat)
            tracks.append(
                {
                    "nominal": ep.nominal_state.tolist(),
                    "static_scores": public_scores,
                    "range_sigma_m": float(radar.look.sigma[0]),
                    "paths": alternatives,
                }
            )
        records.append(
            {
                "scene": scene.scene_id,
                "epoch_mjd": scene.epoch_mjd,
                "sites": scene.sites,
                "round-robin": scene.turn,
                "tracks": tracks,
            }
        )
        features.append(tokens)
    return np.stack(features), records


def _draw(split, n, seed, *, rare=False):
    print(f"Fleet {split} seed {seed}: {n} independent four-satellite scenes", flush=True)
    return measure(simulate_fleet(split, n, seed, burn_fraction=0.05 if rare else 0.25))


def _write_records(output, seed, x, records, choices=None):
    np.savez_compressed(output / f"fleet-prefixes-{seed}.npz", tokens=x, scenes=[s["scene"] for s in records])
    with (
        (output / f"fleet-{seed}.jsonl.gz").open("wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0, compresslevel=3) as gz,
    ):
        for i, r in enumerate(records):
            payload = r if choices is None else {**r, "choices": {k: int(v[i]) for k, v in choices.items()}}
            gz.write((json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n").encode())


def _advantages(records):
    return np.array(
        [
            [
                pass_cost(t["paths"][0], HISTORICAL_ALARM) - pass_cost(t["paths"][1], HISTORICAL_ALARM)
                for t in s["tracks"]
            ]
            for s in records
        ],
        dtype=np.float32,
    )


def _fit_gru(x, targets, output):
    import torch

    from .learned import Gate

    data = torch.as_tensor(x.reshape(-1, *x.shape[-2:]), dtype=torch.float32)
    target = torch.as_tensor(targets.ravel() / 120, dtype=torch.float32)
    ensemble = []
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            model = Gate("gru", data.shape[-1], classes=1)
            model.center.copy_(data.mean((0, 1)))
            sd = data.std((0, 1), unbiased=False)
            model.scale.copy_(torch.where(sd > 1e-6, sd, torch.ones_like(sd)))
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            rng = torch.Generator().manual_seed(seed)
            for _ in range(24):
                for idx in torch.randperm(len(data), generator=rng).split(64):
                    opt.zero_grad(set_to_none=True)
                    pred = model(data[idx])[:, -1, 0]
                    torch.nn.functional.mse_loss(pred, target[idx]).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            model.eval()
        np.savez_compressed(
            output / f"fleet-gru-{seed}.npz",
            version=1,
            seed=seed,
            **{k: v.detach().numpy() for k, v in model.state_dict().items()},
        )
        ensemble.append(model)
    return tuple(ensemble)


def load_models(folder):
    import torch

    from .learned import Gate

    ensemble = []
    with torch.random.fork_rng(devices=[]):
        for seed in SEEDS:
            with np.load(folder / f"fleet-gru-{seed}.npz", allow_pickle=False) as w:
                if int(w["version"]) != 1 or int(w["seed"]) != seed:
                    raise ValueError("invalid fleet checkpoint")
                model = Gate("gru", len(w["center"]), classes=1)
                model.load_state_dict({k: torch.from_numpy(w[k]) for k in model.state_dict()})
            ensemble.append(model.eval())
    return tuple(ensemble)


def predict(models, x):
    import torch

    with torch.inference_mode():
        t = torch.as_tensor(x, dtype=torch.float32)
        return 120 * torch.stack([m(t)[:, -1, 0] for m in models]).mean(0).numpy()


def _policies(x, records, models, *, oracle=False):
    y = predict(models, x.reshape(-1, *x.shape[-2:])).reshape(-1, 4)
    decisions: dict[str, list[int]] = {p: [] for p in POLICIES}
    if oracle:
        decisions["hindsight"] = []
    for i, scene in enumerate(records):
        tracks = scene["tracks"]
        keys = [t["nominal"] for t in tracks]
        scores = np.asarray([t["static_scores"] for t in tracks])
        decisions["round-robin"].append(scene["round-robin"])
        for j, name in enumerate(CLASSICAL[1:]):
            decisions[name].append(_best(scores[:, j], keys))
        decisions["gru"].append(_best(y[i], keys))
        if oracle:
            costs = [
                pass_cost(t["paths"][0], HISTORICAL_ALARM) - pass_cost(t["paths"][1], HISTORICAL_ALARM)
                for t in tracks
            ]
            decisions["hindsight"].append(_best(costs, keys))
    rows = {
        p: [
            t["paths"][int(j == c)]
            for scene, c in zip(records, idx, strict=True)
            for j, t in enumerate(scene["tracks"])
        ]
        for p, idx in decisions.items()
    }
    return decisions, rows


def pair_scenes(a, b, ca, cb):
    """Bootstrap paired *scene* sums and recompute burn count denominator in each draw."""

    def groups(rows):
        groups: dict[int, dict[int, dict]] = {}
        for r in rows:
            tracks = groups.setdefault(r["scene"], {})
            if r["track"] in tracks:
                raise ValueError("duplicate track in scene")
            tracks[r["track"]] = r
        if any(set(t) != set(range(4)) or sum(r["paid"] for r in t.values()) != 1 for t in groups.values()):
            raise ValueError("each scene needs four distinct tracks with exactly one purchase")
        return groups

    aa, bb = groups(a), groups(b)
    if aa.keys() != bb.keys() or not aa:
        raise ValueError("paired scene identifiers differ")
    summed = []
    gained = lost = 0
    for key in sorted(aa):
        d = 0.0
        n = 0
        for j in range(4):
            left, right = aa[key][j], bb[key][j]
            if any(left[k] != right[k] for k in ("orbit", "mode", "onset_s", "free_digest")):
                raise ValueError("paired track truth or routine readings differ")
            baseline = pass_cost(left, ca["threshold"])
            candidate = pass_cost(right, cb["threshold"])
            if left["mode"] == 2:
                d += baseline - candidate
                n += 1
            else:
                gained += candidate > baseline
                lost += candidate < baseline
        summed.append((d, n))
    sums = np.asarray(summed)
    if not sums[:, 1].sum():
        raise ValueError("no burns in evaluation")
    saving = float(sums[:, 0].sum() / sums[:, 1].sum())
    sampled = np.random.default_rng(941177).integers(len(sums), size=(2000, len(sums)))
    d, n = sums[sampled].sum(axis=1).T
    ci = np.percentile(d[n > 0] / n[n > 0], [2.5, 97.5]).tolist()

    def rmse(rows):
        return np.sqrt(np.mean([r["error_m"] ** 2 for r in rows]))

    ratio = float(rmse(b) / rmse(a))
    criteria = {
        "seconds": saving >= 3,
        "positive_interval": ci[0] > 0,
        "false_alarms": gained <= lost,
        "forecast_within_5pct": ratio <= 1.05,
    }
    return {
        "saving_s": saving,
        "paired95_s": ci,
        "false_gained": gained,
        "false_lost": lost,
        "rmse_ratio": ratio,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }


def _scores(rows, cal):
    z = summarize(rows, cal)
    z["allocations_by_mode"] = [sum(r["paid"] and r["mode"] == i for r in rows) for i in range(4)]
    z["scenes"] = len({r["scene"] for r in rows})
    return z


def fit_and_lock(output):
    import torch

    torch.set_num_threads(1)
    x, train = _draw("train", 512, TRAIN)
    _write_records(output, TRAIN, x, train)
    models = _fit_gru(x, _advantages(train), output)
    del train
    x, records = _draw("val", 256, CAL)
    decisions, rows = _policies(x, records, models)
    cals = {k: calibrate(r) for k, r in rows.items()}
    _write_records(output, CAL, x, records, decisions)
    del rows
    x, records = _draw("val", 128, VAL)
    decisions, rows = _policies(x, records, models, oracle=True)
    scores = {p: _scores(rows[p], cals[p]) for p in POLICIES}
    ref = scores["round-robin"]
    eligible = [
        p
        for p in CLASSICAL
        if scores[p]["false_alarms"] <= ref["false_alarms"] and scores[p]["rmse_m"] <= 1.05 * ref["rmse_m"]
    ]
    selected = min(eligible, key=lambda n: scores[n]["capped_mean_s"])
    _write_records(output, VAL, x, records, decisions)
    # Preselected first validation scene for the interactive demonstration.
    example = {
        **records[0],
        "features": x[0].astype(float).tolist(),
        "choices": {k: v[0] for k, v in decisions.items()},
        "gru_scores_s": predict(models, x[0]).tolist(),
        "alarm_thresholds": {k: v["threshold"] for k, v in cals.items()},
    }
    write_json(output / "example.json", example)
    lock = {
        "selected_classical": selected,
        "calibration": cals,
        "validation": scores,
        "validation_oracle_common_threshold": pair_scenes(
            rows["round-robin"], rows["hindsight"], _COMMON, _COMMON
        ),
        "validation_oracle_mean_cost_saved_per_scene_s": float(
            np.mean(
                np.max(_advantages(records), axis=1)
                - _advantages(records)[np.arange(len(records)), decisions["round-robin"]]
            )
        ),
        "seeds": {"train": TRAIN, "calibration": CAL, "validation": VAL, "ensemble": list(SEEDS)},
        "features": x.shape[-1],
        "model_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob("fleet-gru-*.npz")
        },
    }
    write_json(output / "lock.json", lock)
    print(f"Locked classical comparator: {selected}", flush=True)
    return lock


def score_locked(output, models_dir):
    import torch

    torch.set_num_threads(1)
    lock_path = models_dir / "lock.json"
    lock = json.loads(lock_path.read_text())
    cals = lock["calibration"]
    selected = lock["selected_classical"]
    for fn, sha in lock["model_sha256"].items():
        if hashlib.sha256((models_dir / fn).read_bytes()).hexdigest() != sha:
            raise ValueError(f"fleet checkpoint differs from frozen selection: {fn}")
    models = load_models(models_dir)
    out = {
        "selected_classical": selected,
        "lock_sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        "tests": {},
    }
    for seed in (*TESTS, STRESS):
        rare = seed == STRESS
        x, records = _draw("val" if rare else "test", 256 if rare else 512, seed, rare=rare)
        decisions, rows = _policies(x, records, models)
        _write_records(output, seed, x, records, decisions)

        def compare(p, q, common=False):
            return pair_scenes(
                rows[p], rows[q], _COMMON if common else cals[p], _COMMON if common else cals[q]
            )

        counts = [sum(t["paths"][0]["mode"] == 2 for t in r["tracks"]) for r in records]
        scores = {k: _scores(v, cals[k]) for k, v in rows.items()}
        study = {
            "scores": scores,
            "burns_per_scene": np.bincount(counts, minlength=5).tolist(),
            "vs_rotation": {p: compare("round-robin", p) for p in POLICIES if p != "round-robin"},
            "common_vs_rotation": {
                p: compare("round-robin", p, True) for p in POLICIES if p != "round-robin"
            },
            "gru_vs_classical": compare(selected, "gru"),
            "common_gru_vs_classical": compare(selected, "gru", True),
        }
        if rare:
            out["rare_burn_stress"] = study
        else:
            out["tests"][str(seed)] = study
        print(
            f"Fleet {seed}: GRU saved {study['gru_vs_classical']['saving_s']:.2f} s versus {selected}",
            flush=True,
        )
    tests = out["tests"].values()
    if all(z["gru_vs_classical"]["passed"] and z["vs_rotation"]["gru"]["passed"] for z in tests):
        default = "gru"
    elif selected != "round-robin" and all(z["vs_rotation"][selected]["passed"] for z in tests):
        default = selected
    else:
        default = "round-robin"
    out["default_policy"] = default
    write_json(output / "results.json", out)
    return out


def run(output: Path, *, models=None):
    from .fleet_demo import write_demo

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"choose an empty output directory: {output}")
    if models is None:
        fit_and_lock(output)
    reference = output if models is None else Path(models)
    result = score_locked(output, reference)
    write_demo(output / "demo.html", json.loads((reference / "example.json").read_text()))
    print(f"Fleet default: {result['default_policy']}. Results: {output.resolve()}")
    return result
