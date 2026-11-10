"""Train and replay the synthetic one-look tracking benchmark on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from .benchmark import best_fixed, calibrate, evaluate, report, training_arrays
from .sim import simulate


def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _new_output(path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"select an empty output directory: {path}")


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _read(path):
    return json.loads(path.read_text())


def _torch():
    try:
        import torch
    except ModuleNotFoundError as err:
        raise ValueError(
            "install lsq-iod[tracking] for the GRU and Transformer, or run 'orbit-tracker run --classical-only'"
        ) from err
    torch.set_num_threads(1)
    return torch


def _score(output, run, gates, n_orbits, seed):
    episodes = simulate("test", n_orbits, seed)
    rows = evaluate(episodes, gates)
    summary = report(rows, run["fixed"], run["radius_scale"], run.get("worst_mode_scale"))
    summary.update(test_seed=seed, setup=run)
    _write(output / "metrics.json", summary)
    with (output / "episodes.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    from .demo import write_demo

    write_demo(output / "demo.html", rows, summary)
    print(f"{n_orbits} held-out orbits × 3 causes, one paid observation per policy")
    print("Method         Fixed baseline        Fixed RMSE     Adaptive RMSE   Coverage of 90% region")
    for name, result in summary["methods"].items():
        fixed = result["validation_fixed"]
        adaptive = result["policies"]["adaptive"]
        print(
            f"{name:14s} {fixed:20s} {result['policies'][fixed]['position_rmse_m'] / 1000:8.2f} km"
            f" {adaptive['position_rmse_m'] / 1000:13.2f} km {adaptive['coverage90']:13.1%}"
        )
    print(f"Interactive demo: {(output / 'demo.html').resolve()}")


def _run(args):
    import scipy

    _new_output(args.output)
    run = {
        "seed": args.seed,
        "val_orbits": args.val_orbits,
        "train_orbits": 0,
        "validation_criterion": "minimum one-revolution position RMSE for fixed offers",
        "gates": {},
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    gates = {}
    val = simulate("val", args.val_orbits, args.seed)
    if not args.classical_only:
        run["torch"] = str(_torch().__version__)
        from .learned import save_gate, train_gate

        train = simulate("train", args.train_orbits, args.seed)
        x, y = training_arrays(train)
        vx, vy = training_arrays(val)
        run.update(train_orbits=args.train_orbits, epochs=args.epochs)
        for name in ("gru", "transformer"):
            print(f"Training {name}: {len(train)} scenarios, {args.epochs} epochs max", flush=True)
            model = train_gate(name, x, y, vx, vy, seed=args.seed, epochs=args.epochs)
            gates[name] = model
            save_gate(model, args.output / f"{name}.npz")
            run["gates"][name] = {
                "best_epoch": model.best_epoch,
                "validation_nll": model.val_nll,
                "parameters": sum(p.numel() for p in model.parameters()),
            }
    vr = evaluate(val, gates)
    run["fixed"] = best_fixed(vr, ("robust", "bank", *gates))
    run["calibration_seed"] = args.seed + 1
    run["calibration_orbits"] = args.val_orbits
    cr = evaluate(simulate("val", args.val_orbits, args.seed + 1), gates)
    run["radius_scale"] = calibrate(cr, run["fixed"])
    run["worst_mode_scale"] = calibrate(cr, run["fixed"], worst_mode=True)
    _write(args.output / "run.json", run)
    _score(args.output, run, gates, args.test_orbits, args.seed)


def _replay(args):
    from .replay import replay_published

    data = replay_published()
    print(json.dumps(data, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="train gates, choose fixed baselines on validation, then test once")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seed", type=int, default=71)
    run.add_argument("--train-orbits", type=_positive, default=512)
    run.add_argument("--val-orbits", type=_positive, default=128)
    run.add_argument("--test-orbits", type=_positive, default=256)
    run.add_argument("--epochs", type=_positive, default=24)
    run.add_argument(
        "--classical-only", action="store_true", help="skip both learned gates; no PyTorch required"
    )
    score = commands.add_parser(
        "score", help="score saved models and frozen comparator choices without retraining"
    )
    score.add_argument("--models", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument("--test-orbits", type=_positive, default=256)
    score.add_argument("--seed", type=int, default=None, help="defaults to the run seed")
    bias = commands.add_parser(
        "bias", help="test persistent telescope offsets and the frozen model-selection rule"
    )
    bias.add_argument("--output", type=Path, required=True)
    bias.add_argument(
        "--models",
        type=Path,
        help="reload four-class checkpoints and the frozen candidate instead of retraining",
    )
    bias.add_argument("--train-orbits", type=_positive, default=512)
    bias.add_argument("--val-orbits", type=_positive, default=128)
    bias.add_argument("--test-orbits", type=_positive, default=256)
    bias.add_argument("--epochs", type=_positive, default=24)
    blind = commands.add_parser("blind", help="reproduce the blind pilot, stress checks and interactive pass")
    blind.add_argument("--output", type=Path, required=True)
    cadence = commands.add_parser("cadence", help="test when to buy one sighting for earlier burn detection")
    cadence.add_argument("--output", type=Path, required=True)
    cadence.add_argument("--models", type=Path, help="replay frozen schedulers and alarm thresholds")
    radar = commands.add_parser("radar", help="test a radar request six seconds after a suspicious reading")
    radar.add_argument("--output", type=Path, required=True)
    radar.add_argument("--settings", type=Path, help="replay the frozen rule and alarm thresholds")
    fleet = commands.add_parser(
        "fleet", help="allocate a single range exposure across four visible satellites"
    )
    fleet.add_argument("--output", type=Path, required=True)
    fleet.add_argument("--models", type=Path, help="replay the locked four-track allocators")
    residual = commands.add_parser(
        "residual", help="forecast a full revolution with a learned residual force"
    )
    residual.add_argument("--output", type=Path, required=True)
    residual.add_argument("--models", type=Path, help="replay frozen classical and recurrent force models")
    envelopes = commands.add_parser(
        "disturbance", help="measure blackout uncertainty when the drag changes unexpectedly"
    )
    envelopes.add_argument("--output", type=Path, required=True)
    envelopes.add_argument("--models", type=Path, required=True, help="locked residual dynamics models")
    envelopes.add_argument("--settings", type=Path, help="replay previously calibrated disturbance envelopes")
    sentinel = commands.add_parser(
        "sentinel", help="historical Sentinel-3A orbit and independent laser replay"
    )
    sentinel.add_argument("--output", type=Path, required=True)
    sentinel.add_argument(
        "--data", type=Path, required=True, help="directory containing the normalized archive"
    )
    sentinel.add_argument(
        "--settings", type=Path, help="directory containing the frozen first-day calibration"
    )
    sentinel.add_argument(
        "--replication", action="store_true", help="apply the February lock to a registered May or August arc"
    )
    sentinel.add_argument("--workers", type=int, default=1, choices=range(1, 5), metavar="1–4")
    sentinel.add_argument(
        "--transfer-models", type=Path, help="also test frozen synthetic force models on the real fixes"
    )
    transfer = commands.add_parser("transfer", help="test a residual correction on two historical spacecraft")
    transfer.add_argument("--data", type=Path, required=True, help="directory of dated s3a and s3b fixtures")
    transfer.add_argument("--output", type=Path, required=True)
    transfer.add_argument("--settings", type=Path, help="use a sealed 2019 model and radius lock")
    transfer.add_argument("--fit-only", action="store_true", help="stop before extracting any test features")
    transfer.add_argument("--workers", type=int, default=1, choices=range(1, 5), metavar="1–4")
    radial = commands.add_parser("radial", help="test a frozen altitude correction on separate 2020 dates")
    radial.add_argument("--data", type=Path, required=True)
    radial.add_argument("--models", type=Path, required=True, help="original 2019 learner lock")
    radial.add_argument("--settings", type=Path, help="use the sealed radial-only calibration")
    radial.add_argument("--calibrate-only", action="store_true")
    radial.add_argument("--workers", type=int, default=1, choices=range(1, 5), metavar="1–4")
    radial.add_argument("--output", type=Path, required=True)
    coast = commands.add_parser("coast", help="replay historical six-hour coastal gauge forecasts")
    coast.add_argument("--data", type=Path, required=True)
    coast.add_argument("--settings", type=Path, help="apply frozen San Francisco training and calibration")
    coast.add_argument("--output", type=Path, required=True)
    commands.add_parser("replay", help="check prefix-only predictions on the two published passes")
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            _run(args)
        elif args.command == "transfer":
            from .transfer_experiment import run as run_transfer

            if args.settings is None:
                _torch()
            run_transfer(
                args.output, args.data, settings=args.settings, workers=args.workers, fit_only=args.fit_only
            )
        elif args.command == "coast":
            from .coast import run as run_coast

            run_coast(args.output, data=args.data, settings=args.settings)
        elif args.command == "radial":
            from .radial_transfer import run as run_radial

            run_radial(
                args.output,
                args.data,
                args.models,
                settings=args.settings,
                workers=args.workers,
                calibrate_only=args.calibrate_only,
            )
        elif args.command == "fleet":
            _torch()
            from .fleet_experiment import run as run_fleet

            run_fleet(args.output, models=args.models)
        elif args.command == "residual":
            _torch()
            from .residual_experiment import run as run_residual

            run_residual(args.output, models=args.models)
        elif args.command == "disturbance":
            _torch()
            from .residual_uncertainty import run_disturbance

            run_disturbance(args.output, models=args.models, settings=args.settings)
        elif args.command == "sentinel":
            from .sentinel import run as run_sentinel

            if args.transfer_models is not None:
                _torch()
            run_sentinel(
                args.output,
                data_dir=args.data,
                settings=args.settings,
                workers=args.workers,
                replication=args.replication,
            )
            if args.transfer_models is not None:
                from .sentinel_transfer import transfer as run_synthetic_transfer

                run_synthetic_transfer(args.output, args.data, args.transfer_models)
        elif args.command == "radar":
            from .responsive_experiment import run as run_radar

            run_radar(args.output, settings=args.settings)
        elif args.command == "cadence":
            _torch()
            from .cadence_experiment import run as run_cadence

            run_cadence(args.output, models=args.models)
        elif args.command == "blind":
            from .blind_experiment import run as run_blind

            run_blind(args.output)
        elif args.command == "bias":
            _torch()
            from .bias_experiment import run as run_bias

            result = run_bias(
                args.output,
                models=args.models,
                train_orbits=args.train_orbits,
                val_orbits=args.val_orbits,
                test_orbits=args.test_orbits,
                epochs=args.epochs,
            )
            for seed, study in result["comparison"].items():
                text = ", ".join(
                    f"{name}: {v['rmse_m'] / 1000:.2f} km" for name, v in study["scores"].items()
                )
                print(f"Test {seed}, one-revolution position RMSE: {text}")
            if not result["promoted"]:
                for seed, draw in result["uncertainty"]["persistent"]["draws"].items():
                    burns = [draw["methods"][m]["coverage"]["burn"] for m in ("linear", "nonlinear")]
                    print(
                        f"Test {seed}, maneuvers inside the raw 90% region: "
                        f"{burns[0]['raw_hits']}/{burns[0]['n']} linear, "
                        f"{burns[1]['raw_hits']}/{burns[1]['n']} curved"
                    )
            print(f"Results: {(args.output / 'results.json').resolve()}")
        elif args.command == "score":
            saved = _read(args.models / "run.json")
            gates = {}
            if saved["gates"]:
                _torch()
                from .learned import load_gate

                gates = {name: load_gate(args.models / f"{name}.npz") for name in saved["gates"]}
            _new_output(args.output)
            _score(
                args.output, saved, gates, args.test_orbits, saved["seed"] if args.seed is None else args.seed
            )
        else:
            _replay(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
