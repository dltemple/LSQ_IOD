"""Fit gates on simulated orbits and compare one-look policies on different orbits."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2, rankdata

from .filters import MODE_NAMES, advance_bank, features, forecast, robust_fit
from .planner import choose_look
from .sim import OFFER_NAMES
from .tracker import OrbitTracker
from .types import Episode


def history_filter(history, surprise):
    """Assimilate a chronological prefix. No future measurements or labels enter here."""
    tracker = OrbitTracker()
    path = []
    for i, sighting in enumerate(history):
        tracker.observe(sighting, surprise=i == surprise)
        path.append(tracker.probabilities)
    return tracker.bank, tracker.tokens, np.stack(path)


def training_arrays(episodes):
    sequences, labels = [], []
    for ep in episodes:
        bank, tokens, _ = history_filter(ep.history, ep.surprise)
        # Counterfactual augmentation: each sequence contains exactly one extra reading.
        for sighting in ep.outcomes:
            sequences.append(np.vstack((tokens, features(bank, sighting))))
            labels.append(ep.mode)
    return np.stack(sequences), np.array(labels)


@dataclass
class Prediction:
    position: np.ndarray
    covariance: np.ndarray
    probabilities: np.ndarray | None


def _robust_prediction(mean, cov, target):
    return Prediction(target @ mean, target @ cov @ target.T, None)


def _bank_prediction(bank, target, weights):
    return Prediction(*forecast(bank, target, weights), weights)


def _learned_probabilities(gates, x):
    if not gates:
        return {}
    from .learned import gate_weights

    return {name: gate_weights(gate, x) for name, gate in gates.items()}


def decisions(history, surprise, offers, target, gates):
    """Policy boundary: only observed history and the known design of each offer."""
    bank, prefix, bank_path = history_filter(history, surprise)
    weights = {"bank": bank_path, **{k: v[0] for k, v in _learned_probabilities(gates, prefix[None]).items()}}
    mean, cov = robust_fit(history, surprise)
    choices = {"robust": choose_look(mean[None], cov[None], [1.0], offers, target)}
    before = {"robust": _robust_prediction(mean, cov, target)}
    for name, path in weights.items():
        choices[name] = choose_look(bank.means, bank.covs, path[-1], offers, target)
        before[name] = _bank_prediction(bank, target, path[-1])
    return choices, before, bank, prefix, weights


def all_offers(history, surprise, outcomes, target, gates, bank, prefix):
    """Score independent one-reading replays. Never feed one offer into another."""
    sequences = np.stack([np.vstack((prefix, features(bank, outcome))) for outcome in outcomes])
    learned = _learned_probabilities(gates, sequences)
    after: dict[str, list[Prediction]] = {name: [] for name in ("robust", "bank", *gates)}
    for i, obs in enumerate(outcomes):
        after["robust"].append(_robust_prediction(*robust_fit((*history, obs), surprise), target))
        updated = advance_bank(bank, obs)
        for name in ("bank", *gates):
            w = updated.weights if name == "bank" else learned[name][i, -1]
            after[name].append(_bank_prediction(updated, target, w))
    return after


_Q90 = float(chi2.ppf(0.9, 3))


def score(prediction, truth):
    error = prediction.position - truth
    chol = np.linalg.cholesky(prediction.covariance)
    whitened = np.linalg.solve(chol, error)
    return {
        "error_m": float(np.linalg.norm(error)),
        "inside90": bool(whitened @ whitened <= _Q90),
        "mahalanobis2": float(whitened @ whitened),
        "radius90_m": float(np.sqrt(_Q90) * np.prod(np.diag(chol)) ** (1 / 3)),
        "weights": None if prediction.probabilities is None else prediction.probabilities.tolist(),
    }


def _reading(obs):
    return {
        "station": obs.look.station,
        "kind": obs.look.kind,
        "residual": obs.residual.tolist(),
        "sigma": obs.look.sigma.tolist(),
    }


def evaluate(episodes: list[Episode], gates):
    records = []
    for ep in episodes:
        choices, before, bank, prefix, weights = decisions(
            ep.history, ep.surprise, ep.offers, ep.forecast_map, gates
        )
        after = all_offers(ep.history, ep.surprise, ep.outcomes, ep.forecast_map, gates, bank, prefix)
        # Hidden truth and mode are first consulted *after* decisions and predictions.
        records.append(
            {
                "surprise": ep.surprise,
                "history_obs": [_reading(obs) for obs in ep.history],
                "offer_obs": [_reading(obs) for obs in ep.outcomes],
                "orbit_id": ep.orbit_id,
                "mode": ep.mode,
                "choices": choices,
                "times": [s.look.time_s for s in ep.history],
                "offer_times": [look.time_s for look in ep.offers],
                "path": {name: value.tolist() for name, value in weights.items()},
                "before": {name: score(pred, ep.truth) for name, pred in before.items()},
                "after": {name: [score(pred, ep.truth) for pred in values] for name, values in after.items()},
            }
        )
    return records


def per_case(record, method, policy):
    if policy == "no-look":
        return record["before"][method]
    i = record["choices"][method] if policy == "adaptive" else OFFER_NAMES.index(policy)
    return record["after"][method][i]


def summarize(records, method, policy, radius_scale=1.0, worst_mode_scale=None):
    selected = [per_case(row, method, policy) for row in records]
    error = np.array([r["error_m"] for r in selected])
    modes = np.array([r["mode"] for r in records])
    result = {
        "position_rmse_m": float(np.sqrt(np.mean(error**2))),
        "median_error_m": float(np.median(error)),
        "p90_error_m": float(np.percentile(error, 90)),
        "coverage90": float(np.mean([r["inside90"] for r in selected])),
        "calibrated_coverage90": float(
            np.mean([r["mahalanobis2"] <= _Q90 * radius_scale**2 for r in selected])
        ),
        "calibrated_median_radius90_m": float(np.median([r["radius90_m"] for r in selected]) * radius_scale),
        "median_radius90_m": float(np.median([r["radius90_m"] for r in selected])),
        "by_mode_rmse_m": {
            name: float(np.sqrt(np.mean(error[modes == j] ** 2))) for j, name in enumerate(MODE_NAMES)
        },
    }
    distances = np.array([r["mahalanobis2"] for r in selected])
    by_mode = {}
    for key, scale in [("raw", 1.0), ("pooled", radius_scale), ("worst_mode", worst_mode_scale)]:
        if scale is None:
            continue
        inside = distances <= _Q90 * scale**2
        by_mode[key] = {name: float(np.mean(inside[modes == j])) for j, name in enumerate(MODE_NAMES)}
    result["coverage_by_mode"] = by_mode
    if worst_mode_scale is not None:
        result["worst_mode_median_radius90_m"] = result["median_radius90_m"] * worst_mode_scale
    if method != "robust":
        w = np.array([r["weights"] for r in selected])
        alarm = w[:, 2] >= 0.5
        alternatives = modes != 0
        odds = w[alternatives, 2] / np.maximum(w[alternatives, 1:].sum(axis=1), np.finfo(float).tiny)
        burn = modes[alternatives] == 2
        ranks = rankdata(odds)
        auc = (ranks[burn].sum() - burn.sum() * (burn.sum() + 1) / 2) / (burn.sum() * (~burn).sum())
        result.update(
            fault_vs_burn_auc=float(auc),
            brier=float(np.mean(np.sum((w - np.eye(3)[modes]) ** 2, axis=1))),
            false_burn_rate=float(alarm[modes != 2].mean()),
            burn_recall=float(alarm[modes == 2].mean()),
        )
    if policy == "adaptive":
        result["choices"] = dict(
            zip(
                OFFER_NAMES,
                np.bincount([r["choices"][method] for r in records], minlength=len(OFFER_NAMES)).tolist(),
                strict=True,
            )
        )
    return result


def paired_difference(records, method, fixed):
    """Paired 95% bootstrap interval on adaptive minus fixed RMSE, resampling whole orbits."""
    groups: dict[int, list[list[float]]] = {}
    for r in records:
        groups.setdefault(r["orbit_id"], []).append(
            [per_case(r, method, p)["error_m"] ** 2 for p in ("adaptive", fixed)]
        )
    mse = np.array([np.mean(values, axis=0) for values in groups.values()])
    rng = np.random.default_rng(741)
    samples = rng.integers(0, len(mse), (1000, len(mse)))
    rmse = np.sqrt(mse[samples].mean(axis=1))
    return {
        "difference_m": float(np.sqrt(mse.mean(axis=0)) @ [1.0, -1.0]),
        "interval95_m": np.percentile(rmse[:, 0] - rmse[:, 1], [2.5, 97.5]).tolist(),
    }


def best_fixed(records, methods):
    return {
        name: min(OFFER_NAMES, key=lambda p: summarize(records, name, p)["position_rmse_m"])
        for name in methods
    }


def calibrate(records, methods, *, worst_mode=False):
    """Scale ellipsoids on separate calibration orbits, never on a test episode's cause.

    The conservative option uses the largest per-cause 90th percentile for
    every future case, including nominal flights. It trades volume for coverage.
    """
    scales: dict[str, dict[str, float]] = {}
    modes = np.array([r["mode"] for r in records])
    for name in methods:
        scales[name] = {}
        for policy in ("no-look", *OFFER_NAMES, "adaptive"):
            d = np.array([per_case(r, name, policy)["mahalanobis2"] for r in records])
            quantile = (
                max(np.quantile(d[modes == j], 0.9) for j in range(3)) if worst_mode else np.quantile(d, 0.9)
            )
            scales[name][policy] = float(np.sqrt(quantile / _Q90))
    return scales


def report(records, fixed, calibration, worst_mode=None):
    methods = {}
    for method, comparator in fixed.items():
        policies = {
            p: summarize(
                records,
                method,
                p,
                calibration[method][p],
                None if worst_mode is None else worst_mode[method][p],
            )
            for p in ("no-look", *OFFER_NAMES, "adaptive")
        }
        methods[method] = {
            "policies": policies,
            "validation_fixed": comparator,
            "adaptive_minus_fixed": paired_difference(records, method, comparator),
        }
    return {
        "episodes": len(records),
        "independent_orbits": len({r["orbit_id"] for r in records}),
        "methods": methods,
    }
