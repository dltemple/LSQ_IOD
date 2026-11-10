"""Four jointly visible synthetic satellites competing for a single range observation."""

import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.special import entr, logsumexp

from ..eop import as_eop_table
from .blind_bank import BlindTracker
from .blind_sim import BlindPass, _pass
from .cadence import HISTORICAL_ALARM
from .cadence_sim import EARLY_TIME_S, _early_outcomes
from .sim import _NETWORKS, _network
from .types import Look, Sighting

CLASSICAL = ("round-robin", "posterior", "information", "alarm-opportunity")
POLICIES = (*CLASSICAL, "gru")
_NODES, _MASS = np.polynomial.hermite.hermgauss(32)
_NODES, _MASS = np.sqrt(2) * _NODES, _MASS / np.sqrt(np.pi)


@dataclass(frozen=True)
class TrackView:
    nominal_state: np.ndarray
    prefix: tuple[Sighting, ...]
    offer: Look


@dataclass(frozen=True)
class FleetScene:
    scene_id: int
    turn: int
    epoch_mjd: float
    sites: tuple
    passes: tuple[BlindPass, ...]
    radar: tuple[Sighting, ...]

    def public_tracks(self):
        return tuple(
            TrackView(
                ep.nominal_state, tuple(s for s in ep.history if s.look.time_s < EARLY_TIME_S), radar.look
            )
            for ep, radar in zip(self.passes, self.radar, strict=True)
        )


def simulate_fleet(split, n_scenes, seed, *, burn_fraction=0.25):
    """Each scene shares an epoch and actual Earth-fixed station coordinates; causes are independent."""
    if split not in _NETWORKS or n_scenes < 1 or seed < 0 or not 0 <= burn_fraction <= 1:
        raise ValueError("invalid scene split, count, seed or burn prevalence")
    with files("lsq_iod").joinpath("data", "eop.txt").open() as stream:
        eop = as_eop_table(np.loadtxt(stream).T)
    k = tuple(_NETWORKS).index(split)
    bands = _NETWORKS[split][1]
    nonburn = (1 - burn_fraction) / 3
    for i in range(n_scenes):
        scene_id = (int(seed) << 24) + 3 * i + k
        rng = np.random.default_rng([seed, k, i, 11939])
        sites, _ = _network(split, rng)
        epoch = float(58902 + rng.uniform(0.15, 0.75))
        phases = rng.permutation(4)
        modes = rng.choice(4, size=4, p=[nonburn, nonburn, burn_fraction, nonburn])
        passes, radars = [], []
        for j in range(4):
            track_rng = np.random.default_rng([seed, k, i, j, 12391])
            lo, hi = bands[track_rng.integers(len(bands))]
            layout = (sites, 1000 * track_rng.uniform(lo, hi), epoch, int(phases[j]))
            orbit = _pass(track_rng, split, 4 * scene_id + j, 2, None, eop, fleet_layout=layout)
            m = int(modes[j])
            passes.append(orbit.passes[m])
            radars.append(_early_outcomes(orbit, track_rng, eop)[m][2])
        yield FleetScene(scene_id, i % 4, epoch, tuple(sites), tuple(passes), tuple(radars))


def range_value(weights, means, variances, burn, alarm_threshold=HISTORICAL_ALARM):
    """I(burn; future range) in nats, and joint P(burn, next reading raises alarm).

    Integrate each predictive Gaussian by Gauss–Hermite quadrature. The radar value
    itself is never supplied. The two outputs measure different quantities.
    """
    w = np.asarray(weights, dtype=float)
    active = w > 0
    w = w[active]
    w = w / w.sum()
    b = np.asarray(burn, dtype=bool)[active]
    p = w[b].sum()
    if not np.any(b):
        return 0.0, 0.0
    if np.all(b):
        return 0.0, 1.0
    mu = np.asarray(means)[active].reshape(-1)
    sd = np.sqrt(np.asarray(variances)[active].reshape(-1))
    samples = (mu[:, None] + sd[:, None] * _NODES).ravel()
    logpdf = np.log(w / sd) - 0.5 * ((samples[:, None] - mu) / sd) ** 2
    posterior = np.clip(np.exp(logsumexp(logpdf[:, b], axis=1) - logsumexp(logpdf, axis=1)), 0, 1)
    mass = (w[:, None] * _MASS).ravel()
    information = (
        entr(np.clip(p, 0, 1)) + entr(np.clip(1 - p, 0, 1)) - mass @ (entr(posterior) + entr(1 - posterior))
    )
    return max(0.0, float(information)), float(mass @ (posterior * (posterior >= alarm_threshold)))


def encode(track):
    """Public causal features, scores and the filter carried forward from the decision."""
    if not isinstance(track.offer, Look) or track.offer.kind != "radar" or len(track.offer.sigma) != 1:
        raise ValueError("a range offer contains Look metadata only")
    if not track.prefix or any(
        s.look.kind != "optical" or s.look.time_s >= track.offer.time_s for s in track.prefix
    ):
        raise ValueError("only optical readings before the radar appointment may be supplied")
    bank = BlindTracker(track.nominal_state)
    tokens, events = [], []
    first = track.prefix[0].look.station
    prev = 0.0
    maximum = 0.0
    for s in track.prefix:
        pred, cov = bank.predict_measurement(s.look)
        sd = np.sqrt(np.diag(cov))
        ll = bank.observe(s)
        probs = bank.probabilities
        p = float(probs[2])
        maximum = max(p, maximum)
        t = float(s.look.time_s)
        tokens.append(
            np.r_[
                t / 90,
                (t - prev) / 12,
                0.0,
                s.look.station == first,
                np.arcsinh((s.residual - pred) / sd),
                np.log(sd / s.look.sigma),
                probs,
                maximum,
                np.zeros(5),
            ]
        )
        events.append((t, p, float(ll)))
        prev = t
    w, mu, cov = bank.measurement_components(track.offer)
    mi, op = range_value(w, mu, cov, bank.burn_mask(track.offer.time_s))
    if maximum >= HISTORICAL_ALARM:
        op = 0.0
    means = mu[:, 0]
    spread = np.sqrt(w @ (cov[:, 0, 0] + (means - w @ means) ** 2))
    tokens.append(
        np.r_[
            track.offer.time_s / 90,
            (track.offer.time_s - prev) / 12,
            1.0,
            0.0,
            np.zeros(4),
            bank.probabilities,
            maximum,
            mi,
            op,
            np.log(track.offer.sigma[0]),
            np.log(spread),
            np.arcsinh((w @ means) / spread),
        ]
    )
    return bank, events, np.asarray(tokens, dtype=np.float32), [float(bank.probabilities[2]), mi, op]


def _best(scores, keys):
    """Resolve exact score ties by public orbit geometry, independent of input order."""
    return max(range(len(scores)), key=lambda j: (float(scores[j]), tuple(keys[j])))


class FleetAllocator:
    """Return the index of the single purchased range from four observable TrackViews."""

    def __init__(self, reference=None, policy=None):
        if policy is None:
            policy = json.loads((Path(reference) / "results.json").read_text())["default_policy"]
        if policy not in POLICIES:
            raise ValueError("unknown fleet allocation rule")
        self.policy = policy
        self.models = None
        if policy == "gru":
            from .fleet_experiment import load_models

            self.models = load_models(Path(reference))

    def choose(self, tracks, *, turn):
        if len(tracks) != 4:
            raise ValueError("four contemporaneous tracks are required")
        if any(not isinstance(t.offer, Look) or t.offer.kind != "radar" for t in tracks):
            raise ValueError("a shared range slot takes Look metadata only")
        if len({(t.offer.station, t.offer.time_s) for t in tracks}) != 1:
            raise ValueError("the four alternatives must have the same radar station and acquisition time")
        if self.policy == "round-robin":
            return int(turn) % 4
        data = [encode(t) for t in tracks]
        if self.policy == "gru":
            from .fleet_experiment import predict

            scores = predict(self.models, np.stack([x[2] for x in data]))
        else:
            k = CLASSICAL.index(self.policy) - 1
            scores = [x[3][k] for x in data]
        return _best(scores, [t.nominal_state for t in tracks])
