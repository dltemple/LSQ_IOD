"""Choose one additional observation from a public pass prefix."""

import json
from numbers import Integral
from pathlib import Path

from .blind_bank import BlindTracker
from .blind_sim import DRIFT_RATES
from .types import Look, Sighting

EARLY_ACTIONS = ("early-repeat", "early-other", "early-range")
FIXED = (*EARLY_ACTIONS, "late-repeat", "late-other", "late-range")
SIMPLE = (*EARLY_ACTIONS, "trigger-other", "trigger-range")
CHALLENGERS = (*SIMPLE, "gru", "transformer")
HISTORICAL_ALARM = 0.9724877308825551


def stations(prefix: tuple[Sighting, ...]) -> tuple[int, int, int]:
    """Keep the repeat/other assignment fixed to the last public optical station at decision."""
    try:
        repeat = next(s.look.station for s in reversed(prefix) if s.look.kind == "optical")
    except StopIteration as e:
        raise ValueError("at least one prior optical sighting is required") from e
    if repeat not in (0, 1):
        raise ValueError("the two telescope station IDs must be 0 and 1")
    return repeat, 1 - repeat, 2


def validate_offers(prefix, early, late, ordinary):
    if not isinstance(ordinary, Integral) or ordinary not in (0, 1, 2):
        raise ValueError("ordinary late instrument must be station 0, 1 or 2")
    if any(
        len(offers) != 3 or any(not isinstance(v, Look) or v.station != i for i, v in enumerate(offers))
        for offers in (early, late)
    ):
        raise ValueError("supply early and late Look metadata in station order 0, 1, 2")
    appointment = early[0].time_s
    if not all(v.time_s == appointment for v in early) or not all(v.time_s > appointment for v in late):
        raise ValueError("the early appointment must precede every late offer")
    if not prefix or any(not isinstance(s, Sighting) or s.look.time_s >= appointment for s in prefix):
        raise ValueError("supply only the acquired history before the early appointment")
    if any(a.look.time_s >= b.look.time_s for a, b in zip(prefix, prefix[1:])):
        raise ValueError("supply routine readings in chronological order")
    return stations(prefix)


def simple_action(policy: str, burn_probability: float) -> int:
    """Zero means wait for the ordinary late instrument; 1–3 choose an early instrument."""
    if policy == "ordinary":
        return 0
    if policy in EARLY_ACTIONS:
        return 1 + EARLY_ACTIONS.index(policy)
    if policy in ("trigger-other", "trigger-range"):
        return (2 if policy == "trigger-other" else 3) if burn_probability >= 0.10 else 0
    raise ValueError(f"unknown simple policy: {policy}")


class CadenceScheduler:
    """Select a Look without receiving its measurement or the hidden cause."""

    def __init__(self, reference, policy=None):
        reference = Path(reference)
        if policy is None:
            policy = json.loads((reference / "results.json").read_text())["default_policy"]
        if policy not in ("ordinary", *CHALLENGERS):
            raise ValueError(f"unknown scheduler: {policy}")
        self.policy = policy
        self.models = None
        if policy in ("gru", "transformer"):
            from .cadence_policy import load_policies

            self.models = load_policies(reference)

    def choose(self, nominal_state, prefix, early: tuple[Look, ...], late: tuple[Look, ...], ordinary: int):
        """Decide after the free prefix; offers are in physical station order (0, 1, 2)."""
        ids = validate_offers(prefix, early, late, ordinary)
        if self.models is not None:
            from .cadence_policy import predict_actions, prefix_tokens

            x = prefix_tokens(nominal_state, prefix, early, late, ordinary)
            action = int(predict_actions(self.models, x[None])[self.policy][0])
        else:
            burn = 0.0
            if self.policy.startswith("trigger-"):
                tracker = BlindTracker(nominal_state, rates=(DRIFT_RATES[1],))
                for sight in prefix:
                    tracker.observe(sight)
                burn = float(tracker.probabilities[2])
            action = simple_action(self.policy, burn)
        return early[ids[action - 1]] if action else late[ordinary]
