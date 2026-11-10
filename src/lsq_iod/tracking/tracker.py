"""Online inference on actual sightings; no simulator, truth labels or future readings required."""

import numpy as np

from .filters import advance_bank, features, forecast, start_bank
from .planner import choose_look
from .types import Look, Sighting


class OrbitTracker:
    """Track errors about one reference orbit with a Bayesian or pretrained neural gate.

    Call observe in time order. The epoch of the reference error state is the
    possible impulse time. Mark the first affected sighting, not the impulse itself.
    A forecast is a GCRS position *correction* in metres and its covariance;
    add it to the nominal position to obtain an absolute prediction.
    """

    def __init__(self, gate=None):
        self.gate = gate
        self.bank = start_bank()
        self._features = []

    def observe(self, sighting: Sighting, *, surprise: bool = False) -> None:
        token = features(self.bank, sighting, surprise=surprise)
        self.bank = advance_bank(self.bank, sighting, surprise=surprise)
        self._features.append(token)

    @property
    def tokens(self):
        """Observed innovation features, one row per sighting."""
        return np.stack(self._features)

    @property
    def probabilities(self):
        if self.gate is None or not self._features:
            return self.bank.weights
        from .learned import gate_weights

        return gate_weights(self.gate, self.tokens[None])[0, -1]

    def forecast(self, position_map):
        """Mean and covariance of the future position correction, including mode disagreement."""
        return forecast(self.bank, position_map, self.probabilities)

    def forecast_orbit(self, nominal_state, horizon_s):
        """Propagate the epoch uncertainty through a bound two-body orbit, including curvature."""
        from .nonlinear import nonlinear_forecast

        return nonlinear_forecast(
            nominal_state, horizon_s, self.probabilities, self.bank.means, self.bank.covs
        )

    def choose(self, offers: tuple[Look, ...], position_map) -> int:
        """Select one look from its time, geometry and precision, before it is observed."""
        return choose_look(self.bank.means, self.bank.covs, self.probabilities, offers, position_map)
