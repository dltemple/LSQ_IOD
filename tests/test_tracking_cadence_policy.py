from dataclasses import replace

import numpy as np
import pytest

from lsq_iod.tracking.cadence_policy import (
    load_policies,
    predict_actions,
    predict_advantages,
    prefix_tokens,
    train_policies,
)
from lsq_iod.tracking.cadence_sim import simulate_cadence


def test_scheduler_only_encodes_acquired_values_and_offer_metadata():
    case = simulate_cadence("train", 1, 139)[2]
    base = case.base
    past = tuple(v for v in base.history if v.look.time_s < 90)
    choices = tuple(v.look for v in case.early), tuple(v.look for v in base.outcomes)
    x = prefix_tokens(base.nominal_state, past, *choices, base.choice)
    corrupted = tuple(
        tuple(replace(v, residual=np.full_like(v.residual, 1e9)).look for v in alternative)
        for alternative in (case.early, base.outcomes)
    )
    np.testing.assert_array_equal(x, prefix_tokens(base.nominal_state, past, *corrupted, base.choice))
    with pytest.raises(ValueError, match="Look metadata"):
        prefix_tokens(base.nominal_state, past, case.early, choices[1], base.choice)
    with pytest.raises(ValueError, match="before the early"):
        prefix_tokens(base.nominal_state, base.history, *choices, base.choice)

    changed = (*past[:-1], replace(past[-1], residual=past[-1].residual + 3 * past[-1].look.sigma))
    z = prefix_tokens(base.nominal_state, changed, *choices, base.choice)
    np.testing.assert_array_equal(x[:-2], z[:-2])
    assert not np.allclose(x[-2:], z[-2:])
    no_range = tuple(v for v in past if v.look.kind == "optical")
    shorter = prefix_tokens(base.nominal_state, no_range, *choices, base.choice)
    assert shorter.shape == (len(no_range) + 1, x.shape[-1])


def test_ensemble_recovers_four_actions_from_earlier_readings_and_replays(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(41)

    def draws(n, steps):
        action = np.tile(np.arange(4), n)
        x = rng.normal(0, 0.05, (len(action), steps, 5)).astype(np.float32)
        x[:, 1, :4] += 2 * np.eye(4)[action]
        gains = np.where(action[:, None] == np.arange(1, 4), 75.0, -30.0)
        return x, action, gains

    x, _, y = draws(32, 5)
    models = train_policies(x, y, tmp_path)
    restored = load_policies(tmp_path)
    for steps in (5, 4):
        test_x, action, _ = draws(5, steps)
        scores = predict_advantages(models, test_x)
        replay = predict_advantages(restored, test_x)
        decisions = predict_actions(restored, test_x)
        for arch in ("gru", "transformer"):
            np.testing.assert_array_equal(scores[arch], replay[arch])
            np.testing.assert_array_equal(decisions[arch], action)
