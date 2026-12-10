import numpy as np
import pytest

from lsq_iod.tracking.planner import choose_look, expected_risk
from lsq_iod.tracking.types import Look


def test_one_branch_matches_scalar_kalman_update():
    target = np.eye(3, 6)
    cov = np.eye(6)
    cov[0, 0] = 9
    h = target[:1]
    look = Look(12.0, 0, "radar", h, np.array([2.0]))
    risk = expected_risk(np.zeros((1, 6)), cov[None], [1.0], look, target)
    assert risk == pytest.approx(2 + 9 * 4 / (9 + 4))


def test_planner_pays_to_resolve_the_disputed_axis_only_if_it_matters():
    cov = np.repeat(np.eye(6)[None], 2, axis=0)
    means = np.zeros((2, 6))
    means[:, 0] = [-15, 15]
    target = np.eye(3, 6)
    see_y = Look(12, 0, "radar", target[1:2], np.array([0.1]))
    see_x = Look(22, 1, "radar", target[:1], np.array([2.0]))
    assert choose_look(means, cov, [0.5, 0.5], (see_y, see_x), target) == 1
    assert choose_look(means, cov, [1.0, 0.0], (see_y, see_x), target) == 0
