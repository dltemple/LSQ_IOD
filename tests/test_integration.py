import numpy as np
import pytest

from DEInteg import DEInteg


def test_column_callback_integrates_backwards_from_nonzero_time():
    def derivative(state, time, rate):
        assert state.shape == (2, 1)
        return np.array([[rate * time], [state[0, 0]]])

    # x=t², y=t³/3. A frozen callback time gives the wrong endpoint.
    state = DEInteg(derivative, 3.0, 1.0, 1e-12, 1e-12, 2, [[9.0], [9.0]], 2.0)
    np.testing.assert_allclose(state, [[1.0], [1.0 / 3]], atol=1e-10)


def test_zero_state_component_needs_an_absolute_error_scale():
    with pytest.raises(ValueError, match="positive absolute tolerance"):
        DEInteg(lambda y, t, p: np.ones_like(y), 0, 1, 1e-9, 0, 2, [0, 1], None)
